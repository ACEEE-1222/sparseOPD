from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


@dataclass
class DistillationLossOutput:
    loss: torch.Tensor
    ce_loss: torch.Tensor
    kl_loss: torch.Tensor
    token_count: torch.Tensor
    ce_sum: torch.Tensor
    kl_sum: torch.Tensor
    kl_weight_sum: torch.Tensor
    alignment_token_count: torch.Tensor
    topk_overlap_sum: torch.Tensor
    student_overlap_mass_sum: torch.Tensor
    teacher_entropy_sum: torch.Tensor
    student_entropy_sum: torch.Tensor


@dataclass
class AlignmentMetricSums:
    token_count: torch.Tensor
    topk_overlap_sum: torch.Tensor
    student_overlap_mass_sum: torch.Tensor
    teacher_entropy_sum: torch.Tensor
    student_entropy_sum: torch.Tensor


def shift_logits_and_labels(logits: torch.Tensor, labels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if logits.ndim != 3:
        raise ValueError(f"logits must be [batch, seq, vocab], got {tuple(logits.shape)}")
    if labels.ndim != 2:
        raise ValueError(f"labels must be [batch, seq], got {tuple(labels.shape)}")
    if logits.shape[:2] != labels.shape:
        raise ValueError("logits and labels must share batch/sequence dimensions")
    return logits[:, :-1, :].contiguous(), labels[:, 1:].contiguous()


def causal_lm_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    ignore_index: int = -100,
    reduction: str = "mean",
) -> torch.Tensor:
    shifted_logits, shifted_labels = shift_logits_and_labels(logits, labels)
    flat_loss = F.cross_entropy(
        shifted_logits.view(-1, shifted_logits.shape[-1]),
        shifted_labels.reshape(-1),
        ignore_index=ignore_index,
        reduction="none",
    ).view_as(shifted_labels)
    mask = shifted_labels.ne(ignore_index)
    if reduction == "none":
        return flat_loss * mask
    if reduction == "sum":
        return (flat_loss * mask).sum()
    if reduction != "mean":
        raise ValueError(f"Unsupported reduction {reduction}")
    return (flat_loss * mask).sum() / mask.sum().clamp_min(1)


def linear_position_weights(
    mask: torch.Tensor,
    alpha: float = 0.0,
    *,
    start_position: int = 0,
    total_positions: int | None = None,
) -> torch.Tensor:
    mask_f = mask.to(torch.float32)
    if alpha == 0.0:
        return mask_f
    total = int(total_positions or mask.shape[-1])
    if total <= 1:
        return mask_f
    positions = torch.arange(
        start_position,
        start_position + mask.shape[-1],
        device=mask.device,
        dtype=torch.float32,
    )
    positions = positions / float(total - 1)
    return (1.0 + alpha * positions.view(1, -1)) * mask_f


def _unique_sorted_union(left: torch.Tensor, right: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    union = torch.cat([left, right], dim=-1).sort(dim=-1).values
    first = torch.ones_like(union[..., :1], dtype=torch.bool)
    unique = torch.cat([first, union[..., 1:] != union[..., :-1]], dim=-1)
    return union, unique


def topk_union_kl(
    teacher_logits: torch.Tensor,
    student_logits: torch.Tensor,
    *,
    top_k: int = 64,
    temperature: float = 1.0,
    mask: torch.Tensor | None = None,
    position_weight_alpha: float = 0.0,
    start_position: int = 0,
    total_positions: int | None = None,
    reduction: str = "mean",
    eps: float = 1e-8,
    direction: str = "forward",
) -> torch.Tensor:
    """Approximate forward or reverse KL on one shared top-k union support."""

    if teacher_logits.shape != student_logits.shape:
        raise ValueError("teacher_logits and student_logits must have identical shape")
    if teacher_logits.ndim != 3:
        raise ValueError("logits must be [batch, seq, vocab]")
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    if reduction not in {"none", "sum", "mean"}:
        raise ValueError(f"Unsupported reduction {reduction}")
    if direction not in {"forward", "reverse"}:
        raise ValueError("direction must be forward or reverse")

    vocab = teacher_logits.shape[-1]
    k = min(max(int(top_k), 1), vocab)
    teacher_log_probs = F.log_softmax(teacher_logits.float() / temperature, dim=-1)
    student_log_probs = F.log_softmax(student_logits.float() / temperature, dim=-1)

    if direction == "forward":
        source_log_probs = teacher_log_probs
        target_log_probs = student_log_probs
    else:
        source_log_probs = student_log_probs
        target_log_probs = teacher_log_probs

    if k >= vocab:
        kl_per_token = torch.sum(
            source_log_probs.exp() * (source_log_probs - target_log_probs),
            dim=-1,
        )
    else:
        teacher_ids = torch.topk(teacher_log_probs, k=k, dim=-1, sorted=False).indices
        student_ids = torch.topk(student_log_probs, k=k, dim=-1, sorted=False).indices
        union_ids, unique_mask = _unique_sorted_union(teacher_ids, student_ids)
        unique_f = unique_mask.to(torch.float32)

        selected_source_logp = source_log_probs.gather(-1, union_ids)
        selected_target_logp = target_log_probs.gather(-1, union_ids)
        selected_source_prob = selected_source_logp.exp() * unique_f
        selected_target_prob = selected_target_logp.exp() * unique_f

        selected_kl = (
            selected_source_prob
            * (selected_source_logp - selected_target_logp)
            * unique_f
        )
        source_tail = (1.0 - selected_source_prob.sum(dim=-1)).clamp_min(eps)
        target_tail = (1.0 - selected_target_prob.sum(dim=-1)).clamp_min(eps)
        tail_kl = source_tail * (source_tail.log() - target_tail.log())
        kl_per_token = selected_kl.sum(dim=-1) + tail_kl

    if mask is None:
        mask = torch.ones_like(kl_per_token, dtype=torch.bool)
    weights = linear_position_weights(
        mask.to(torch.bool),
        alpha=position_weight_alpha,
        start_position=start_position,
        total_positions=total_positions,
    ).to(kl_per_token.device)
    weighted = kl_per_token * weights * (temperature**2)
    if reduction == "none":
        return weighted
    if reduction == "sum":
        return weighted.sum()
    return weighted.sum() / weights.sum().clamp_min(1.0)


def topk_alignment_metric_sums(
    teacher_logits: torch.Tensor,
    student_logits: torch.Tensor,
    *,
    top_k: int = 64,
    mask: torch.Tensor | None = None,
) -> AlignmentMetricSums:
    """Summarize teacher/student high-probability alignment without averaging batches."""

    if teacher_logits.shape != student_logits.shape:
        raise ValueError("teacher_logits and student_logits must have identical shape")
    if teacher_logits.ndim != 3:
        raise ValueError("logits must be [batch, seq, vocab]")
    vocab = teacher_logits.shape[-1]
    k = min(max(int(top_k), 1), vocab)
    teacher_log_probs = F.log_softmax(teacher_logits.float(), dim=-1)
    student_log_probs = F.log_softmax(student_logits.float(), dim=-1)
    teacher_ids = torch.topk(teacher_log_probs, k=k, dim=-1, sorted=False).indices
    student_ids = torch.topk(student_log_probs, k=k, dim=-1, sorted=False).indices

    student_in_teacher = (student_ids.unsqueeze(-1) == teacher_ids.unsqueeze(-2)).any(dim=-1)
    overlap_ratio = student_in_teacher.float().sum(dim=-1) / float(k)
    student_top_probs = student_log_probs.gather(-1, student_ids).exp()
    student_overlap_mass = (student_top_probs * student_in_teacher.float()).sum(dim=-1)
    teacher_entropy = -(teacher_log_probs.exp() * teacher_log_probs).sum(dim=-1)
    student_entropy = -(student_log_probs.exp() * student_log_probs).sum(dim=-1)

    if mask is None:
        mask = torch.ones_like(overlap_ratio, dtype=torch.bool)
    if mask.shape != overlap_ratio.shape:
        raise ValueError("mask must match logits batch/sequence dimensions")
    mask_f = mask.to(device=overlap_ratio.device, dtype=torch.float32)
    return AlignmentMetricSums(
        token_count=mask_f.sum(),
        topk_overlap_sum=(overlap_ratio * mask_f).sum(),
        student_overlap_mass_sum=(student_overlap_mass * mask_f).sum(),
        teacher_entropy_sum=(teacher_entropy * mask_f).sum(),
        student_entropy_sum=(student_entropy * mask_f).sum(),
    )


def chunked_distillation_loss(
    teacher_hidden: torch.Tensor | None,
    student_hidden: torch.Tensor,
    teacher_lm_head: torch.nn.Module | None,
    student_lm_head: torch.nn.Module,
    labels: torch.Tensor,
    *,
    ce_weight: float = 1.0,
    kl_weight: float = 1.0,
    top_k: int = 64,
    temperature: float = 1.0,
    logit_chunk_size: int = 512,
    ignore_index: int = -100,
    position_weight_alpha: float = 0.0,
    checkpoint_chunks: bool = True,
    compact_selected_tokens: bool = False,
    compute_alignment_metrics: bool = False,
    kl_direction: str = "forward",
) -> DistillationLossOutput:
    """Compute CE + distillation KL without retaining `[B, S, vocab]` logits.

    Each chunk is activation-checkpointed by default. Forward stores only scalar
    chunk losses; backward recomputes one vocabulary chunk at a time.
    """

    if kl_weight != 0 or compute_alignment_metrics:
        if teacher_hidden is None or teacher_lm_head is None:
            raise ValueError("teacher hidden states and lm_head are required for KL or alignment metrics")
        if teacher_hidden.shape[:2] != student_hidden.shape[:2]:
            raise ValueError("teacher_hidden and student_hidden must share batch/sequence dimensions")
    if labels.shape != student_hidden.shape[:2]:
        raise ValueError("labels must match hidden batch/sequence dimensions")
    if logit_chunk_size <= 0:
        raise ValueError("logit_chunk_size must be positive")
    if compact_selected_tokens and position_weight_alpha != 0:
        raise ValueError(
            "compact_selected_tokens requires position_weight_alpha=0"
        )

    shifted_labels = labels[:, 1:]
    valid_mask = shifted_labels.ne(ignore_index)
    token_count = valid_mask.sum().to(student_hidden.device)
    if not bool(valid_mask.any()):
        # A grouped FSDP slot may contain an EOS-only trajectory on one rank
        # while peer ranks still have scored actions. Keep a zero-valued graph
        # through both the student body and lm_head so every rank executes the
        # same backward collectives without adding supervised tokens.
        graph_zero = (
            student_lm_head(student_hidden[:, :1, :]).float().sum() * 0.0
        )
        detached_zero = graph_zero.detach()
        return DistillationLossOutput(
            loss=graph_zero,
            ce_loss=detached_zero,
            kl_loss=detached_zero,
            token_count=token_count.detach(),
            ce_sum=detached_zero,
            kl_sum=detached_zero,
            kl_weight_sum=detached_zero,
            alignment_token_count=detached_zero,
            topk_overlap_sum=detached_zero,
            student_overlap_mass_sum=detached_zero,
            teacher_entropy_sum=detached_zero,
            student_entropy_sum=detached_zero,
        )
    ce_sum = student_hidden.new_zeros((), dtype=torch.float32)
    kl_sum = student_hidden.new_zeros((), dtype=torch.float32)
    kl_weight_sum = student_hidden.new_zeros((), dtype=torch.float32)
    alignment_token_count = student_hidden.new_zeros((), dtype=torch.float32)
    topk_overlap_sum = student_hidden.new_zeros((), dtype=torch.float32)
    student_overlap_mass_sum = student_hidden.new_zeros((), dtype=torch.float32)
    teacher_entropy_sum = student_hidden.new_zeros((), dtype=torch.float32)
    student_entropy_sum = student_hidden.new_zeros((), dtype=torch.float32)
    max_pos = student_hidden.shape[1] - 1

    for start in range(0, max_pos, logit_chunk_size):
        end = min(start + logit_chunk_size, max_pos)
        chunk_labels = labels[:, start + 1 : end + 1]
        chunk_mask = chunk_labels.ne(ignore_index)
        if not bool(chunk_mask.any()):
            continue
        teacher_chunk = None if teacher_hidden is None else teacher_hidden[:, start:end, :].detach()
        student_chunk = student_hidden[:, start:end, :]
        if compact_selected_tokens:
            student_chunk = student_chunk[chunk_mask].unsqueeze(0)
            if teacher_chunk is not None:
                teacher_chunk = teacher_chunk[chunk_mask].unsqueeze(0)
            chunk_labels = chunk_labels[chunk_mask].unsqueeze(0)
            chunk_mask = torch.ones_like(chunk_labels, dtype=torch.bool)

        def make_chunk_loss(
            frozen_teacher_chunk: torch.Tensor | None,
            frozen_labels: torch.Tensor,
            frozen_mask: torch.Tensor,
            frozen_start: int,
        ):
            # Bind each chunk's tensors for checkpoint recomputation after the loop.
            def chunk_loss(hidden_chunk: torch.Tensor) -> tuple[torch.Tensor, ...]:
                student_logits = student_lm_head(hidden_chunk)
                ce = F.cross_entropy(
                    student_logits.reshape(-1, student_logits.shape[-1]),
                    frozen_labels.reshape(-1),
                    ignore_index=ignore_index,
                    reduction="sum",
                ).float()
                teacher_logits = None
                if kl_weight != 0 or compute_alignment_metrics:
                    assert teacher_lm_head is not None and frozen_teacher_chunk is not None
                    with torch.no_grad():
                        teacher_logits = teacher_lm_head(frozen_teacher_chunk)
                if kl_weight != 0 or compute_alignment_metrics:
                    assert teacher_logits is not None
                    kl = topk_union_kl(
                        teacher_logits,
                        student_logits,
                        top_k=top_k,
                        temperature=temperature,
                        mask=frozen_mask,
                        position_weight_alpha=position_weight_alpha,
                        start_position=frozen_start,
                        total_positions=max_pos,
                        reduction="sum",
                        direction=kl_direction,
                    ).float()
                else:
                    kl = student_logits.new_zeros((), dtype=torch.float32)
                if compute_alignment_metrics:
                    assert teacher_logits is not None
                    with torch.no_grad():
                        metrics = topk_alignment_metric_sums(
                            teacher_logits,
                            student_logits,
                            top_k=top_k,
                            mask=frozen_mask,
                        )
                    metric_values = (
                        metrics.token_count,
                        metrics.topk_overlap_sum,
                        metrics.student_overlap_mass_sum,
                        metrics.teacher_entropy_sum,
                        metrics.student_entropy_sum,
                    )
                else:
                    zero = student_logits.new_zeros((), dtype=torch.float32)
                    metric_values = (zero, zero, zero, zero, zero)
                return ce, kl, *metric_values

            return chunk_loss

        chunk_loss = make_chunk_loss(teacher_chunk, chunk_labels, chunk_mask, start)

        if checkpoint_chunks and student_chunk.requires_grad and not compute_alignment_metrics:
            chunk_outputs = checkpoint(
                chunk_loss,
                student_chunk,
                use_reentrant=False,
                preserve_rng_state=False,
            )
        else:
            chunk_outputs = chunk_loss(student_chunk)
        (
            chunk_ce,
            chunk_kl,
            chunk_alignment_tokens,
            chunk_overlap,
            chunk_overlap_mass,
            chunk_teacher_entropy,
            chunk_student_entropy,
        ) = chunk_outputs
        ce_sum = ce_sum + chunk_ce
        kl_sum = kl_sum + chunk_kl
        alignment_token_count = alignment_token_count + chunk_alignment_tokens
        topk_overlap_sum = topk_overlap_sum + chunk_overlap
        student_overlap_mass_sum = student_overlap_mass_sum + chunk_overlap_mass
        teacher_entropy_sum = teacher_entropy_sum + chunk_teacher_entropy
        student_entropy_sum = student_entropy_sum + chunk_student_entropy
        kl_weight_sum = kl_weight_sum + linear_position_weights(
            chunk_mask,
            alpha=position_weight_alpha,
            start_position=start,
            total_positions=max_pos,
        ).sum()

    ce_loss = ce_sum / token_count.clamp_min(1)
    kl_loss = kl_sum / kl_weight_sum.clamp_min(1.0)
    loss = ce_weight * ce_loss + kl_weight * kl_loss
    return DistillationLossOutput(
        loss=loss,
        ce_loss=ce_loss.detach(),
        kl_loss=kl_loss.detach(),
        token_count=token_count.detach(),
        ce_sum=ce_sum.detach(),
        kl_sum=kl_sum.detach(),
        kl_weight_sum=kl_weight_sum.detach(),
        alignment_token_count=alignment_token_count.detach(),
        topk_overlap_sum=topk_overlap_sum.detach(),
        student_overlap_mass_sum=student_overlap_mass_sum.detach(),
        teacher_entropy_sum=teacher_entropy_sum.detach(),
        student_entropy_sum=student_entropy_sum.detach(),
    )
