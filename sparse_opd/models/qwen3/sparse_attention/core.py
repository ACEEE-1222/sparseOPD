from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class SparseAttentionConfig:
    mode: str = "block_topk"
    block_size: int = 128
    sink_blocks: int = 1
    local_blocks: int = 16
    topk_global_blocks: int = 15
    attention_top_p: float = 0.8
    attention_top_p_temperature: float = 0.1
    routing_granularity: str = "kv_group"
    scorer: str = "normalized_mean_qk"
    backend: str = "reference"
    prefill_backend: str | None = None
    decode_backend: str | None = None
    cache_key_block_summaries: bool = True
    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "SparseAttentionConfig":
        if data is None:
            return cls()
        valid = {field.name for field in cls.__dataclass_fields__.values()}
        return cls(**{key: value for key, value in data.items() if key in valid})

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def backend_for_phase(self, phase: str) -> str:
        if phase == "prefill":
            return self.prefill_backend or self.backend
        if phase == "decode":
            return self.decode_backend or self.backend
        raise ValueError(f"Unknown attention phase: {phase}")

    def validate(self) -> None:
        if self.mode not in {"block_topk", "block_topp"}:
            raise ValueError(f"Unsupported sparse attention mode: {self.mode}")
        if self.block_size <= 0:
            raise ValueError("block_size must be positive")
        if min(self.sink_blocks, self.local_blocks, self.topk_global_blocks) < 0:
            raise ValueError("block budgets must be non-negative")
        if not 0.0 < self.attention_top_p <= 1.0:
            raise ValueError("attention_top_p must be in (0, 1]")
        if self.attention_top_p_temperature <= 0.0:
            raise ValueError("attention_top_p_temperature must be positive")
        if self.routing_granularity != "kv_group":
            raise ValueError("routing_granularity must be kv_group")
        if self.scorer != "normalized_mean_qk":
            raise ValueError("scorer must be normalized_mean_qk")
        for backend in (self.backend, self.prefill_backend, self.decode_backend):
            if backend is not None and backend not in {"reference", "block_sparse", "flex_attention", "eager", "sdpa", "flash_attention_2"}:
                raise ValueError(f"Unsupported attention backend: {backend}")



@dataclass
class BlockRoutingPlan:
    """Block-level route with optional dense debug mask."""

    selected_blocks: torch.Tensor
    block_size: int
    query_positions: torch.Tensor
    key_positions: torch.Tensor
    query_heads: int
    kv_heads: int
    attention_mask: torch.Tensor | None = None
    _allowed: torch.Tensor | None = None

    @property
    def allowed(self) -> torch.Tensor:
        if self._allowed is None:
            self._allowed = dense_allowed_mask_from_blocks(
                self.selected_blocks,
                self.block_size,
                self.query_positions,
                self.key_positions,
                self.query_heads,
                self.kv_heads,
                self.attention_mask,
            )
        return self._allowed

    @property
    def shape(self) -> torch.Size:
        return self.allowed.shape


def _ceil_div(value: int, divisor: int) -> int:
    return (value + divisor - 1) // divisor


def _block_means(states: torch.Tensor, block_size: int) -> torch.Tensor:
    batch, heads, seq_len, dim = states.shape
    num_blocks = _ceil_div(seq_len, block_size)
    pad_len = num_blocks * block_size - seq_len
    if pad_len:
        states = F.pad(states, (0, 0, 0, pad_len))
    states = states.view(batch, heads, num_blocks, block_size, dim)
    if not pad_len:
        return states.mean(dim=3)

    valid = torch.ones(seq_len, device=states.device, dtype=states.dtype)
    valid = F.pad(valid, (0, pad_len)).view(1, 1, num_blocks, block_size, 1)
    return (states * valid).sum(dim=3) / valid.sum(dim=3).clamp_min(1)


def normalized_key_block_summaries(key_states: torch.Tensor, block_size: int) -> torch.Tensor:
    """Return the normalized block means used by the routing scorer."""

    if key_states.ndim != 4:
        raise ValueError("key_states must be [batch, kv_heads, key_len, head_dim]")
    if key_states.shape[-2] == 0:
        return key_states.new_empty((*key_states.shape[:2], 0, key_states.shape[-1]))
    return F.normalize(_block_means(key_states, block_size), dim=-1)


def top_p_block_mask_from_scores(
    scores: torch.Tensor,
    valid_blocks: torch.Tensor,
    *,
    top_p: float,
    temperature: float,
) -> torch.Tensor:
    """Select the minimal valid block set reaching proxy probability ``top_p``.

    Sorting is stable, so equal scores prefer the lower block id from the
    original ascending block order. Accumulation is always FP32.
    """

    if scores.shape != valid_blocks.shape:
        raise ValueError("scores and valid_blocks must have identical shapes")
    if not 0.0 < top_p <= 1.0:
        raise ValueError("top_p must be in (0, 1]")
    if temperature <= 0.0:
        raise ValueError("temperature must be positive")
    if not valid_blocks.any(dim=-1).all():
        raise ValueError("every top-p row must contain at least one valid block")
    if top_p == 1.0:
        return valid_blocks.clone()

    masked_scores = scores.masked_fill(~valid_blocks, -torch.inf)
    probabilities = F.softmax(masked_scores.float() / temperature, dim=-1)
    sorted_probabilities, sorted_ids = probabilities.sort(
        dim=-1,
        descending=True,
        stable=True,
    )
    sorted_valid = valid_blocks.gather(-1, sorted_ids)
    cumulative_before = sorted_probabilities.cumsum(dim=-1) - sorted_probabilities
    take_sorted = (cumulative_before < top_p) & sorted_valid
    selected = torch.zeros_like(valid_blocks)
    selected.scatter_(dim=-1, index=sorted_ids, src=take_sorted)
    return selected


def _default_positions(seq_len: int, device: torch.device) -> torch.Tensor:
    return torch.arange(seq_len, device=device, dtype=torch.long)


def _expand_attention_mask(attention_mask: torch.Tensor | None, shape: torch.Size) -> torch.Tensor | None:
    if attention_mask is None:
        return None
    if attention_mask.dtype == torch.bool:
        allowed = attention_mask
    else:
        allowed = attention_mask >= 0
    while allowed.ndim < len(shape):
        allowed = allowed.unsqueeze(1)
    return allowed.expand(shape)


def dense_allowed_mask_from_blocks(
    selected_blocks: torch.Tensor,
    block_size: int,
    query_positions: torch.Tensor,
    key_positions: torch.Tensor,
    query_heads: int,
    kv_heads: int,
    attention_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    batch = selected_blocks.shape[0]
    query_len = query_positions.numel()
    key_len = key_positions.numel()
    if query_heads % kv_heads != 0:
        raise ValueError("query_heads must be divisible by kv_heads for GQA routing")

    group_size = query_heads // kv_heads
    device = selected_blocks.device
    q_block_ordinals = torch.arange(query_len, device=device, dtype=torch.long) // block_size
    k_blocks = (key_positions.to(device) // block_size).view(1, 1, 1, key_len)
    block_allowed = selected_blocks.repeat_interleave(group_size, dim=1)
    block_allowed = block_allowed.index_select(2, q_block_ordinals)
    block_allowed = block_allowed.gather(-1, k_blocks.expand(batch, query_heads, query_len, key_len))

    causal_allowed = key_positions.to(device).view(1, 1, 1, key_len) <= query_positions.to(device).view(1, 1, query_len, 1)
    allowed = block_allowed & causal_allowed
    external_allowed = _expand_attention_mask(attention_mask, allowed.shape)
    if external_allowed is not None:
        allowed = allowed & external_allowed
    return allowed


def build_block_routing_plan(
    query_states: torch.Tensor,
    key_states: torch.Tensor,
    config: SparseAttentionConfig,
    attention_mask: torch.Tensor | None = None,
    query_positions: torch.Tensor | None = None,
    key_positions: torch.Tensor | None = None,
    materialize_dense_mask: bool = True,
    normalized_key_summaries: torch.Tensor | None = None,
) -> BlockRoutingPlan:
    """Build a sink + local + pooled-QK top-k block route.

    query_states: [batch, query_heads, query_len, head_dim]
    key_states: [batch, kv_heads, key_len, head_dim]
    """

    config.validate()
    if query_states.ndim != 4 or key_states.ndim != 4:
        raise ValueError("query_states and key_states must be [batch, heads, seq, dim]")

    batch, query_heads, query_len, dim = query_states.shape
    key_batch, kv_heads, key_len, key_dim = key_states.shape
    if batch != key_batch or dim != key_dim:
        raise ValueError("query/key batch and head_dim must match")
    if query_heads % kv_heads != 0:
        raise ValueError("query_heads must be divisible by kv_heads for GQA routing")

    device = query_states.device
    block_size = config.block_size
    query_positions = _default_positions(query_len, device) if query_positions is None else query_positions.to(device)
    key_positions = _default_positions(key_len, device) if key_positions is None else key_positions.to(device)
    if query_positions.ndim != 1 or key_positions.ndim != 1:
        raise ValueError("Only standard un-packed 1D positions are supported")

    num_query_blocks = _ceil_div(query_len, block_size)
    num_key_blocks = _ceil_div(key_len, block_size)
    if normalized_key_summaries is not None:
        expected_shape = (batch, kv_heads, num_key_blocks, dim)
        if normalized_key_summaries.shape != expected_shape:
            raise ValueError(
                "normalized_key_summaries must have shape "
                f"{expected_shape}, got {tuple(normalized_key_summaries.shape)}"
            )
        if normalized_key_summaries.device != device:
            raise ValueError("normalized_key_summaries must be on the query/key device")
        if normalized_key_summaries.dtype != key_states.dtype:
            raise ValueError("normalized_key_summaries must match key_states dtype")
    group_size = query_heads // kv_heads
    query_anchor_indices = torch.arange(0, query_len, block_size, device=device, dtype=torch.long)
    query_block_ids = query_positions.index_select(0, query_anchor_indices).div(block_size, rounding_mode="floor")
    key_block_ids = torch.arange(num_key_blocks, device=device, dtype=torch.long)

    key_grid = key_block_ids.view(1, num_key_blocks)
    if config.mode == "block_topk":
        local_start = (query_block_ids - config.local_blocks + 1).clamp_min(0)
        local_end = (query_block_ids + 1).clamp_max(num_key_blocks)
        sink_selected = key_grid < min(config.sink_blocks, num_key_blocks)
        local_selected = (key_grid >= local_start.view(num_query_blocks, 1)) & (
            key_grid < local_end.view(num_query_blocks, 1)
        )
        base_selected = sink_selected | local_selected
        selected_blocks = base_selected.view(1, 1, num_query_blocks, num_key_blocks).expand(
            batch, kv_heads, num_query_blocks, num_key_blocks
        ).clone()
    else:
        local_start = None
        selected_blocks = torch.zeros(
            batch,
            kv_heads,
            num_query_blocks,
            num_key_blocks,
            dtype=torch.bool,
            device=device,
        )

    needs_scores = config.mode == "block_topp" or config.topk_global_blocks > 0
    if needs_scores:
        query_anchors = query_states.index_select(2, query_anchor_indices)
        query_anchors = query_anchors.view(batch, kv_heads, group_size, num_query_blocks, dim).mean(dim=2)
        query_anchors = F.normalize(query_anchors, dim=-1)
        key_summaries = normalized_key_summaries
        if key_summaries is None:
            key_summaries = normalized_key_block_summaries(key_states, block_size)
        scores = torch.matmul(query_anchors, key_summaries.transpose(-1, -2))

        if config.mode == "block_topk":
            assert local_start is not None
            global_candidates = (key_grid >= config.sink_blocks) & (
                key_grid < local_start.view(num_query_blocks, 1)
            )
            scores = scores.masked_fill(~global_candidates.view(1, 1, num_query_blocks, num_key_blocks), -torch.inf)
            topk = min(config.topk_global_blocks, num_key_blocks)
            if topk > 0:
                top_values, top_indices = scores.topk(k=topk, dim=-1, sorted=False)
                global_selected = torch.zeros_like(selected_blocks)
                global_selected.scatter_(dim=-1, index=top_indices, src=top_values.isfinite())
                selected_blocks |= global_selected
        else:
            causal_candidates = key_grid <= query_block_ids.view(num_query_blocks, 1)
            causal_candidates = causal_candidates.view(
                1, 1, num_query_blocks, num_key_blocks
            ).expand(batch, kv_heads, -1, -1)

            # Use the anchor token's key for the current block during prefill so
            # routing stays strictly causal without leaking future block keys.
            query_anchor_positions = query_positions.index_select(0, query_anchor_indices)
            current_key_indices = torch.searchsorted(key_positions, query_anchor_positions)
            safe_key_indices = current_key_indices.clamp_max(max(key_len - 1, 0))
            current_keys = F.normalize(key_states.index_select(2, safe_key_indices), dim=-1)
            current_scores = (query_anchors * current_keys).sum(dim=-1)
            current_valid = current_key_indices < key_len
            if key_len:
                current_valid &= key_positions.index_select(0, safe_key_indices).eq(query_anchor_positions)
            current_block_ids = query_block_ids.clamp(0, max(num_key_blocks - 1, 0))
            current_score_indices = current_block_ids.view(1, 1, -1, 1).expand(batch, kv_heads, -1, -1)
            existing_current_scores = scores.gather(-1, current_score_indices).squeeze(-1)
            current_scores = torch.where(
                current_valid.view(1, 1, -1),
                current_scores,
                existing_current_scores,
            ).to(dtype=scores.dtype)
            scores.scatter_(-1, current_score_indices, current_scores.unsqueeze(-1))

            selected_blocks = top_p_block_mask_from_scores(
                scores,
                causal_candidates,
                top_p=config.attention_top_p,
                temperature=config.attention_top_p_temperature,
            )

    allowed = None
    if materialize_dense_mask:
        allowed = dense_allowed_mask_from_blocks(
            selected_blocks,
            block_size,
            query_positions,
            key_positions,
            query_heads,
            kv_heads,
            attention_mask,
        )

    return BlockRoutingPlan(
        selected_blocks=selected_blocks,
        block_size=block_size,
        query_positions=query_positions,
        key_positions=key_positions,
        query_heads=query_heads,
        kv_heads=kv_heads,
        attention_mask=attention_mask,
        _allowed=allowed,
    )
