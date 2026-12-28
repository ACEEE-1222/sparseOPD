import torch
from torch import nn
from sparse_opd.training.losses import chunked_distillation_loss, topk_union_kl, causal_lm_loss


def test_topk_union_kl_matches_full_when_k_covers_vocab() -> None:
    torch.manual_seed(0)
    teacher = torch.randn(2, 3, 11)
    student = torch.randn(2, 3, 11)
    approx = topk_union_kl(teacher, student, top_k=11)
    teacher_logp = torch.log_softmax(teacher, dim=-1)
    student_logp = torch.log_softmax(student, dim=-1)
    full = torch.sum(teacher_logp.exp() * (teacher_logp - student_logp), dim=-1).mean()
    assert torch.allclose(approx, full, atol=1e-6)

def test_topk_union_reverse_kl_matches_full_when_k_covers_vocab() -> None:
    torch.manual_seed(7)
    teacher = torch.randn(2, 3, 11)
    student = torch.randn(2, 3, 11)
    approx = topk_union_kl(
        teacher,
        student,
        top_k=11,
        direction="reverse",
    )
    teacher_logp = torch.log_softmax(teacher, dim=-1)
    student_logp = torch.log_softmax(student, dim=-1)
    full = torch.sum(
        student_logp.exp() * (student_logp - teacher_logp),
        dim=-1,
    ).mean()
    assert torch.allclose(approx, full, atol=1e-6)

def test_chunked_distillation_loss_matches_non_chunked_ce() -> None:
    torch.manual_seed(1)
    student_hidden = torch.randn(2, 5, 7, requires_grad=True)
    teacher_hidden = torch.randn(2, 5, 7)
    teacher_head = nn.Linear(7, 13, bias=False)
    student_head = nn.Linear(7, 13, bias=False)
    labels = torch.randint(0, 13, (2, 5))
    out = chunked_distillation_loss(
        teacher_hidden,
        student_hidden,
        teacher_head,
        student_head,
        labels,
        ce_weight=1.0,
        kl_weight=0.0,
        logit_chunk_size=2,
    )
    full_logits = student_head(student_hidden)
    expected = causal_lm_loss(full_logits, labels)
    assert torch.allclose(out.loss, expected, atol=1e-6)
    out.loss.backward()
    assert student_hidden.grad is not None
    assert student_head.weight.grad is not None

def test_chunk_checkpoint_matches_eager_loss_and_gradients() -> None:
    torch.manual_seed(2)
    teacher_hidden = torch.randn(1, 7, 5)
    hidden_eager = torch.randn(1, 7, 5, requires_grad=True)
    hidden_checkpoint = hidden_eager.detach().clone().requires_grad_(True)
    teacher_head = nn.Linear(5, 9, bias=False)
    teacher_head.requires_grad_(False)
    student_eager = nn.Linear(5, 9, bias=False)
    student_checkpoint = nn.Linear(5, 9, bias=False)
    student_checkpoint.load_state_dict(student_eager.state_dict())
    labels = torch.randint(0, 9, (1, 7))

    eager = chunked_distillation_loss(
        teacher_hidden,
        hidden_eager,
        teacher_head,
        student_eager,
        labels,
        top_k=9,
        logit_chunk_size=2,
        position_weight_alpha=1.0,
        checkpoint_chunks=False,
    )
    checked = chunked_distillation_loss(
        teacher_hidden,
        hidden_checkpoint,
        teacher_head,
        student_checkpoint,
        labels,
        top_k=9,
        logit_chunk_size=2,
        position_weight_alpha=1.0,
        checkpoint_chunks=True,
    )
    assert torch.allclose(eager.loss, checked.loss, atol=1e-6)
    eager.loss.backward()
    checked.loss.backward()
    assert torch.allclose(hidden_eager.grad, hidden_checkpoint.grad, atol=1e-6)
    assert torch.allclose(student_eager.weight.grad, student_checkpoint.weight.grad, atol=1e-6)
    assert teacher_head.weight.grad is None


def test_compact_selected_projection_matches_dense_path_loss_and_gradients() -> None:
    torch.manual_seed(13)
    teacher_hidden = torch.randn(2, 7, 5)
    dense_hidden = torch.randn(2, 7, 5, requires_grad=True)
    compact_hidden = dense_hidden.detach().clone().requires_grad_(True)
    teacher_head = nn.Linear(5, 11, bias=False)
    teacher_head.requires_grad_(False)
    dense_head = nn.Linear(5, 11, bias=False)
    compact_head = nn.Linear(5, 11, bias=False)
    compact_head.load_state_dict(dense_head.state_dict())
    labels = torch.full((2, 7), -100)
    labels[0, 2] = 3
    labels[0, 6] = 7
    labels[1, 4] = 5

    dense = chunked_distillation_loss(
        teacher_hidden,
        dense_hidden,
        teacher_head,
        dense_head,
        labels,
        ce_weight=0.0,
        kl_weight=1.0,
        top_k=11,
        logit_chunk_size=3,
        checkpoint_chunks=False,
    )
    compact = chunked_distillation_loss(
        teacher_hidden,
        compact_hidden,
        teacher_head,
        compact_head,
        labels,
        ce_weight=0.0,
        kl_weight=1.0,
        top_k=11,
        logit_chunk_size=3,
        checkpoint_chunks=False,
        compact_selected_tokens=True,
    )

    torch.testing.assert_close(compact.loss, dense.loss)
    dense.loss.backward()
    compact.loss.backward()
    torch.testing.assert_close(compact_hidden.grad, dense_hidden.grad)
    torch.testing.assert_close(compact_head.weight.grad, dense_head.weight.grad)


def test_compact_selected_projection_only_materializes_selected_logits() -> None:
    teacher_hidden = torch.randn(1, 7, 5)
    student_hidden = torch.randn(1, 7, 5)
    teacher_head = CountingLinear(5, 11)
    student_head = CountingLinear(5, 11)
    labels = torch.full((1, 7), -100)
    labels[0, 2] = 3
    labels[0, 6] = 7

    output = chunked_distillation_loss(
        teacher_hidden,
        student_hidden,
        teacher_head,
        student_head,
        labels,
        ce_weight=0.0,
        kl_weight=1.0,
        top_k=11,
        logit_chunk_size=3,
        checkpoint_chunks=False,
        compact_selected_tokens=True,
    )

    assert output.token_count == 2
    assert teacher_head.projected_positions == 2
    assert student_head.projected_positions == 2


class CountingLinear(nn.Linear):
    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__(in_features, out_features, bias=False)
        self.projected_positions = 0

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        self.projected_positions += input.numel() // input.shape[-1]
        return super().forward(input)
