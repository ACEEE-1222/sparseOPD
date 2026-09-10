import torch
from sparse_opd.models.qwen3.sparse_attention.core import SparseAttentionConfig, build_block_routing_plan
from sparse_opd.models.qwen3.sparse_attention.backends import reference_attention


def test_all_visible_route_matches_causal_attention():
    torch.manual_seed(0)
    q, k, v = [torch.randn(1, 2, 12, 8) for _ in range(3)]
    config = SparseAttentionConfig(block_size=4, local_blocks=4)
    plan = build_block_routing_plan(q, k, config)
    actual = reference_attention(q, k, v, plan.allowed)
    expected = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
    torch.testing.assert_close(actual, expected)


def test_topk_budget_is_causal_and_keeps_sink_and_local():
    torch.manual_seed(1)
    q, k = torch.randn(1, 4, 32, 8), torch.randn(1, 2, 32, 8)
    config = SparseAttentionConfig(block_size=4, sink_blocks=1, local_blocks=2, topk_global_blocks=2)
    plan = build_block_routing_plan(q, k, config)
    assert not plan.allowed.triu(1).any()
    assert int(plan.selected_blocks.sum(-1).max()) == 5
    assert plan.selected_blocks[:, :, -1, 0].all()
    assert plan.selected_blocks[:, :, -1, -2:].all()
