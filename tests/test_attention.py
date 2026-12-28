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


def test_block_topp_is_causal_monotonic_and_no_future_leak():
    import pytest

    torch.manual_seed(101)
    query = torch.randn(1, 4, 16, 8)
    keys = torch.randn(1, 2, 16, 8)
    common = dict(
        mode="block_topp",
        block_size=2,
        sink_blocks=0,
        local_blocks=0,
        topk_global_blocks=0,
        attention_top_p_temperature=0.1,
    )
    low = build_block_routing_plan(query, keys, SparseAttentionConfig(attention_top_p=0.8, **common))
    high = build_block_routing_plan(query, keys, SparseAttentionConfig(attention_top_p=0.95, **common))
    assert not low.allowed.triu(1).any()
    assert not (low.selected_blocks & ~high.selected_blocks).any()

    # Modifying future keys inside block 1 must not alter block 1's route.
    q2 = torch.randn(1, 2, 8, 4)
    k2 = torch.randn(1, 1, 8, 4)
    k2_mod = k2.clone()
    k2_mod[:, :, 5:8] = torch.randn_like(k2_mod[:, :, 5:8]) * 100
    cfg = SparseAttentionConfig(mode="block_topp", block_size=4, attention_top_p=0.8, attention_top_p_temperature=0.1)
    s1 = build_block_routing_plan(q2, k2, cfg, materialize_dense_mask=False).selected_blocks
    s2 = build_block_routing_plan(q2, k2_mod, cfg, materialize_dense_mask=False).selected_blocks
    assert torch.equal(s1[:, :, 1], s2[:, :, 1])

    with pytest.raises(ValueError, match="attention_top_p"):
        SparseAttentionConfig(mode="block_topp", attention_top_p=0.0).validate()
