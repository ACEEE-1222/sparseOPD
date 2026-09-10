from __future__ import annotations

import math

import os


from typing import TYPE_CHECKING

import torch

import torch.nn.functional as F

if TYPE_CHECKING:
    from .core import BlockRoutingPlan

def _repeat_kv(key_or_value: torch.Tensor, query_heads: int) -> torch.Tensor:
    kv_heads = key_or_value.shape[1]
    if query_heads == kv_heads:
        return key_or_value
    if query_heads % kv_heads != 0:
        raise ValueError("query_heads must be divisible by kv_heads")
    return key_or_value.repeat_interleave(query_heads // kv_heads, dim=1)

def reference_attention(
    query_states: torch.Tensor,
    key_states: torch.Tensor,
    value_states: torch.Tensor,
    allowed_mask: torch.Tensor,
    scale: float | None = None,
    dropout_p: float = 0.0,
    training: bool = False,
    routing_plan: "BlockRoutingPlan | None" = None,
) -> torch.Tensor:
    """Reference sparse attention with a dense bool mask.

    Shapes are [batch, heads, seq, head_dim]. K/V may use fewer GQA heads.
    """

    del routing_plan
    query_heads = query_states.shape[1]
    key_states = _repeat_kv(key_states, query_heads)
    value_states = _repeat_kv(value_states, query_heads)
    scale = scale if scale is not None else 1.0 / math.sqrt(query_states.shape[-1])

    scores = torch.matmul(query_states, key_states.transpose(-2, -1)) * scale
    scores = scores.masked_fill(~allowed_mask, torch.finfo(scores.dtype).min)
    probs = F.softmax(scores.float(), dim=-1).to(query_states.dtype)
    probs = torch.nan_to_num(probs)
    probs = F.dropout(probs, p=dropout_p, training=training)
    return torch.matmul(probs, value_states)

def _cu_seqlens(batch: int, seq_len: int, device: torch.device) -> torch.Tensor:
    return torch.arange(0, (batch + 1) * seq_len, step=seq_len, device=device, dtype=torch.int32)

def _block_sparse_base_mask(routing_plan: "BlockRoutingPlan", query_heads: int, kv_heads: int) -> torch.Tensor:
    if routing_plan.block_size != 128:
        raise ValueError("block_sparse backend currently requires block_size=128")
    if query_heads % kv_heads != 0:
        raise ValueError("query_heads must be divisible by kv_heads for GQA routing")
    if routing_plan.selected_blocks.shape[1] != kv_heads:
        raise ValueError("routing plan must contain one block mask per KV head")
    return routing_plan.selected_blocks.contiguous()

def _block_sparse_head_mask_type(query_heads: int, kv_heads: int, device: torch.device) -> torch.Tensor:
    """Map each query head to its KV-group block mask using one-based ids."""

    if query_heads % kv_heads != 0:
        raise ValueError("query_heads must be divisible by kv_heads for GQA routing")
    group_size = query_heads // kv_heads
    return torch.arange(1, kv_heads + 1, device=device, dtype=torch.int32).repeat_interleave(group_size)

def _use_expanded_gqa_mask(device: torch.device) -> bool:
    override = os.environ.get("SPARSE_OPD_BLOCK_SPARSE_EXPAND_GQA_MASK")
    if override not in {None, "0", "1"}:
        raise ValueError(
            "SPARSE_OPD_BLOCK_SPARSE_EXPAND_GQA_MASK must be 0 or 1 when set"
        )
    if override is not None:
        return override == "1"
    return torch.cuda.get_device_capability(device) >= (12, 0)

def _block_sparse_gqa_func(
    q_unpad: torch.Tensor,
    k_unpad: torch.Tensor,
    v_unpad: torch.Tensor,
    cu_q: torch.Tensor,
    cu_k: torch.Tensor,
    head_mask_type: torch.Tensor,
    streaming_info: torch.Tensor,
    base_blockmask: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    dropout_p: float,
    deterministic: bool,
    softmax_scale: float | None,
    is_causal: bool,
):
    """Call the extension without renumbering shared GQA mask ids per Q head."""

    if _use_expanded_gqa_mask(q_unpad.device):
        try:
            from block_sparse_attn import block_sparse_attn_func
        except Exception as exc:
            raise ImportError(
                "The installed block_sparse_attn extension does not expose the legacy expanded-mask API."
            ) from exc
        query_heads = q_unpad.shape[1]
        kv_heads = k_unpad.shape[1]
        if query_heads % kv_heads != 0:
            raise ValueError("query_heads must be divisible by kv_heads for GQA routing")
        expanded_blockmask = base_blockmask.repeat_interleave(
            query_heads // kv_heads, dim=1
        ).contiguous()
        return block_sparse_attn_func(
            q_unpad,
            k_unpad,
            v_unpad,
            cu_q,
            cu_k,
            torch.ones(query_heads, device=q_unpad.device, dtype=torch.int32),
            streaming_info,
            expanded_blockmask,
            max_seqlen_q,
            max_seqlen_k,
            dropout_p,
            deterministic=deterministic,
            softmax_scale=softmax_scale,
            is_causal=is_causal,
            exact_streaming=False,
            return_attn_probs=False,
        )

    try:
        from block_sparse_attn.block_sparse_attn_interface import BlockSparseAttnFunc
    except Exception as exc:
        raise ImportError(
            "The installed block_sparse_attn extension does not expose the grouped-mask autograd API."
        ) from exc

    return BlockSparseAttnFunc.apply(
        q_unpad,
        k_unpad,
        v_unpad,
        cu_q,
        cu_k,
        128,
        128,
        head_mask_type,
        streaming_info,
        base_blockmask,
        max_seqlen_q,
        max_seqlen_k,
        dropout_p,
        softmax_scale,
        is_causal,
        False,
        False,
        -1,
        -1,
        deterministic,
        torch.is_grad_enabled(),
    )

def block_sparse_attention(
    query_states: torch.Tensor,
    key_states: torch.Tensor,
    value_states: torch.Tensor,
    allowed_mask: torch.Tensor | None = None,
    scale: float | None = None,
    dropout_p: float = 0.0,
    training: bool = False,
    routing_plan: "BlockRoutingPlan | None" = None,
) -> torch.Tensor:
    """Block-sparse CUDA backend adapter.

    Public backend name: ``block_sparse``. Internally this calls the installed
    ``block_sparse_attn`` extension. Inputs are [B, H, S, D] and K/V may have
    fewer heads for GQA. The routing plan stays block-level; the dense token mask
    is accepted only for signature compatibility.
    """

    del allowed_mask
    if routing_plan is None:
        raise ValueError("block_sparse backend requires routing_plan")
    if not query_states.is_cuda:
        raise RuntimeError("block_sparse backend requires CUDA tensors")
    if dropout_p != 0.0 and training:
        raise NotImplementedError("block_sparse backend dropout is not enabled in this adapter yet")

    batch, query_heads, query_len, head_dim = query_states.shape
    key_batch, kv_heads, key_len, key_dim = key_states.shape
    if batch != key_batch or head_dim != key_dim:
        raise ValueError("query/key batch and head_dim must match")
    if value_states.shape != (batch, kv_heads, key_len, head_dim):
        raise ValueError("value_states must match key_states shape")

    q_unpad = query_states.transpose(1, 2).contiguous().view(batch * query_len, query_heads, head_dim)
    k_unpad = key_states.transpose(1, 2).contiguous().view(batch * key_len, kv_heads, head_dim)
    v_unpad = value_states.transpose(1, 2).contiguous().view(batch * key_len, kv_heads, head_dim)
    cu_q = _cu_seqlens(batch, query_len, query_states.device)
    cu_k = _cu_seqlens(batch, key_len, query_states.device)

    head_mask_type = _block_sparse_head_mask_type(query_heads, kv_heads, query_states.device)
    streaming_info = torch.zeros(query_heads * 2, device=query_states.device, dtype=torch.int32)
    base_blockmask = _block_sparse_base_mask(routing_plan, query_heads, kv_heads)

    result = _block_sparse_gqa_func(
        q_unpad,
        k_unpad,
        v_unpad,
        cu_q,
        cu_k,
        head_mask_type,
        streaming_info,
        base_blockmask,
        max_seqlen_q=query_len,
        max_seqlen_k=key_len,
        dropout_p=dropout_p if training else 0.0,
        deterministic=True,
        softmax_scale=scale,
        is_causal=True,
    )
    out_unpad = result[0] if isinstance(result, tuple) else result
    return out_unpad.view(batch, query_len, query_heads, head_dim).transpose(1, 2).contiguous()

_compiled_flex = None


def flex_attention_backend(query_states, key_states, value_states, allowed_mask=None,
                           scale=None, dropout_p=0.0, training=False, routing_plan=None):
    """Execute the compact block route with PyTorch FlexAttention."""
    from torch.nn.attention.flex_attention import BlockMask, flex_attention
    global _compiled_flex
    if dropout_p:
        raise ValueError("FlexAttention requires attention_dropout=0")
    plan = routing_plan
    groups = query_states.shape[1] // key_states.shape[1]
    selected = plan.selected_blocks.repeat_interleave(groups, dim=1)
    counts = selected.sum(-1).to(torch.int32)
    indices = selected.to(torch.int32).argsort(dim=-1, descending=True, stable=True).to(torch.int32)
    offset = plan.query_positions[0]

    def causal(batch, head, query, key):
        return query + offset >= key

    mask = BlockMask.from_kv_blocks(counts, indices, BLOCK_SIZE=plan.block_size,
        mask_mod=causal, seq_lengths=(query_states.shape[-2], key_states.shape[-2]))
    if _compiled_flex is None:
        _compiled_flex = torch.compile(flex_attention, dynamic=True)
    return _compiled_flex(query_states, key_states, value_states, block_mask=mask,
                          scale=scale, enable_gqa=groups != 1)


def sparse_attention_backend(name):
    return {"reference": reference_attention, "block_sparse": block_sparse_attention,
            "flex_attention": flex_attention_backend}[name]
