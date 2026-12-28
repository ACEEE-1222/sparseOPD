from __future__ import annotations

from typing import Any

import torch
from torch import nn
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.qwen3.modeling_qwen3 import eager_attention_forward

from ..modeling_qwen3 import Qwen3RMSNorm, apply_rotary_pos_emb
from .backends import sparse_attention_backend
from .cache import get_sparse_dynamic_cache
from .core import (
    SparseAttentionConfig,
    build_block_routing_plan,
)


DENSE_ATTENTION_BACKENDS = frozenset({"eager", "sdpa", "flash_attention_2"})


def dense_attention_interface(name: str):
    if name == "eager":
        return eager_attention_forward
    if name in DENSE_ATTENTION_BACKENDS:
        return ALL_ATTENTION_FUNCTIONS[name]
    raise ValueError(f"Unknown dense attention backend: {name}")


class SparseQwen3Attention(nn.Module):
    """Qwen3 self-attention with sink + local + block-topk routing."""

    def __init__(self, config, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
        self.num_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        self.scaling = self.head_dim**-0.5
        self.attention_dropout = getattr(config, "attention_dropout", 0.0)
        self.sliding_window = getattr(config, "sliding_window", None)
        self.is_causal = True

        bias = getattr(config, "attention_bias", False)
        self.q_proj = nn.Linear(config.hidden_size, self.num_heads * self.head_dim, bias=bias)
        self.k_proj = nn.Linear(config.hidden_size, self.num_key_value_heads * self.head_dim, bias=bias)
        self.v_proj = nn.Linear(config.hidden_size, self.num_key_value_heads * self.head_dim, bias=bias)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, config.hidden_size, bias=bias)
        self.q_norm = Qwen3RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = Qwen3RMSNorm(self.head_dim, eps=config.rms_norm_eps)

        sparse_data = getattr(config, "sparse_attention", None)
        self.sparse_config = SparseAttentionConfig.from_dict(sparse_data)

    def _positions(
        self,
        seq_len: int,
        device: torch.device,
        cache_position: torch.Tensor | None,
        *,
        key_len: int | None = None,
    ) -> torch.Tensor:
        if cache_position is None:
            # Some Transformers model families (notably Ministral 3 in 5.5.x)
            # append to DynamicCache without forwarding cache_position to the
            # attention module. After the cache update, the current queries
            # occupy the final ``seq_len`` slots of the KV cache; resetting
            # them to positions [0, seq_len) corrupts causal masking and block
            # routing during every cached decode step.
            start = max(0, key_len - seq_len) if key_len is not None else 0
            return torch.arange(start, start + seq_len, device=device, dtype=torch.long)
        cache_position = cache_position.to(device=device, dtype=torch.long)
        if cache_position.numel() == seq_len:
            return cache_position
        return cache_position[-seq_len:]

    def _apply_rotary(
        self,
        query_states: torch.Tensor,
        key_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return apply_rotary_pos_emb(query_states, key_states, cos, sin)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        attention_mask: torch.Tensor | None = None,
        past_key_values: Any | None = None,
        cache_position: torch.Tensor | None = None,
        output_attentions: bool = False,
        **kwargs: Any,
    ):
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        query_states = self.q_norm(self.q_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        key_states = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

        if position_embeddings is None:
            raise ValueError("sparse rotary attention expects external position_embeddings")
        cos, sin = position_embeddings
        query_states, key_states = self._apply_rotary(query_states, key_states, cos, sin)

        normalized_key_summaries = None
        if past_key_values is not None:
            cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
            key_states, value_states = past_key_values.update(key_states, value_states, self.layer_idx, cache_kwargs)

        # FP32 master weights keep RMSNorm parameters in FP32. PyTorch's
        # elementwise norm scale can therefore promote Q/K after BF16 autocast,
        # while v_proj remains in the autocast dtype. Routing and the CUDA
        # block-sparse kernel must consume one FP16/BF16 compute dtype.
        compute_dtype = value_states.dtype
        if query_states.dtype != compute_dtype:
            query_states = query_states.to(compute_dtype)
        if key_states.dtype != compute_dtype:
            key_states = key_states.to(compute_dtype)

        cached_decode = (
            past_key_values is not None
            and query_states.shape[-2] == 1
            and key_states.shape[-2] > query_states.shape[-2]
        )
        phase = "decode" if cached_decode else "prefill"
        backend_name = self.sparse_config.backend_for_phase(phase)

        if backend_name in DENSE_ATTENTION_BACKENDS:
            interface_name = "eager" if output_attentions else backend_name
            interface = dense_attention_interface(interface_name)
            attn_output, attn_weights = interface(
                self,
                query_states,
                key_states,
                value_states,
                attention_mask,
                dropout=0.0 if not self.training else self.attention_dropout,
                scaling=self.scaling,
                sliding_window=self.sliding_window,
                **kwargs,
            )
            attn_output = attn_output.reshape(*input_shape, -1).contiguous()
            return self.o_proj(attn_output), attn_weights

        if (
            past_key_values is not None
            and self.sparse_config.cache_key_block_summaries
            and (self.sparse_config.mode == "block_topp" or self.sparse_config.topk_global_blocks > 0)
        ):
            routing_cache = get_sparse_dynamic_cache(past_key_values)
            normalized_key_summaries = routing_cache.normalized_key_summaries(
                self.layer_idx,
                key_states,
                self.sparse_config.block_size,
                include_partial=self.sparse_config.mode == "block_topp" or self.sparse_config.local_blocks == 0,
            )

        query_positions = self._positions(
            query_states.shape[-2],
            query_states.device,
            cache_position,
            key_len=key_states.shape[-2],
        )
        key_positions = torch.arange(key_states.shape[-2], device=query_states.device, dtype=torch.long)
        materialize_dense_mask = backend_name not in {"block_sparse", "flex_attention"} or output_attentions
        plan_builder = build_block_routing_plan
        plan_kwargs = {
            "attention_mask": attention_mask,
            "query_positions": query_positions,
            "key_positions": key_positions,
            "materialize_dense_mask": materialize_dense_mask,
        }
        if plan_builder is build_block_routing_plan:
            plan_kwargs["normalized_key_summaries"] = normalized_key_summaries
        plan = plan_builder(
            query_states,
            key_states,
            self.sparse_config,
            **plan_kwargs,
        )

        backend = sparse_attention_backend(backend_name)
        attn_output = backend(
            query_states,
            key_states,
            value_states,
            plan.allowed if materialize_dense_mask else None,
            scale=self.scaling,
            dropout_p=self.attention_dropout,
            training=self.training,
            routing_plan=plan,
        )
        attn_output = attn_output.transpose(1, 2).contiguous().reshape(*input_shape, -1)
        attn_output = self.o_proj(attn_output)
        attn_weights = None
        if output_attentions:
            attn_weights = plan.allowed
        return attn_output, attn_weights
