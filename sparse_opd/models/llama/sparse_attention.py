from __future__ import annotations

import torch
from torch import nn
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb

from sparse_opd.models.qwen3.sparse_attention import SparseAttentionConfig
from sparse_opd.models.qwen3.sparse_attention.attention import SparseQwen3Attention


class SparseLlamaAttention(SparseQwen3Attention):
    """Llama self-attention using the shared sparse routing backends."""

    def __init__(self, config, layer_idx: int):
        nn.Module.__init__(self)
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = getattr(
            config,
            "head_dim",
            config.hidden_size // config.num_attention_heads,
        )
        self.num_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        self.scaling = self.head_dim**-0.5
        self.attention_dropout = getattr(config, "attention_dropout", 0.0)
        self.sliding_window = None
        self.is_causal = True

        bias = getattr(config, "attention_bias", False)
        self.q_proj = nn.Linear(
            config.hidden_size,
            self.num_heads * self.head_dim,
            bias=bias,
        )
        self.k_proj = nn.Linear(
            config.hidden_size,
            self.num_key_value_heads * self.head_dim,
            bias=bias,
        )
        self.v_proj = nn.Linear(
            config.hidden_size,
            self.num_key_value_heads * self.head_dim,
            bias=bias,
        )
        self.o_proj = nn.Linear(
            self.num_heads * self.head_dim,
            config.hidden_size,
            bias=bias,
        )
        self.q_norm = nn.Identity()
        self.k_norm = nn.Identity()
        self.sparse_config = SparseAttentionConfig.from_dict(
            getattr(config, "sparse_attention", None)
        )

    def _apply_rotary(
        self,
        query_states: torch.Tensor,
        key_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return apply_rotary_pos_emb(query_states, key_states, cos, sin)
