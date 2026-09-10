from __future__ import annotations

import torch
from transformers.models.mistral.modeling_mistral import apply_rotary_pos_emb

from sparse_opd.models.llama.sparse_attention import SparseLlamaAttention


class SparseMinistral3Attention(SparseLlamaAttention):
    """Ministral 3 GQA using the shared block-sparse routing backend."""

    def _apply_rotary(
        self,
        query_states: torch.Tensor,
        key_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return apply_rotary_pos_emb(query_states, key_states, cos, sin)
