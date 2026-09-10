from __future__ import annotations

from dataclasses import dataclass, field

import torch

from .core import BlockRoutingPlan, normalized_key_block_summaries


@dataclass
class _LayerKeySummaryState:
    summaries: torch.Tensor
    finalized_blocks: int
    key_length: int


def _summary_capacity(required_blocks: int) -> int:
    if required_blocks <= 1:
        return 1
    return 1 << (required_blocks - 1).bit_length()


@dataclass
class SparseDynamicCache:
    """Routing metadata stored alongside Transformers' token-level KV cache.

    Token-level K/V remain owned by Transformers. This cache only keeps finalized
    normalized K-block summaries and optional routes, so sparse decode does not
    have to pool the complete K history at every generated token.
    """

    routes: dict[tuple[int, int], BlockRoutingPlan] = field(default_factory=dict)
    key_summaries: dict[int, _LayerKeySummaryState] = field(default_factory=dict)

    def normalized_key_summaries(
        self,
        layer_idx: int,
        key_states: torch.Tensor,
        block_size: int,
        *,
        include_partial: bool = True,
    ) -> torch.Tensor:
        """Return cached routing summaries while only processing new blocks."""

        if key_states.ndim != 4:
            raise ValueError("key_states must be [batch, kv_heads, key_len, head_dim]")
        key_length = int(key_states.shape[-2])
        finalized_blocks = key_length // block_size
        required_blocks = (key_length + block_size - 1) // block_size
        state = self.key_summaries.get(layer_idx)
        shape_prefix = key_states.shape[:2]
        head_dim = key_states.shape[-1]
        rebuild = (
            state is None
            or state.key_length > key_length
            or state.summaries.shape[:2] != shape_prefix
            or state.summaries.shape[-1] != head_dim
            or state.summaries.device != key_states.device
            or state.summaries.dtype != key_states.dtype
            or state.finalized_blocks > finalized_blocks
        )

        with torch.no_grad():
            if rebuild:
                capacity = _summary_capacity(required_blocks)
                summaries = key_states.new_zeros((*shape_prefix, capacity, head_dim))
                finalized_end = finalized_blocks * block_size
                if finalized_end:
                    summaries[..., :finalized_blocks, :].copy_(
                        normalized_key_block_summaries(key_states[..., :finalized_end, :], block_size)
                    )
            else:
                summaries = state.summaries
                if summaries.shape[-2] < required_blocks:
                    capacity = _summary_capacity(required_blocks)
                    grown = key_states.new_zeros((*shape_prefix, capacity, head_dim))
                    grown[..., : state.finalized_blocks, :].copy_(
                        summaries[..., : state.finalized_blocks, :]
                    )
                    summaries = grown
                if finalized_blocks > state.finalized_blocks:
                    new_start = state.finalized_blocks * block_size
                    new_end = finalized_blocks * block_size
                    appended = normalized_key_block_summaries(key_states[..., new_start:new_end, :], block_size)
                    summaries[..., state.finalized_blocks : finalized_blocks, :].copy_(appended)

            partial_start = finalized_blocks * block_size
            if include_partial and partial_start < key_length:
                partial = normalized_key_block_summaries(key_states[..., partial_start:, :], block_size)
                summaries[..., finalized_blocks : finalized_blocks + 1, :].copy_(partial)

        self.key_summaries[layer_idx] = _LayerKeySummaryState(
            summaries=summaries,
            finalized_blocks=finalized_blocks,
            key_length=key_length,
        )
        return summaries[..., :required_blocks, :]

    def get_route(self, layer_idx: int, query_block: int) -> BlockRoutingPlan | None:
        return self.routes.get((layer_idx, query_block))

    def set_route(self, layer_idx: int, query_block: int, plan: BlockRoutingPlan) -> None:
        self.routes[(layer_idx, query_block)] = plan

    def clear(self) -> None:
        self.routes.clear()
        self.key_summaries.clear()


_SPARSE_CACHE_ATTRIBUTE = "_sparse_opd_dynamic_cache"


def get_sparse_dynamic_cache(transformers_cache: object) -> SparseDynamicCache:
    cache = getattr(transformers_cache, _SPARSE_CACHE_ATTRIBUTE, None)
    if cache is None:
        cache = SparseDynamicCache()
        setattr(transformers_cache, _SPARSE_CACHE_ATTRIBUTE, cache)
    if not isinstance(cache, SparseDynamicCache):
        raise TypeError(f"{_SPARSE_CACHE_ATTRIBUTE} must contain SparseDynamicCache")
    return cache
