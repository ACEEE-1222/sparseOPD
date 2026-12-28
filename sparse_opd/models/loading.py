"""Load native checkpoints and replace only their text attention modules."""
from __future__ import annotations

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from .qwen3.sparse_attention.attention import SparseQwen3Attention
from .mistral3.sparse_attention import SparseMinistral3Attention


def text_backbone(model):
    backbone = model.model
    return getattr(backbone, "language_model", backbone)


def load_tokenizer(path, family):
    if family == "mistral3":
        from transformers import MistralCommonBackend
        return MistralCommonBackend.from_pretrained(path)
    return AutoTokenizer.from_pretrained(path)


def encode_prompt(tokenizer, row, *, enable_thinking: bool = True):
    if "prompt_ids" in row:
        return list(row["prompt_ids"])
    if "messages" in row:
        options = {} if type(tokenizer).__name__ == "MistralCommonBackend" else {"enable_thinking": enable_thinking}
        return tokenizer.apply_chat_template(
            row["messages"], tokenize=True, add_generation_prompt=True, return_dict=False,
            **options,
        )
    return tokenizer.encode(row["prompt"], add_special_tokens=True)


def load_model(path, *, attention=None, dtype=torch.bfloat16, device="cpu",
               dense_backend="sdpa"):
    config = AutoConfig.from_pretrained(path)
    if config.model_type == "mistral3":
        import transformers
        if int(transformers.__version__.split(".")[0]) < 5:
            raise RuntimeError("Ministral-3 requires the Transformers 5 environment")
        from transformers import Mistral3ForConditionalGeneration
        cls, attn_cls = Mistral3ForConditionalGeneration, SparseMinistral3Attention
    elif config.model_type == "qwen3":
        cls, attn_cls = AutoModelForCausalLM, SparseQwen3Attention
    else:
        raise ValueError("Supported model types: qwen3, mistral3")
    model = cls.from_pretrained(path, torch_dtype=dtype, attn_implementation=dense_backend)
    if attention is not None:
        text_config = getattr(config, "text_config", config)
        text_config.sparse_attention = dict(attention)
        model.config.sparse_attention = dict(attention)
        for index, layer in enumerate(text_backbone(model).layers):
            original = layer.self_attn
            replacement = attn_cls(text_config, index)
            replacement.load_state_dict(original.state_dict(), strict=True)
            replacement.to(dtype=dtype)
            layer.self_attn = replacement
    return model.to(device)


def save_model(model, path, state_dict=None):
    model.save_pretrained(path, state_dict=state_dict, max_shard_size="4GB")
