"""Cached generation with unwarped sampled-token probabilities."""
from __future__ import annotations

import torch

from sparse_opd.models.loading import text_backbone


def sample_token(logits, generator, *, temperature=0.6, top_p=0.95, top_k=20,
                 do_sample=True):
    original = logits.float().log_softmax(-1)
    if not do_sample:
        token = logits.argmax(-1)
    else:
        warped = logits.float() / temperature
        if top_k:
            threshold = warped.topk(min(top_k, warped.numel())).values[-1]
            warped = warped.masked_fill(warped < threshold, -torch.inf)
        if top_p < 1:
            ordered, indices = warped.sort(descending=True)
            remove = ordered.softmax(-1).cumsum(-1) > top_p
            remove[1:] = remove[:-1].clone()
            remove[0] = False
            warped = torch.empty_like(warped).scatter(0, indices, ordered.masked_fill(remove, -torch.inf))
        token = torch.multinomial(warped.softmax(-1), 1, generator=generator).squeeze(0)
    return int(token), float(original[token])


@torch.inference_mode()
def generate(model, prompt_ids, *, max_new_tokens, seed, eos_token_id=None,
             temperature=0.6, top_p=0.95, top_k=20, do_sample=True):
    model.eval()
    device = next(model.parameters()).device
    generator = torch.Generator(device=device).manual_seed(seed)
    ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    eos = set(eos_token_id if isinstance(eos_token_id, (list, tuple)) else [eos_token_id])
    cache, tokens, logprobs = None, [], []
    for _ in range(max_new_tokens):
        output = text_backbone(model)(input_ids=ids, past_key_values=cache, use_cache=True, return_dict=True)
        logits = model.lm_head(output.last_hidden_state[:, -1, :])[0]
        token, logprob = sample_token(logits, generator, temperature=temperature,
                                      top_p=top_p, top_k=top_k, do_sample=do_sample)
        tokens.append(token)
        logprobs.append(logprob)
        cache = output.past_key_values
        if token in eos:
            break
        ids = torch.tensor([[token]], dtype=torch.long, device=device)
    return {"response_ids": tokens, "old_model_logprobs": logprobs,
            "hit_cap": len(tokens) == max_new_tokens and bool(tokens) and tokens[-1] not in eos}
