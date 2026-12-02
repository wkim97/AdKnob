from typing import Sequence

import torch

from .data import split_sentences, tokens_in_span, encode_prompt

RESIDUAL = 0.9
TAU = 0.005


def attention_rollout(attentions: Sequence[torch.Tensor], length: int, dtype=None) -> torch.Tensor:
    first = attentions[0]
    dtype = dtype or first.dtype
    eye = torch.eye(length, device=first.device, dtype=dtype)
    rollout = eye
    for layer in attentions:
        a = layer[:, :length, :length].mean(dim=0).to(dtype)
        rollout = ((1 - RESIDUAL) * a + RESIDUAL * eye) @ rollout
    return rollout


@torch.no_grad()
def label_response(model, tokenizer, brand: str, ad_copy: str, user_prompt: str, level, response: str):
    prompt_ids, sources = encode_prompt(tokenizer, brand, ad_copy, user_prompt, level)
    resp = tokenizer(response, add_special_tokens=False, return_offsets_mapping=True)
    ids = torch.tensor([prompt_ids + resp["input_ids"]], device=model.device)
    out = model(input_ids=ids, output_attentions=True, use_cache=False)
    attn = [a[0] for a in out.attentions]
    rollout = attention_rollout(attn, ids.shape[1], dtype=torch.float32)
    token_scores = rollout[len(prompt_ids):, sources].sum(dim=-1).tolist()
    spans = split_sentences(response)
    scores = []
    for span in spans:
        idx = tokens_in_span(resp["offset_mapping"], span)
        scores.append(sum(token_scores[i] for i in idx) / len(idx) if idx else 0.0)
    return spans, scores
