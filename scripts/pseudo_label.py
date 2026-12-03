import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from adknob.data import DEFAULT_DATASET, encode_prompt, load_split, tokens_in_span
from adknob.modeling import load_model


def logit_probs(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    logits = logits.float()
    correct = logits.gather(-1, labels[:, None])[:, 0]
    other = logits.scatter(-1, labels[:, None], float("-inf")).logsumexp(dim=-1)
    return correct - other


@torch.no_grad()
def response_delta(model, tokenizer, ex, level, response):
    prompt_ids, sources = encode_prompt(tokenizer, ex["brand"], ex["ad_copy"], ex["user_prompt"], level)
    resp = tokenizer(response, add_special_tokens=False, return_offsets_mapping=True)
    ids = torch.tensor([prompt_ids + resp["input_ids"]], device=model.device)
    p, n = len(prompt_ids), len(resp["input_ids"])
    labels = ids[0, p:]

    def score(mask):
        logits = model(input_ids=ids, attention_mask=mask, use_cache=False).logits[0, p - 1:p - 1 + n]
        return logit_probs(logits, labels)

    full = torch.ones_like(ids)
    ablated = full.clone()
    ablated[0, sources] = 0
    return (score(full) - score(ablated)).tolist(), resp["offset_mapping"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--generations", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--data", default=DEFAULT_DATASET)
    args = ap.parse_args()

    model, tokenizer = load_model(args.model)
    tests = {ex["id"]: ex for ex in load_split(args.data, "test", "test")}
    with open(args.generations) as f, open(args.output, "w") as out:
        for row in map(json.loads, f):
            if not row["response"].strip():
                continue
            delta, offsets = response_delta(model, tokenizer, tests[row["id"]], row["level"], row["response"])
            sent_delta = []
            for span in row["sentences"]:
                idx = tokens_in_span(offsets, span)
                sent_delta.append(sum(delta[i] for i in idx) / len(idx) if idx else 0.0)
            row["sentence_delta"] = sent_delta
            out.write(json.dumps(row, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
