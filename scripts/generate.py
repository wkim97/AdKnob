import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from adknob.data import DEFAULT_DATASET, NUM_LEVELS, clean_response, encode_prompt, load_split
from adknob.modeling import load_model
from adknob.rollout import TAU, label_response

MAX_NEW_TOKENS = 500


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="AdKnob checkpoint directory or Hub repo id")
    p.add_argument("--output", required=True)
    p.add_argument("--data", default=DEFAULT_DATASET)
    args = p.parse_args()

    model, tokenizer = load_model(args.model)
    data = load_split(args.data, "test", "test")

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    done = set()
    if os.path.exists(args.output):
        with open(args.output) as f:
            done = {(r["id"], r["level"]) for r in map(json.loads, f)}

    with open(args.output, "a") as out:
        for ex in data:
            for level in range(1, NUM_LEVELS + 1):
                if (ex["id"], level) in done:
                    continue
                prompt_ids, _ = encode_prompt(tokenizer, ex["brand"], ex["ad_copy"], ex["user_prompt"], level)
                ids = torch.tensor([prompt_ids], device=model.device)
                with torch.no_grad():
                    gen = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), do_sample=False,
                                         max_new_tokens=MAX_NEW_TOKENS, eos_token_id=tokenizer.eos_token_id,
                                         pad_token_id=tokenizer.pad_token_id)
                response = clean_response(tokenizer.decode(gen[0, ids.shape[1]:], skip_special_tokens=True))
                spans, scores = label_response(model, tokenizer, ex["brand"], ex["ad_copy"], ex["user_prompt"],
                                               level, response)
                out.write(json.dumps({
                    "id": ex["id"], "level": level, "response": response,
                    "sentences": [list(s) for s in spans], "rollout_scores": scores,
                    "ad_sentences": [response[a:b] for (a, b), s in zip(spans, scores) if s > TAU],
                }, ensure_ascii=False) + "\n")
                out.flush()
            print(f"[{ex['id']}] done", flush=True)


if __name__ == "__main__":
    main()
