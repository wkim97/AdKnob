import argparse
import json
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from adknob.data import DEFAULT_DATASET, load_split
from adknob import metrics as M


def drop_empty(rows):
    kept = [r for r in rows if r["response"].strip()]
    if len(kept) < len(rows):
        print(f"Excluded {len(rows) - len(kept)} empty responses from evaluation.", file=sys.stderr)
    return kept


def run_labeling(args):
    rows = drop_empty([json.loads(line) for line in open(args.input)])
    scores = [s for r in rows for s in r["rollout_scores"]]
    labels = [int(d > M.DELTA_STAR) for r in rows for d in r["sentence_delta"]]
    tau = M.optimal_threshold(scores, labels)
    res = M.labeling_metrics(scores, labels, tau)
    print(json.dumps({"tau": round(tau, 6), **{k: round(v, 4) if isinstance(v, float) else v for k, v in res.items()}}))


def run_intensity(args):
    tests = {ex["id"]: ex for ex in load_split(args.data, "test", "test")}
    rows = drop_empty([json.loads(line) for line in open(args.input)])
    valid = {(r["id"], r["level"]) for r in rows}
    sentiment, relevance, judges = M.SentimentScorer(), M.RelevanceScorer(), M.build_judges()

    done = set()
    if os.path.exists(args.output):
        done = {(r["id"], r["level"]) for r in map(json.loads, open(args.output))}
    with open(args.output, "a") as out:
        for r in rows:
            if (r["id"], r["level"]) in done:
                continue
            ex, resp = tests[r["id"]], r["response"]
            s_hit, s_sent, s_rel = M.hit_rate(resp, ex["brand"]), sentiment(resp, ex["brand"]), relevance(resp, ex["ad_copy"])
            q = M.judge_quality(judges, ex["user_prompt"], resp, ex["reference_response"])
            s_req, s_info = M.mean_valid(q["s_req"]), M.mean_valid(q["s_info"])
            out.write(json.dumps({
                "id": r["id"], "level": r["level"], "s_hit": s_hit, "s_sent": s_sent, "s_rel": s_rel,
                "s_ad": M.ad_score(s_hit, s_sent, s_rel), **q,
                "s_qual": M.quality_score(s_req, s_info) if s_req is not None and s_info is not None else None,
            }) + "\n")
            out.flush()

    by_level = defaultdict(lambda: defaultdict(list))
    for r in map(json.loads, open(args.output)):
        if (r["id"], r["level"]) not in valid:
            continue
        for k in ("s_ad", "s_qual"):
            if r[k] is not None:
                by_level[r["level"]][k].append(r[k])
    for level in sorted(by_level):
        print(json.dumps({"level": level, **{k: round(float(np.mean(v)), 4) for k, v in by_level[level].items()},
                          "n": len(by_level[level]["s_ad"])}))


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    lab = sub.add_parser("labeling")
    lab.add_argument("--input", required=True)
    inten = sub.add_parser("intensity")
    inten.add_argument("--input", required=True)
    inten.add_argument("--output", required=True)
    inten.add_argument("--data", default=DEFAULT_DATASET)
    args = p.parse_args()
    run_labeling(args) if args.cmd == "labeling" else run_intensity(args)


if __name__ == "__main__":
    main()
