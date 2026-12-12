#!/usr/bin/env python3
"""Replace a fixed share of each query group's negatives with deep candidates.

The query set, positives, group size and random seed are inherited from an
existing `ce_train_groups_<domain>.jsonl` file. Only negatives change: a
fraction `--deep-frac` is sampled from dense ranks 101-300, and the remainder
is filled from the original negative list. This keeps training cost and the
number of labelled positives fixed while moving negative depth.
"""
import argparse
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib_reteco import load_qrels, read_trec_run  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold-root", required=True)
    ap.add_argument("--domains", nargs="+", required=True)
    ap.add_argument("--run-tag", default="mxbai")
    ap.add_argument("--deep-frac", type=float, default=0.5)
    ap.add_argument("--deep-min-rank", type=int, default=101)
    ap.add_argument("--deep-max-rank", type=int, default=300)
    ap.add_argument("--out-prefix", default="results/ce_train_groups_deep")
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()

    root = os.path.abspath(args.fold_root)
    rng = random.Random(args.seed)
    stats = []
    for domain in args.domains:
        src = os.path.join(root, "results", f"ce_train_groups_{domain}.jsonl")
        groups = [json.loads(line) for line in open(src, encoding="utf8")]
        data_dir = os.path.join(root, "data", "track1_tempo", domain)
        run_path = os.path.join(root, "runs", f"dense_{args.run_tag}_{domain}_train.trec")
        qrels = load_qrels(data_dir, "train")
        run = read_trec_run(run_path)
        gold_any = {d for rel in qrels.values() for d, r in rel.items() if r > 0}
        out, deep_added, shallow_kept, no_deep = [], 0, 0, 0
        for group in groups:
            qid = group["qid"]
            ranked = [doc for _, _, doc in run.get(qid, [])]
            deep = [d for d in ranked[args.deep_min_rank - 1:args.deep_max_rank]
                    if qrels.get(qid, {}).get(d, 0) <= 0 and d not in gold_any]
            shallow = [d["id"] for d in group["docs"] if d["label"] == 0]
            positives = [{"id": d["id"], "label": 1} for d in group["docs"] if d["label"] == 1]
            n_neg = len(shallow)
            n_deep = min(len(deep), int(round(n_neg * args.deep_frac)))
            if n_deep == 0:
                no_deep += 1
            chosen_deep = rng.sample(deep, n_deep) if n_deep else []
            chosen_shallow = rng.sample(shallow, n_neg - n_deep)
            docs = positives + [{"id": d, "label": 0} for d in chosen_shallow + chosen_deep]
            rng.shuffle(docs)
            out.append(group | {"docs": docs, "negatives": {
                "shallow": len(chosen_shallow), "deep": len(chosen_deep)}})
            deep_added += len(chosen_deep)
            shallow_kept += len(chosen_shallow)
        dest = os.path.join(root, "results", f"{os.path.basename(args.out_prefix)}_{domain}.jsonl")
        with open(dest, "w", encoding="utf8") as f:
            for row in out:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        stats.append(dict(domain=domain, groups=len(out), deep=deep_added,
                          shallow=shallow_kept, no_deep=no_deep))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
