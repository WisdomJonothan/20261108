"""Joint candidate-depth x fusion-weight sweep on the frozen RETECO TRAIN banks.

This is the P0 follow-up requested after the corrected report: hold the candidate
set and the score cache fixed, vary K and the global equal-z fusion weight
``lambda``, and map the nDCG@10 surface.  It uses no new model inference.

The sweep is in-sample over lambda (the same 1,211 topics are used to locate the
best lambda at each K); it is a descriptive map, not a cross-fitted estimate.
The cross-fitted values are already in ``candidate_width_p0_full_v2``.
"""

import argparse
import gzip
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_candidate_width_p0 import (  # noqa: E402
    DOMAINS,
    WEIGHTS,
    build,
    load_qrels,
)

GRID = tuple(float(x) for x in np.round(np.arange(0.0, 3.0001, .05), 2))


def load_rows(args):
    gold = {}
    for d in DOMAINS:
        gold[d] = load_qrels(args.data / d / "qrels_train.txt")
    banks = build(args)
    rows = []
    for k in sorted(banks, key=lambda x: (DOMAINS.index(x[0]), x[1])):
        b = banks[k]
        d, q = b["domain"], b["qid"]
        rows.append(dict(b, gold=set(gold[d][q])))
    if len(rows) != 1211:
        raise SystemExit(f"expected 1,211 topics, got {len(rows)}")
    return rows


def sweep(rows, width):
    n = len(rows)
    dense = np.stack([r["dense"][:width] for r in rows])
    tuned = np.stack([r["tuned"][:width] for r in rows])
    zd = (dense - dense.mean(axis=1, keepdims=True)) / dense.std(axis=1, keepdims=True)
    zr = (tuned - tuned.mean(axis=1, keepdims=True)) / tuned.std(axis=1, keepdims=True)

    # (n, width, grid): every candidate under every lambda in one array.
    scores = zd[:, :, None] + np.asarray(GRID)[None, None, :] * zr[:, :, None]
    order = np.argsort(-scores, axis=1, kind="stable")[:, :10, :]

    gold = np.asarray(
        [[d in r["gold"] for d in r["docs"][:width]] for r in rows], dtype=np.float64
    )
    row_idx = np.arange(n)[:, None, None]
    top10 = (gold[row_idx, order] * np.asarray(WEIGHTS)[None, :, None]).sum(axis=1)
    den = np.asarray([sum(WEIGHTS[: min(len(r["gold"]), 10)]) for r in rows])
    vals = top10 / den[:, None]  # (n, grid)

    by_domain = [
        np.asarray([i for i, r in enumerate(rows) if r["domain"] == domain])
        for domain in DOMAINS
    ]
    macro = np.mean([vals[idx].mean(axis=0) for idx in by_domain], axis=0)
    equal = float(macro[20])  # lambda = 1.00
    best_idx = int(np.argmax(macro))
    best_w = float(GRID[best_idx])
    best = float(macro[best_idx])
    curve = {f"{w:.2f}": float(v) for w, v in zip(GRID, macro)}
    return dict(
        width=width,
        equal_weight=equal,
        best_weight=best_w,
        best_ndcg=best,
        oracle_gain=best - equal,
        curve=curve,
        tokens=int(sum(int(r["input_tokens"][:width].sum()) for r in rows)),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, default=Path("results/analysis"))
    p.add_argument("--crossfit", type=Path,
                   default=Path("D:/RETECO/experiments/native-crossfit-20261203"))
    p.add_argument("--data", type=Path, default=Path("D:/RETECO/data/track1_tempo"))
    p.add_argument("--baseline", type=Path,
                   default=Path("results/analysis/deep_cutoff_bge_base_20261213.json.gz"))
    p.add_argument("--widths", default="10,15,20,30,40,50,60,75,90,100")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--strict-artifacts", action="store_true", default=True)
    args = p.parse_args()
    if args.output.exists():
        raise SystemExit(f"Use a fresh output path: {args.output}")
    widths = tuple(int(x) for x in args.widths.split(","))
    print(f"[joint] loading banks for {len(widths)} widths", flush=True)
    rows = load_rows(args)
    print(f"[joint] loaded {len(rows)} topics; sweeping {len(GRID)} weights", flush=True)
    cells = {}
    for width in widths:
        print(f"[joint] width {width}", flush=True)
        cells[str(width)] = sweep(rows, width)
    payload = dict(
        meta=dict(
            questions=len(rows),
            domains=list(DOMAINS),
            widths=list(widths),
            grid=[float(x) for x in GRID],
            note=("In-sample lambda sweep on the same 1,211 TRAIN topics; "
                  "best_weight is an oracle, not a deployable estimate."),
        ),
        cells=cells,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.output, "wt", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, sort_keys=True)
        f.write("\n")
    summary = {k: dict(equal=v["equal_weight"], best=v["best_ndcg"],
                       best_weight=v["best_weight"], gain=v["oracle_gain"])
               for k, v in cells.items()}
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)
    print(f"[joint] wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
