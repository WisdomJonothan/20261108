#!/usr/bin/env python3
"""Nine-test depth family: three datasets by three reranker/candidate settings.

Each cell is a paired K100-K30 depth gain over the same queries.  We report
per-cell bootstrap p-values and Holm/BH adjustment across the nine tests.
Queries are paired within a dataset; the nine tests are not independent
because the same query sets are reused across settings.  The adjustment is
therefore a sensitivity check, not a claim of nine independent replications.
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from depth_analysis_common import load_qrels, ndcg10

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results/analysis/cross_dataset_multiplicity_20261214.json"

DATASETS = {
    "scifact": {
        "dense": "scifact_official_depth_20261213.json.gz",
        "bm25": "bm25_scifact_v2_20261213.json.gz",
        "qwen_bm25": "qwen_bm25_scifact_20261213.json.gz",
    },
    "nfcorpus": {
        "dense": "nfcorpus_official_depth_20261213.json.gz",
        "bm25": "bm25_nfcorpus_v2_20261213.json.gz",
        "qwen_bm25": "qwen_bm25_nfcorpus_20261213.json.gz",
    },
    "fiqa": {
        "dense": "fiqa_untouched_20261213.json.gz",
        "bm25": "bm25_fiqa_v2_20261213.json.gz",
        "qwen_bm25": "qwen_bm25_fiqa_20261213.json.gz",
    },
}


def load(path):
    with gzip.open(ROOT / "results/analysis" / path, "rt", encoding="utf-8") as f:
        return json.load(f)


def ndcg_at(row, k, rel):
    n = min(k, len(row["docs"]))
    order = np.argsort(-np.asarray(row["bge"][:n], dtype=float), kind="mergesort")
    ranking = [row["docs"][i] for i in order[:10]]
    return ndcg10(ranking, rel)


def bootstrap_gain(g, B=4000, seed=20261214):
    g = np.asarray(g, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(g), size=(B, len(g)))
    means = g[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    p = 2.0 * min(float((means <= 0).mean()), float((means >= 0).mean()))
    return float(g.mean()), [float(lo), float(hi)], float(min(1.0, p))


def holm(pvals):
    order = np.argsort(pvals)
    m = len(pvals)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, pvals[i] * (m - rank)))
        adj[i] = running
    return adj.tolist()


def bh(pvals):
    order = np.argsort(pvals)
    m = len(pvals)
    adj = np.empty(m)
    running = 1.0
    for rank in range(m - 1, -1, -1):
        i = order[rank]
        running = min(running, pvals[i] * m / (rank + 1))
        adj[i] = min(1.0, running)
    return adj.tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--qrels", action="append", default=[], metavar="DATASET=PATH",
                    help="override qrels path; repeat for datasets")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    overrides = {}
    for item in args.qrels:
        if "=" not in item:
            raise SystemExit("--qrels must be DATASET=PATH")
        key, value = item.split("=", 1)
        overrides[key] = value
    qrels = {dataset: load_qrels(dataset, overrides.get(dataset)) for dataset in DATASETS}
    cells = []
    for dataset, specs in DATASETS.items():
        for setting, name in specs.items():
            rows = {str(r["qid"]): r for r in load(name)["rows"]}
            gains = []
            for qid, r in rows.items():
                gains.append(ndcg_at(r, 100, qrels[dataset][qid]) - ndcg_at(r, 30, qrels[dataset][qid]))
            mean, ci, p = bootstrap_gain(gains)
            cells.append({
                "dataset": dataset,
                "setting": setting,
                "n_queries": len(gains),
                "depth_gain": mean,
                "ci95": ci,
                "p_bootstrap": p,
            })
    ps = [c["p_bootstrap"] for c in cells]
    h = holm(ps)
    b = bh(ps)
    for c, ph, pb in zip(cells, h, b):
        c["holm_p"] = ph
        c["bh_p"] = pb
    payload = {
        "protocol": "paired K100-K30 depth gain; official linear-gain nDCG@10; full qrels",
        "family_size": len(cells),
        "note": "Queries are paired within dataset; the nine tests reuse query sets across settings, so Holm/BH is a sensitivity check rather than nine independent replications.",
        "cells": cells,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
