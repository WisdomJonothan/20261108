"""Interaction between candidate source and first-stage score on depth gain.

For each query, with the four depth gains

    G_A (dense candidates, dense score)
    G_B (dense candidates, BM25 score)
    G_C (BM25 candidates, dense score)
    G_D (BM25 candidates, BM25 score)

the interaction is

    I = G_D - G_C - G_B + G_A.

A non-zero I means the effect of changing the fusion score depends on which
candidate source is used.  Intervals are paired query bootstrap; Holm and BH
adjustments are reported when several datasets are supplied.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from depth_analysis_common import bh, bootstrap_p, holm, load_json, mean_ci


def analyze(cross: dict) -> dict:
    rows = cross["per_query"]
    qids = [str(r["qid"]) for r in rows]
    g = {c: np.asarray([r[f"G{c}"] for r in rows], dtype=float) for c in "ABCD"}
    inter = g["D"] - g["C"] - g["B"] + g["A"]
    stats = mean_ci(inter)
    return {
        "dataset": cross.get("dataset"),
        "queries": len(rows),
        "metric": "linear-gain nDCG@10",
        "cell_gain_means": {c: float(g[c].mean()) for c in "ABCD"},
        "interaction": stats["mean"],
        "interaction_ci95": stats["ci95"],
        "p_bootstrap": bootstrap_p(inter),
        "positive_queries": int(np.sum(inter > 0)),
        "negative_queries": int(np.sum(inter < 0)),
        "zero_queries": int(np.sum(inter == 0)),
        "qids": qids,
        "per_query": [{"qid": q, "interaction": float(v)} for q, v in zip(qids, inter)],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cross", type=Path, action="append", required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    result = {"datasets": [analyze(load_json(p)) for p in args.cross]}
    pvals = {str(d["dataset"]): d["p_bootstrap"] for d in result["datasets"]}
    for name, p in holm(pvals).items():
        next(d for d in result["datasets"] if str(d["dataset"]) == name)["p_holm"] = p
    for name, p in bh(pvals).items():
        next(d for d in result["datasets"] if str(d["dataset"]) == name)["p_bh"] = p
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
    for d in result["datasets"]:
        print(json.dumps({k: v for k, v in d.items() if k != "per_query"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
