"""Decompose the BM25-minus-dense depth-gain difference by query type.

For every query we compute

    g_dense = nDCG(A, K100) - nDCG(A, K30)
    g_bm25  = nDCG(D, K100) - nDCG(D, K30)
    diff    = g_bm25 - g_dense

and classify the query by whether the BM25 and/or mxbai top-100 pools contain
a relevant document at ranks 31-100:

    both, bm25_only, dense_only, neither.

The four groups are mutually exclusive.  A group's contribution to the overall
mean difference is ``mean(diff within group) * n_group / N``.  Contributions
need not be positive, so they are *net* contributions and not causal shares.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from depth_analysis_common import (
    bh,
    bootstrap_p,
    holm,
    load_json,
    load_qrels,
    mean_ci,
    ndcg10,
    order,
    zscore,
)

DEFAULTS = {
    "scifact": {
        "dense": "results/analysis/scifact_official_depth_20261213.json.gz",
        "bm25": "results/analysis/bm25_scifact_v2_20261213.json.gz",
        "qwen_dense": "results/analysis/qwen_scifact_20261213.json.gz",
        "qwen_bm25": "results/analysis/qwen_bm25_scifact_20261213.json.gz",
    },
    "nfcorpus": {
        "dense": "results/analysis/nfcorpus_official_depth_20261213.json.gz",
        "bm25": "results/analysis/bm25_nfcorpus_v2_20261213.json.gz",
        "qwen_dense": "results/analysis/qwen_nfcorpus_20261213.json.gz",
        "qwen_bm25": "results/analysis/qwen_bm25_nfcorpus_20261213.json.gz",
    },
    "fiqa": {
        "dense": "results/analysis/fiqa_untouched_20261213.json.gz",
        "bm25": "results/analysis/bm25_fiqa_v2_20261213.json.gz",
        "qwen_dense": "results/analysis/qwen_fiqa_20261213.json.gz",
        "qwen_bm25": "results/analysis/qwen_bm25_fiqa_20261213.json.gz",
    },
}


def rows_by_qid(report: dict) -> dict[str, dict]:
    return {str(r["qid"]): r for r in report["rows"]}


def fused_ndcg(row: dict, k: int, rel: dict[str, int]) -> float:
    scores = zscore(row["dense"][:k]) + zscore(row["bge"][:k])
    ranking = [row["docs"][i] for i in order(scores)]
    return ndcg10(ranking, rel)


def deep_set(row: dict, rel: dict[str, int]) -> set[str]:
    return {str(d) for d in row["docs"][30:100] if rel.get(str(d), 0) > 0}


def analyze(dataset: str, dense_report: dict, bm25_report: dict, qrels: dict, reranker: str) -> dict:
    dense = rows_by_qid(dense_report)
    bm25 = rows_by_qid(bm25_report)
    if set(dense) != set(bm25):
        raise ValueError("query sets differ")
    records = []
    for qid in sorted(dense):
        rel = qrels.get(qid, {})
        d = dense[qid]
        b = bm25[qid]
        gd = fused_ndcg(d, 100, rel) - fused_ndcg(d, 30, rel)
        gb = fused_ndcg(b, 100, rel) - fused_ndcg(b, 30, rel)
        dd = deep_set(d, rel)
        bd = deep_set(b, rel)
        if dd and bd:
            group = "both"
        elif bd:
            group = "bm25_only"
        elif dd:
            group = "dense_only"
        else:
            group = "neither"
        records.append({"qid": qid, "group": group, "g_dense": gd, "g_bm25": gb, "diff": gb - gd, "dense_deep": len(dd), "bm25_deep": len(bd)})

    n = len(records)
    total = float(np.mean([r["diff"] for r in records]))
    groups = {}
    for group in ("both", "bm25_only", "dense_only", "neither"):
        vals = np.asarray([r["diff"] for r in records if r["group"] == group], dtype=float)
        stats = mean_ci(vals)
        contribution = float(vals.sum() / n) if n else 0.0
        contribution_ci = [float(x * len(vals) / n) for x in stats["ci95"]]
        groups[group] = {
            "queries": int(len(vals)),
            "mean_diff": stats["mean"],
            "mean_diff_ci95": stats["ci95"],
            "contribution": contribution,
            "contribution_ci95": contribution_ci,
            "share_of_total": contribution / total if total else None,
            "p_bootstrap": bootstrap_p(vals),
        }
    pvals = {g: v["p_bootstrap"] for g, v in groups.items()}
    for g, p in holm(pvals).items():
        groups[g]["p_holm"] = p
    for g, p in bh(pvals).items():
        groups[g]["p_bh"] = p
    return {
        "dataset": dataset,
        "reranker": reranker,
        "queries": n,
        "metric": "linear-gain nDCG@10; full qrels ideal DCG",
        "total_bm25_minus_dense": total,
        "group_order": ["both", "bm25_only", "dense_only", "neither"],
        "groups": groups,
        "per_query": records,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", choices=sorted(DEFAULTS), required=True)
    ap.add_argument("--dense-report", type=Path)
    ap.add_argument("--bm25-report", type=Path)
    ap.add_argument("--qwen-dense-report", type=Path)
    ap.add_argument("--qwen-bm25-report", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    d = DEFAULTS[args.dataset]
    paths = {
        "dense": args.dense_report or Path(d["dense"]),
        "bm25": args.bm25_report or Path(d["bm25"]),
        "qwen_dense": args.qwen_dense_report or Path(d["qwen_dense"]),
        "qwen_bm25": args.qwen_bm25_report or Path(d["qwen_bm25"]),
    }
    reports = {k: load_json(v) for k, v in paths.items()}
    qrels = load_qrels(args.dataset)
    result = {
        "dataset": args.dataset,
        "reports": {k: str(v) for k, v in paths.items()},
        "BGE": analyze(args.dataset, reports["dense"], reports["bm25"], qrels, "BGE"),
        "Qwen": analyze(args.dataset, reports["qwen_dense"], reports["qwen_bm25"], qrels, "Qwen"),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
    for r in ("BGE", "Qwen"):
        print(r, json.dumps({k: v for k, v in result[r].items() if k != "per_query"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
