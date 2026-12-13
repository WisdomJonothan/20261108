#!/usr/bin/env python3
"""Re-score cached E5 runs with the corrected prefix-restricted evaluation.

The retrieval and reranker scores in e5_*_20261214.json.gz are immutable; only
the aggregation was wrong.  This script re-computes K30/K100 nDCG, full-qrels
recall, graded oracle, and equal-z fusion without touching a GPU.
"""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from depth_analysis_common import mean_ci, ndcg10, zscore  # noqa: E402


def eval_at(row: dict, key: str, k: int) -> float:
    k = min(int(k), len(row["docs"]))
    scores = np.asarray(row[key][:k], dtype=float)
    order = np.argsort(-scores, kind="mergesort")
    ranking = [row["docs"][i] for i in order[:10]]
    assert len(ranking) == min(10, k), (len(ranking), k)
    return ndcg10(ranking, row["rel"])


def fusion_at(row: dict, k: int) -> float:
    k = min(int(k), len(row["docs"]))
    fused = zscore(row["dense"][:k]) + zscore(row["bge"][:k])
    order = np.argsort(-fused, kind="mergesort")
    ranking = [row["docs"][i] for i in order[:10]]
    assert len(ranking) == min(10, k), (len(ranking), k)
    return ndcg10(ranking, row["rel"])


def recall_at(row: dict, k: int) -> float:
    gold = {d for d, g in row["rel"].items() if g > 0}
    return sum(1 for d in row["docs"][:k] if d in gold) / max(1, len(gold))


def oracle_at(row: dict, k: int) -> float:
    head = list(row["docs"][:k])
    head.sort(key=lambda d: (-row["rel"].get(d, 0), d))
    return ndcg10(head[:10], row["rel"])


def avg(rows, key):
    return float(np.mean([r[key] for r in rows]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["scifact", "nfcorpus", "fiqa", "scidocs"])
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--summary-out", type=Path, required=True)
    args = ap.parse_args()

    with gzip.open(args.input, "rt", encoding="utf-8") as f:
        old = json.load(f)
    rows = old["rows"]
    for r in rows:
        for k in (30, 100):
            r[f"e5_{k}"] = eval_at(r, "dense", k)
            r[f"bge_{k}"] = eval_at(r, "bge", k)
            r[f"fusion_{k}"] = fusion_at(r, k)
            r[f"recall_{k}"] = recall_at(r, k)
            r[f"oracle_{k}"] = oracle_at(r, k)
        # Drop the invalid pre-fix scalar fields from the old summary schema.
        for k in (30, 100):
            r.pop("_invalid", None)

    curves = {
        str(k): {
            "e5": avg(rows, f"e5_{k}"),
            "bge": avg(rows, f"bge_{k}"),
            "fusion": avg(rows, f"fusion_{k}"),
            "recall": avg(rows, f"recall_{k}"),
            "oracle": avg(rows, f"oracle_{k}"),
        }
        for k in (30, 100)
    }
    summary = {
        "dataset": args.dataset,
        "n_queries": len(rows),
        "n_docs": old["summary"].get("n_docs"),
        "metric": "linear-gain nDCG@10 over full qrels; K30 reranks only the first 30 candidates",
        "evaluation": "eval_at takes argsort of scores[:k] and then the first 10",
        "curves": curves,
        "e5_depth_gain": mean_ci([r["e5_100"] - r["e5_30"] for r in rows]),
        "bge_depth_gain": mean_ci([r["bge_100"] - r["bge_30"] for r in rows]),
        "fusion_depth_gain": mean_ci([r["fusion_100"] - r["fusion_30"] for r in rows]),
        "fusion": "equal-z: z(E5) + z(BGE), restricted to the first k candidates",
        "provenance": {
            "note": "see cross_retriever_provenance_multi.py for source tracing",
        },
    }
    # Short-ranking diagnostic: the old path sorted all 100 and then filtered
    # top-10 by initial rank <= 30, so it could return fewer than 10 documents.
    def old_short(r):
        order = np.argsort(-np.asarray(r["bge"], dtype=float), kind="mergesort")
        kept = [i for i in order[:10] if i < 30]
        return len(kept) < 10

    summary["old_bug_short_top10_queries"] = int(sum(old_short(r) for r in rows))

    out = {"summary": summary, "rows": rows}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.out, "wt", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False)
    args.summary_out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.summary_out, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
