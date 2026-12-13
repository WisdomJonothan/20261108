#!/usr/bin/env python3
"""Aggregate controlled-order rows over all qrels queries, including zero rows."""
from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from depth_analysis_common import load_qrels, ndcg10, paired_ci, zscore  # noqa: E402


def rerank(cand, scores):
    return sorted(cand, key=lambda d: (-scores[d], d))[:10]


def eval_at(order_docs, rel, scores, k):
    return ndcg10(rerank(order_docs[:k], scores), rel)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--rows", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    with gzip.open(args.rows, "rt", encoding="utf-8") as f:
        rows = {str(r["qid"]): r for r in json.load(f)}
    qrels = load_qrels(args.dataset)
    qids = sorted(qrels)
    weights = (1.0, 0.75, 0.5, 0.25, 0.0)
    out = {"dataset": args.dataset, "n_queries": len(qids), "weights": {}}

    for w in weights:
        b30, b100, q30, q100 = [], [], [], []
        for q in qids:
            rel = qrels[q]
            r = rows.get(q)
            if r is None:
                b30.append(0.0); b100.append(0.0); q30.append(0.0); q100.append(0.0)
                continue
            docs = r["docs"]
            score = w * zscore(r["bm25"]) + (1 - w) * zscore(r["dense"])
            ordered = [docs[i] for i in np.argsort(-score, kind="stable")]
            bge = dict(zip(docs, r["bge"]))
            qwen = dict(zip(docs, r["qwen"]))
            b30.append(eval_at(ordered, rel, bge, 30))
            b100.append(eval_at(ordered, rel, bge, 100))
            q30.append(eval_at(ordered, rel, qwen, 30))
            q100.append(eval_at(ordered, rel, qwen, 100))
        out["weights"][f"bm25_{w:.2f}"] = {
            "bge_k30_mean": float(np.mean(b30)),
            "bge_k100_mean": float(np.mean(b100)),
            "qwen_k30_mean": float(np.mean(q30)),
            "qwen_k100_mean": float(np.mean(q100)),
            "bge_depth_gain": paired_ci(np.asarray(b100) - np.asarray(b30)),
            "qwen_depth_gain": paired_ci(np.asarray(q100) - np.asarray(q30)),
        }

    # Random control: only queries with rows; zero rows have zero gain.
    rg, rq = [], []
    for q in qids:
        r = rows.get(q)
        if r is None:
            rg.append(0.0); rq.append(0.0); continue
        rel = qrels[q]
        docs = r["random_docs"]
        bge = dict(zip(r["docs"], r["bge"]))
        qwen = dict(zip(r["docs"], r["qwen"]))
        rg.append(eval_at(docs, rel, bge, 100) - eval_at(docs, rel, bge, 30))
        rq.append(eval_at(docs, rel, qwen, 100) - eval_at(docs, rel, qwen, 30))
    out["random"] = {"bge_depth_gain": paired_ci(rg), "qwen_depth_gain": paired_ci(rq)}
    with gzip.open(args.out, "wt", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False)
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
