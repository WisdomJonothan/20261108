#!/usr/bin/env python3
"""Six-direction provenance across BM25, mxbai, and E5 candidate pools.

For every ordered pair of first-stage retrievers, take documents that are
relevant and rank 31-100 in the source, then locate the same documents in the
target (1-30, 31-100, outside top-100) and record whether they enter the
source+reranker equal-z fused top-10.  BGE is available for all three pools;
Qwen only for the BM25 and mxbai pools (it was not run on E5 candidates).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cross_retriever_provenance import DEFAULTS, trace  # noqa: E402
from depth_analysis_common import load_json, load_qrels  # noqa: E402

E5 = {
    "scifact": "results/analysis/e5_scifact_fixed_20261214.json.gz",
    "nfcorpus": "results/analysis/e5_nfcorpus_fixed_20261214.json.gz",
    "fiqa": "results/analysis/e5_fiqa_fixed_20261214.json.gz",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=sorted(E5), required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    ds = args.dataset
    paths = {
        "bm25": Path(DEFAULTS[ds]["bm25"]),
        "mxbai": Path(DEFAULTS[ds]["dense"]),
        "e5": Path(E5[ds]),
        "qwen_bm25": Path(DEFAULTS[ds]["qwen_bm25"]),
        "qwen_mxbai": Path(DEFAULTS[ds]["qwen_dense"]),
    }
    reports = {k: load_json(v) for k, v in paths.items()}
    qrels = load_qrels(ds)

    pairs = [
        ("bm25", "mxbai", "bm25_to_mxbai", "BGE"),
        ("bm25", "e5", "bm25_to_e5", "BGE"),
        ("mxbai", "bm25", "mxbai_to_bm25", "BGE"),
        ("mxbai", "e5", "mxbai_to_e5", "BGE"),
        ("e5", "bm25", "e5_to_bm25", "BGE"),
        ("e5", "mxbai", "e5_to_mxbai", "BGE"),
        ("bm25", "mxbai", "bm25_to_mxbai", "Qwen"),
        ("mxbai", "bm25", "mxbai_to_bm25", "Qwen"),
    ]

    summaries = []
    all_docs = []
    for source, target, direction, reranker in pairs:
        if reranker == "Qwen":
            cand = reports[f"qwen_{source}"]
            other = reports[f"qwen_{target}"]
        else:
            cand = reports[source]
            other = reports[target]
        if set(r["qid"] for r in cand["rows"]) != set(r["qid"] for r in other["rows"]):
            raise SystemExit(f"{direction}/{reranker}: qid mismatch")
        docs, summary = trace(cand, other, qrels, direction, reranker)
        summary["source"] = source
        summary["target"] = target
        summary["reranker"] = reranker
        summary["coverage"] = (
            "BGE for all six directions; Qwen only BM25<->mxbai (not run on E5)"
        )
        summaries.append(summary)
        all_docs.extend(docs)

    out = {
        "dataset": ds,
        "qrels": "full test qrels; deep = relevant at source rank 31-100",
        "metric": "linear-gain nDCG@10",
        "reports": {k: str(v) for k, v in paths.items()},
        "summary": summaries,
        "documents": all_docs,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    for s in summaries:
        print(json.dumps(s, ensure_ascii=False))


if __name__ == "__main__":
    main()
