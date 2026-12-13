#!/usr/bin/env python3
"""Fixed-relevant-set competition experiment.

Select queries where two (or three) first-stage rankings have exactly the same
set of judged-relevant documents in their top-30.  On that fixed relevant set,
compare the reranker's nDCG@10 when the candidate ordering comes from each
retriever.  This separates "which relevant documents are present" from
"how the first stage orders them" without changing the labelled target set.
"""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from depth_analysis_common import load_qrels, mean_ci, ndcg10

ROOT = Path(__file__).resolve().parents[1]

DEFAULT_REPORTS = {
    "scifact": {
        "bm25": "results/analysis/bm25_scifact_v2_20261213.json.gz",
        "mxbai": "results/analysis/scifact_official_depth_20261213.json.gz",
        "e5": "results/analysis/e5_scifact_fixed_20261214.json.gz",
        "qwen_bm25": "results/analysis/qwen_bm25_scifact_20261213.json.gz",
        "qwen_mxbai": "results/analysis/qwen_scifact_20261213.json.gz",
    },
    "nfcorpus": {
        "bm25": "results/analysis/bm25_nfcorpus_v2_20261213.json.gz",
        "mxbai": "results/analysis/nfcorpus_official_depth_20261213.json.gz",
        "e5": "results/analysis/e5_nfcorpus_fixed_20261214.json.gz",
        "qwen_bm25": "results/analysis/qwen_bm25_nfcorpus_20261213.json.gz",
        "qwen_mxbai": "results/analysis/qwen_nfcorpus_20261213.json.gz",
    },
    "fiqa": {
        "bm25": "results/analysis/bm25_fiqa_v2_20261213.json.gz",
        "mxbai": "results/analysis/fiqa_untouched_20261213.json.gz",
        "e5": "results/analysis/e5_fiqa_fixed_20261214.json.gz",
        "qwen_bm25": "results/analysis/qwen_bm25_fiqa_20261213.json.gz",
        "qwen_mxbai": "results/analysis/qwen_fiqa_20261213.json.gz",
    },
}


def load_rows(path: Path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        d = json.load(f)
    return {str(r["qid"]): r for r in d["rows"]}


def relevant_set(row, rel, k=30):
    return {str(d) for d in row["docs"][:k] if rel.get(str(d), 0) > 0}


def rerank_at(row, rel, score_key, k=30):
    scores = np.asarray(row[score_key][:k], dtype=float)
    order = np.argsort(-scores, kind="mergesort")
    return ndcg10([row["docs"][i] for i in order[:10]], rel)


def compare(rows, qrels, a_key, b_key, score_a, score_b, qids):
    diffs = []
    per_query = []
    for q in qids:
        a, b = rows[a_key][q], rows[b_key][q]
        rel = qrels[q]
        av = rerank_at(a, rel, score_a)
        bv = rerank_at(b, rel, score_b)
        diffs.append(bv - av)
        per_query.append({"qid": q, "a": a_key, "b": b_key,
                          "a_ndcg10": av, "b_ndcg10": bv, "diff_b_minus_a": bv - av,
                          "n_relevant": len(relevant_set(a, rel))})
    return {"n_queries": len(qids), "a": a_key, "b": b_key,
            "reranker_a": score_a, "reranker_b": score_b,
            "a_mean": float(np.mean([r["a_ndcg10"] for r in per_query])),
            "b_mean": float(np.mean([r["b_ndcg10"] for r in per_query])),
            "mean_diff_b_minus_a": mean_ci(diffs),
            "per_query": per_query}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=sorted(DEFAULT_REPORTS), required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    paths = {k: ROOT / v for k, v in DEFAULT_REPORTS[args.dataset].items()}
    reports = {k: load_rows(v) for k, v in paths.items()}
    qrels = load_qrels(args.dataset)
    qids = sorted(set.intersection(*(set(r) for r in reports.values())) & set(qrels))
    if not qids:
        raise SystemExit("no common qids")

    pairs = []
    # Two-retriever equal-relevant-set comparisons, BGE and (where available) Qwen.
    for a, b, qa, qb in (
        ("bm25", "mxbai", "bge", "bge"),
        ("bm25", "e5", "bge", "bge"),
        ("mxbai", "e5", "bge", "bge"),
    ):
        if a == b:
            continue
        selected = [q for q in qids
                    if relevant_set(reports[a][q], qrels[q]) == relevant_set(reports[b][q], qrels[q])
                    and relevant_set(reports[a][q], qrels[q])]
        pairs.append(compare(reports, qrels, a, b, qa, qb, selected))

    # Qwen equal-relevant-set comparisons on BM25 and mxbai.
    selected = [q for q in qids
                if relevant_set(reports["bm25"][q], qrels[q]) == relevant_set(reports["mxbai"][q], qrels[q])
                and relevant_set(reports["bm25"][q], qrels[q])]
    qrows = {"bm25": reports["qwen_bm25"], "mxbai": reports["qwen_mxbai"]}
    qpair = compare(qrows, qrels, "bm25", "mxbai", "bge", "bge", selected)
    qpair["reranker_a"] = "Qwen"
    qpair["reranker_b"] = "Qwen"
    pairs.append(qpair)

    # Three-retriever common relevant set.
    three = [q for q in qids
             if relevant_set(reports["bm25"][q], qrels[q])
             == relevant_set(reports["mxbai"][q], qrels[q])
             == relevant_set(reports["e5"][q], qrels[q])
             and relevant_set(reports["bm25"][q], qrels[q])]
    triple = []
    for a, b in (("bm25", "mxbai"), ("bm25", "e5"), ("mxbai", "e5")):
        triple.append(compare(reports, qrels, a, b, "bge", "bge", three))

    out = {
        "dataset": args.dataset,
        "metric": "linear-gain nDCG@10 over full qrels",
        "selection": "exact equality of non-empty judged-relevant document set in top-30",
        "two_retriever": pairs,
        "three_retriever": {"n_common": len(three), "comparisons": triple},
        "reports": {k: str(v) for k, v in paths.items()},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(json.dumps({k: out[k] for k in ("dataset",)}, ensure_ascii=False))
    for p in pairs:
        print(json.dumps({"a": p["a"], "b": p["b"], "reranker": p["reranker_a"],
                          "n": p["n_queries"], "diff": p["mean_diff_b_minus_a"]}, ensure_ascii=False))
    print(json.dumps({"three_n": len(three), "diffs": [
        {"a": t["a"], "b": t["b"], "diff": t["mean_diff_b_minus_a"]} for t in triple
    ]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
