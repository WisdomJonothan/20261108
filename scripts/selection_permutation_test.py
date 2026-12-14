#!/usr/bin/env python3
"""Cross-query permutation test for query-specific candidate selection.

For a query q, the selector picks ten tail positions in q's mxbai top-100.
The swapped control evaluates q at all *other* queries' selected positions,
keeping q's own first-stage scores, reranker scores, E5 fusion signal and
qrels.  The mean over the n-1 other queries is the exchangeable control.
A 10,000-draw random permutation gives a one-sided p-value for the true
selection being better than query-mismatched selection.

The script emits both the corrected truncated three-way RRF (primary) and the
historical E5+BM25-fallback RRF (which reproduces the previous review).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from depth_analysis_common import load_qrels  # noqa: E402
from selection_common import (  # noqa: E402
    e5_term,
    rank_map,
    rows_by_qid,
    score_map,
    tail_selection,
)


def ndcg_matrix(S, dense, rerank, e5rank, rel, docs):
    """Return n x n matrix: row=query context, col=source selection."""
    n = len(S)
    head = np.broadcast_to(np.arange(30), (n, 30))
    tails = np.asarray([np.asarray(s, dtype=int) for s in S])
    pool = np.concatenate([head, tails], axis=1)
    sd = dense[pool]
    sr = rerank[pool]
    sd = (sd - sd.mean(axis=1, keepdims=True)) / (sd.std(axis=1, keepdims=True) + 1e-12)
    sr = (sr - sr.mean(axis=1, keepdims=True)) / (sr.std(axis=1, keepdims=True) + 1e-12)
    et = np.asarray(
        [[20.0 / (19.0 + e5rank[docs[i]]) if docs[i] in e5rank else 0.0 for i in row]
         for row in pool],
        dtype=float,
    )
    fused = sd + sr + et
    order = np.argsort(-fused, axis=1, kind="stable")[:, :10]
    gains = np.asarray(
        [[rel.get(docs[pool[r, order[r, k]]], 0) for k in range(10)] for r in range(n)],
        dtype=float,
    )
    disc = 1.0 / np.log2(np.arange(2, 12))
    dc = (gains * disc).sum(axis=1)
    ideal = sum(
        sorted(rel.values(), reverse=True)[j] / np.log2(j + 2)
        for j in range(min(10, len(rel)))
    )
    return dc / ideal if ideal else np.zeros(n)


def permutation_matrix(n, m, rng):
    """Return m independent permutations of 0..n-1, each without replacement."""
    return np.stack([rng.permutation(n) for _ in range(m)])


def permutation_means(matrix, draws, seed):
    n = matrix.shape[0]
    rng = np.random.default_rng(seed)
    out = np.empty(draws)
    rows = np.arange(n)
    chunk = 1000
    for start in range(0, draws, chunk):
        m = min(chunk, draws - start)
        # True permutation without replacement.  The earlier implementation used
        # rng.integers (bootstrap resampling), which is not a query permutation.
        idx = permutation_matrix(n, m, rng)
        out[start:start + m] = matrix[rows[None, :], idx].mean(axis=1)
    return out


def evaluate(dataset, dense_report, e5_report, bm25_report, qwen_report, qrels_path,
             draws=10000, seed=20261214):
    dense_rows = rows_by_qid(dense_report)
    e5_rows = rows_by_qid(e5_report)
    bm_rows = rows_by_qid(bm25_report)
    qwen_rows = rows_by_qid(qwen_report) if qwen_report else {}
    qrels = load_qrels(dataset, qrels_path)
    qids = sorted(set(dense_rows) & set(e5_rows) & set(bm_rows) & set(qrels))
    contexts = []
    for qid in qids:
        dr = dense_rows[qid]
        docs = [str(d) for d in dr["docs"]]
        if len(docs) < 100:
            continue
        dense = np.asarray(dr["dense"], dtype=float)
        bge_map = score_map(dr)
        bge = np.asarray([bge_map[d] for d in docs], dtype=float)
        qwen = None
        if qid in qwen_rows:
            qm = score_map(qwen_rows[qid])
            if all(d in qm for d in docs):
                qwen = np.asarray([qm[d] for d in docs], dtype=float)
        e5rank = rank_map(e5_rows[qid])
        bmrank = rank_map(bm_rows[qid])
        rel = {str(d): int(g) for d, g in qrels[qid].items()}
        contexts.append({
            "qid": qid, "docs": docs, "dense": dense, "bge": bge, "qwen": qwen,
            "e5rank": e5rank, "bmrank": bmrank, "rel": rel,
        })

    per_query = []
    summaries = {}
    for label, legacy in (("standard", False), ("legacy", True)):
        S = [tail_selection(c["docs"], c["e5rank"], c["bmrank"], 10, legacy=legacy)
             for c in contexts]
        # Only one matrix per model is needed; each row uses its own query.
        for model in ("bge", "qwen"):
            rows = [i for i, c in enumerate(contexts) if c[model] is not None]
            if not rows:
                continue
            matrix = np.empty((len(rows), len(rows)), dtype=float)
            for ii, i in enumerate(rows):
                c = contexts[i]
                matrix[ii] = ndcg_matrix(
                    [S[j] for j in rows], c["dense"], c[model], c["e5rank"], c["rel"], c["docs"]
                )
            true = np.diag(matrix).copy()
            swapped = (matrix.sum(axis=1) - true) / (len(rows) - 1)
            perm_means = permutation_means(matrix, draws=draws, seed=seed)
            true_mean = float(true.mean())
            p_one = (1 + int(np.sum(perm_means >= true_mean))) / (draws + 1)
            swapped_mean = float(np.mean(swapped))
            p_two = (1 + int(np.sum(np.abs(perm_means - np.median(perm_means)) >=
                                     abs(true_mean - np.median(perm_means))))) / (draws + 1)
            summaries[f"{model}_{label}"] = {
                "queries": len(rows),
                "true": true_mean,
                "swapped_mean_others": swapped_mean,
                "gain": float(np.mean(true - swapped)),
                "permutation_p_one_sided": float(p_one),
                "permutation_p_two_sided": float(p_two),
                "draws": draws,
            }
            for ii, i in enumerate(rows):
                per_query.append({
                    "qid": contexts[i]["qid"],
                    "model": model,
                    "strategy": label,
                    "true": float(true[ii]),
                    "swapped_mean_others": float(swapped[ii]),
                    "gain": float(true[ii] - swapped[ii]),
                })
            out_key = f"{model}_{label}"
            if "summaries" not in locals():
                pass

    return {
        "dataset": dataset,
        "queries": len(contexts),
        "draws": draws,
        "summaries": summaries,
        "per_query": per_query,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--dense-report", type=Path, required=True)
    ap.add_argument("--e5-report", type=Path, required=True)
    ap.add_argument("--bm25-report", type=Path, required=True)
    ap.add_argument("--qwen-report", type=Path, default=None)
    ap.add_argument("--qrels", default=None)
    ap.add_argument("--draws", type=int, default=10000)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    result = evaluate(
        args.dataset, args.dense_report, args.e5_report, args.bm25_report,
        args.qwen_report, args.qrels, draws=args.draws,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "per_query"}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
