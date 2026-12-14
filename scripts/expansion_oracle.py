#!/usr/bin/env python3
"""Candidate-selection strategies and a greedy K40 oracle.

The head is always the mxbai top-30.  A strategy selects ten additional
documents from the mxbai 31--100 tail; the final ranking uses the selective
fusion score from ``selective_expansion.py``.  ``greedy_oracle`` adds one tail
document at a time by evaluated nDCG@10 gain.  It is a greedy label-assisted
heuristic, not an upper bound: pool re-standardization means an unlabeled
strategy can exceed it.  Use ``fixed_scale_exact_oracle.py`` for the exact
fixed-scale bound.
"""
from __future__ import annotations

import argparse
import json
import sys
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from depth_analysis_common import load_json, load_qrels, ndcg10, zscore  # noqa: E402
from selection_common import triple_rrf_scores  # noqa: E402


def rows_by_qid(path):
    return {str(r["qid"]): r for r in load_json(path)["rows"]}


def score_map(row):
    return {str(d): float(s) for d, s in zip(row["docs"], row["bge"])}


def final_ndcg(docs, dense, rerank, e5rank, rel):
    fused = zscore(dense) + zscore(rerank)
    fused = fused + np.asarray(
        [20.0 / (19.0 + e5rank.get(d, 10**9)) if d in e5rank else 0.0 for d in docs],
        dtype=float,
    )
    order = np.argsort(-fused, kind="stable")[:10]
    return ndcg10([docs[i] for i in order], rel)


def choose(strategy, docs, tail, dense, rerank, e5rank, bmrank, rel, rng):
    if strategy == "sequential":
        return tail[:10]
    if strategy == "random":
        return list(rng.choice(tail, size=min(10, len(tail)), replace=False))
    if strategy == "e5":
        return sorted(tail, key=lambda i: (e5rank.get(docs[i], 10**9), i))[:10]
    if strategy == "bm25":
        return sorted(tail, key=lambda i: (bmrank.get(docs[i], 10**9), i))[:10]
    if strategy == "rrf":
        # Corrected standard truncated RRF: mxbai, E5 and BM25; a missing
        # rank contributes zero rather than a 1000-rank fallback.
        scores = triple_rrf_scores(docs, e5rank, bmrank)
        return sorted(tail, key=lambda i: (-float(scores[i]), i))[:10]
    if strategy == "consensus":
        def consensus_key(i):
            d = docs[i]
            ranks = (i + 1, e5rank.get(d, 1000), bmrank.get(d, 1000))
            support = sum(1 for r in ranks if r <= 50)
            mean_rank = sum(min(r, 1000) for r in ranks) / 3.0
            return (-support, mean_rank, i)
        return sorted(tail, key=consensus_key)[:10]
    if strategy == "disagreement":
        return sorted(
            tail,
            key=lambda i: (-abs(e5rank.get(docs[i], 101) - (i + 1)), i),
        )[:10]
    if strategy == "greedy_oracle":
        chosen = []
        remaining = list(tail)
        for _ in range(min(10, len(remaining))):
            best, best_ndcg = None, -1.0
            for i in remaining:
                trial = chosen + [i]
                sel = list(range(30)) + trial
                nd = final_ndcg([docs[j] for j in sel], dense[sel], rerank[sel], e5rank, rel)
                if nd > best_ndcg:
                    best, best_ndcg = i, nd
            chosen.append(best)
            remaining.remove(best)
        return chosen
    raise ValueError(strategy)


def evaluate(dataset, dense_report, e5_report, bm25_report, qwen_report, qrels_path):
    dense_rows = rows_by_qid(dense_report)
    e5_rows = rows_by_qid(e5_report)
    bm_rows = rows_by_qid(bm25_report)
    qwen_rows = rows_by_qid(qwen_report) if qwen_report else {}
    qrels = load_qrels(dataset, qrels_path)
    strategies = ("sequential", "random", "e5", "bm25", "rrf", "consensus", "disagreement", "greedy_oracle")
    per_query = []
    for qid in sorted(set(dense_rows) & set(e5_rows) & set(bm_rows) & set(qrels)):
        dr, er, br = dense_rows[qid], e5_rows[qid], bm_rows[qid]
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
        rel = {str(d): int(g) for d, g in qrels[qid].items()}
        e5rank = {str(d): i + 1 for i, d in enumerate(er["docs"])}
        bmrank = {str(d): i + 1 for i, d in enumerate(br["docs"])}
        tail = list(range(30, 100))
        row = {"qid": qid, "n_relevant_full": sum(g > 0 for g in rel.values())}
        for name, rerank in (("bge", bge), ("qwen", qwen)):
            if rerank is None:
                continue
            row[name] = {}
            for strategy in strategies:
                rng = np.random.default_rng(20261214 + zlib.crc32(qid.encode("utf-8")) % 10000)
                sel_tail = choose(strategy, docs, tail, dense, rerank, e5rank, bmrank, rel, rng)
                sel = list(range(30)) + list(sel_tail)
                row[name][strategy] = final_ndcg(
                    [docs[i] for i in sel], dense[sel], rerank[sel], e5rank, rel
                )
            row[name]["k100"] = final_ndcg(docs[:100], dense[:100], rerank[:100], e5rank, rel)
            row[name]["k100_no_e5"] = float(
                ndcg10([docs[i] for i in np.argsort(-(zscore(dense[:100]) + zscore(rerank[:100])), kind="stable")[:10]], rel)
            )
        per_query.append(row)
    summaries = {}
    for name in ("bge", "qwen"):
        rows = [r for r in per_query if name in r]
        if not rows:
            continue
        summaries[name] = {}
        for strategy in strategies:
            vals = [r[name][strategy] for r in rows]
            summaries[name][strategy] = float(np.mean(vals))
        summaries[name]["k100"] = float(np.mean([r[name]["k100"] for r in rows]))
        summaries[name]["k100_no_e5"] = float(np.mean([r[name]["k100_no_e5"] for r in rows]))
        for strategy in ("e5", "bm25", "rrf", "consensus", "greedy_oracle"):
            diffs = [r[name][strategy] - r[name]["sequential"] for r in rows]
            rng = np.random.default_rng(20261214)
            idx = rng.integers(0, len(diffs), size=(10000, len(diffs)))
            means = np.asarray(diffs)[idx].mean(axis=1)
            summaries[name][f"{strategy}_vs_sequential"] = {
                "mean": float(np.mean(diffs)),
                "ci95": [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))],
            }
    return {"dataset": dataset, "queries": len(per_query), "summaries": summaries, "per_query": per_query}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--dense-report", type=Path, required=True)
    ap.add_argument("--e5-report", type=Path, required=True)
    ap.add_argument("--bm25-report", type=Path, required=True)
    ap.add_argument("--qwen-report", type=Path, default=None)
    ap.add_argument("--qrels", default=None)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    result = evaluate(
        args.dataset, args.dense_report, args.e5_report, args.bm25_report,
        args.qwen_report, args.qrels,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "per_query"}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
