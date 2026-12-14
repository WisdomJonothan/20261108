#!/usr/bin/env python3
"""Offline replay of selective tail expansion with a second retriever.

The first-stage mxbai ranking supplies the top-30 head.  Ten additional
documents are selected from its 31--100 tail by E5 rank, rather than by taking
the next ten mxbai documents.  The 40-document pool is reranked by BGE or Qwen,
then fused with the first-stage and E5 signals using

    S(d) = z(s_mxbai) + z(s_reranker) + 20 / (19 + r_E5(d))

where each z-score is computed inside the evaluated pool and the E5 term is
zero when the document is outside the E5 top-100.  All evaluation uses full
official qrels; labels are never used to select candidates.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from depth_analysis_common import load_json, load_qrels, ndcg10, zscore  # noqa: E402


def rows_by_qid(path: Path):
    return {str(r["qid"]): r for r in load_json(path)["rows"]}


def score_map(row):
    return {str(d): float(s) for d, s in zip(row["docs"], row["bge"])}


def scores_for(docs, mapping):
    missing = [d for d in docs if d not in mapping]
    if missing:
        raise KeyError(f"missing reranker scores for {len(missing)} docs, e.g. {missing[0]}")
    return np.asarray([mapping[d] for d in docs], dtype=float)


def rank_with(docs, dense, rerank, rel, e5_rank=None, topk=10):
    dense = np.asarray(dense, dtype=float)
    fused = zscore(dense) + zscore(rerank)
    if e5_rank is not None:
        fused = fused + np.asarray(
            [20.0 / (19.0 + e5_rank.get(d, 10**9)) if d in e5_rank else 0.0 for d in docs],
            dtype=float,
        )
    order = np.argsort(-fused, kind="stable")[:topk]
    return ndcg10([docs[i] for i in order], rel)


def pool(docs, dense, rerank, indices, rel, e5_rank=None):
    sel = [docs[i] for i in indices]
    return rank_with(sel, dense[indices], rerank[indices], rel, e5_rank)


def select_indices(docs, e5_rank, count=10):
    tail = list(range(30, min(100, len(docs))))
    tail.sort(key=lambda i: (e5_rank.get(docs[i], 10**9), i))
    chosen = tail[:count]
    if len(chosen) < count:
        used = set(chosen)
        for i in range(30, min(100, len(docs))):
            if i not in used:
                chosen.append(i)
                if len(chosen) == count:
                    break
    return list(range(30)) + sorted(chosen)


def bootstrap(values, draws=10000, seed=20261214):
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(draws, len(values)))
    means = values[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    p = 2.0 * min(float((means <= 0).mean()), float((means >= 0).mean()))
    return {"mean": float(values.mean()), "ci95": [float(lo), float(hi)],
            "p_bootstrap": float(min(1.0, p)), "queries": int(len(values))}


def evaluate(dataset, dense_report, e5_report, qwen_report, qrels_path):
    dense_rows = rows_by_qid(dense_report)
    e5_rows = rows_by_qid(e5_report)
    qwen_rows = rows_by_qid(qwen_report) if qwen_report else {}
    qrels = load_qrels(dataset, qrels_path)
    per_query = []
    for qid in sorted(set(dense_rows) & set(e5_rows) & set(qrels)):
        dr = dense_rows[qid]
        docs = [str(d) for d in dr["docs"]]
        if len(docs) < 100:
            continue
        dense = np.asarray(dr["dense"], dtype=float)
        rel = {str(d): int(g) for d, g in qrels[qid].items()}
        e5rank = {str(d): i + 1 for i, d in enumerate(e5_rows[qid]["docs"])}
        bge_map = {str(d): float(s) for d, s in zip(dr["docs"], dr["bge"])}
        bge = scores_for(docs, bge_map)
        qwen = None
        if qid in qwen_rows:
            qmap = score_map(qwen_rows[qid])
            if all(d in qmap for d in docs):
                qwen = scores_for(docs, qmap)
        row = {"qid": qid, "n_relevant_full": sum(g > 0 for g in rel.values())}
        for name, rerank in (("bge", bge), ("qwen", qwen)):
            if rerank is None:
                continue
            idx40 = select_indices(docs, e5rank)
            idx30 = list(range(30))
            idx100 = list(range(100))
            idx40seq = list(range(40))
            row[name] = {
                "k30": pool(docs, dense, rerank, idx30, rel),
                "k100": pool(docs, dense, rerank, idx100, rel),
                "k40_select": pool(docs, dense, rerank, idx40, rel),
                "k40_seq": pool(docs, dense, rerank, idx40seq, rel),
                "k30_e5": pool(docs, dense, rerank, idx30, rel, e5rank),
                "k40_e5": pool(docs, dense, rerank, idx40, rel, e5rank),
                "k40_seq_e5": pool(docs, dense, rerank, idx40seq, rel, e5rank),
                "k100_e5": pool(docs, dense, rerank, idx100, rel, e5rank),
            }
        per_query.append(row)
    summaries = {}
    for name in ("bge", "qwen"):
        rows = [r for r in per_query if name in r]
        if not rows:
            continue
        summaries[name] = {}
        for metric in ("k30", "k100", "k40_select", "k40_seq", "k30_e5", "k40_e5", "k40_seq_e5", "k100_e5"):
            summaries[name][metric] = float(np.mean([r[name][metric] for r in rows]))
        summaries[name]["k40_vs_k100"] = bootstrap([r[name]["k40_e5"] - r[name]["k100"] for r in rows])
        summaries[name]["k40_vs_k30"] = bootstrap([r[name]["k40_e5"] - r[name]["k30"] for r in rows])
        summaries[name]["selection_vs_seq"] = bootstrap([r[name]["k40_e5"] - r[name]["k40_seq_e5"] for r in rows])
    return {"dataset": dataset, "queries": len(per_query), "summaries": summaries, "per_query": per_query}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--dense-report", type=Path, required=True)
    ap.add_argument("--e5-report", type=Path, required=True)
    ap.add_argument("--qwen-report", type=Path, default=None)
    ap.add_argument("--qrels", default=None)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    result = evaluate(args.dataset, args.dense_report, args.e5_report, args.qwen_report, args.qrels)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "per_query"}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
