#!/usr/bin/env python3
"""Controlled tail-competition experiment.

The mxbai top-30 head is fixed.  We add ten *non-relevant* documents from the
mxbai 31--100 tail and, in the control arm, ten non-relevant documents from the
BM25 31--100 tail.  The two additions are disjoint and have the same size, so
the only manipulated factor is which retriever supplies the competing tail.
The same reranker (BGE or Qwen) then scores the 40-document pool.

Both arms use full official qrels for evaluation and for excluding relevant
documents from the tail; labels are never used to choose between arms.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from depth_analysis_common import load_json, load_qrels, ndcg10  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def rows_by_qid(path: Path):
    return {str(r["qid"]): r for r in load_json(path)["rows"]}


def score_map(row):
    return {str(d): float(s) for d, s in zip(row["docs"], row["bge"])}


def pick_tail(docs, start, rel, blocked, scores, limit=10, selection="reranker"):
    """Pick non-relevant tail documents.

    ``reranker`` takes the highest-scoring non-relevant documents, i.e. the
    strongest competition the tail can offer.  ``sequential`` takes the first
    eligible documents and is kept as a sensitivity check.
    """
    eligible = []
    for doc in docs[start:100]:
        doc = str(doc)
        if doc in rel or doc in blocked or doc in eligible:
            continue
        eligible.append(doc)
    if selection == "reranker":
        eligible.sort(key=lambda d: (-scores.get(d, -1e30), d))
    return eligible[:limit]


def ndcg_for(head, tail, score_maps, rel):
    docs = head + tail
    scores = []
    for doc in docs:
        for mapping in score_maps:
            if doc in mapping:
                scores.append(mapping[doc])
                break
        else:
            raise KeyError(f"missing reranker score for {doc}")
    order = np.argsort(-np.asarray(scores), kind="stable")[:10]
    return ndcg10([docs[i] for i in order], rel)


def bootstrap(values, draws=10000, seed=20261214):
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(draws, len(values)))
    means = values[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    p = 2.0 * min(float((means <= 0).mean()), float((means >= 0).mean()))
    return {
        "mean": float(values.mean()),
        "ci95": [float(lo), float(hi)],
        "p_bootstrap": float(min(1.0, p)),
        "queries": int(len(values)),
    }


def evaluate(dataset, dense_report, bm25_report, qwen_dense, qwen_bm25, qrels_path,
             require_head_relevant=True, selection="reranker"):
    dense = rows_by_qid(dense_report)
    bm25 = rows_by_qid(bm25_report)
    qd = rows_by_qid(qwen_dense) if qwen_dense else {}
    qb = rows_by_qid(qwen_bm25) if qwen_bm25 else {}
    qrels = load_qrels(dataset, qrels_path)
    per_query = []
    for qid in sorted(set(dense) & set(bm25) & set(qrels)):
        dr, br = dense[qid], bm25[qid]
        rel = {str(d): int(g) for d, g in qrels[qid].items()}
        head = [str(d) for d in dr["docs"][:30]]
        if require_head_relevant and not any(d in rel for d in head):
            continue
        bge_mx = score_map(dr)
        bge_bm = score_map(br)
        mx_tail = pick_tail([str(d) for d in dr["docs"]], 30, rel, set(head), bge_mx, selection=selection)
        bm_tail = pick_tail([str(d) for d in br["docs"]], 30, rel, set(head) | set(mx_tail), bge_bm, selection=selection)
        if len(mx_tail) < 10 or len(bm_tail) < 10:
            continue
        row = {"qid": qid, "n_relevant_full": sum(g > 0 for g in rel.values())}
        row["bge_mx"] = ndcg_for(head, mx_tail, [bge_mx, bge_bm], rel)
        row["bge_bm"] = ndcg_for(head, bm_tail, [bge_mx, bge_bm], rel)
        if qid in qd and qid in qb:
            qm = score_map(qd[qid])
            qbmap = score_map(qb[qid])
            row["qwen_mx"] = ndcg_for(head, mx_tail, [qm, qbmap], rel)
            row["qwen_bm"] = ndcg_for(head, bm_tail, [qm, qbmap], rel)
        per_query.append(row)
    out = {"dataset": dataset, "queries": len(per_query), "per_query": per_query, "summaries": {}}
    for reranker in ("bge", "qwen"):
        key_mx, key_bm = f"{reranker}_mx", f"{reranker}_bm"
        vals = [r[key_mx] - r[key_bm] for r in per_query if key_mx in r and key_bm in r]
        if vals:
            out["summaries"][reranker] = bootstrap(vals)
            out["summaries"][reranker]["mean_mxbai_tail"] = float(
                np.mean([r[key_mx] for r in per_query if key_mx in r])
            )
            out["summaries"][reranker]["mean_bm25_tail"] = float(
                np.mean([r[key_bm] for r in per_query if key_bm in r])
            )
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--dense-report", type=Path, required=True)
    ap.add_argument("--bm25-report", type=Path, required=True)
    ap.add_argument("--qwen-dense-report", type=Path, default=None)
    ap.add_argument("--qwen-bm25-report", type=Path, default=None)
    ap.add_argument("--qrels", default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--selection", choices=("reranker", "sequential"), default="reranker")
    ap.add_argument("--allow-head-without-relevant", action="store_true")
    args = ap.parse_args()
    result = evaluate(
        args.dataset, args.dense_report, args.bm25_report,
        args.qwen_dense_report, args.qwen_bm25_report, args.qrels,
        require_head_relevant=not args.allow_head_without_relevant,
        selection=args.selection,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "per_query"}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
