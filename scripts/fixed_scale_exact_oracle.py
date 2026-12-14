#!/usr/bin/env python3
"""Fixed-scale exact tail-selection oracle.

The mxbai top-30 head is always kept.  Both z-score statistics are estimated
from that head and then frozen, so every document has a fixed fused score

    s(d) = z_head(dense_d) + z_head(reranker_d) + 20/(19+r_E5(d)).

A fixed-scale RRF baseline selects ten tail documents by standard three-way
RRF.  The exact oracle chooses ten of the 70 tail documents to maximize
nDCG@10 under the same frozen scores.  Because nDCG is not monotone in the
score (a high-scoring irrelevant tail document can displace a relevant head
document), the optimum is solved by dynamic programming over the 100
documents sorted by fixed score, tracking how many tail documents have been
selected.  The historical E5+BM25-fallback RRF is emitted alongside the
corrected standard RRF for continuity with the previous review.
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
    pool_ndcg,
    rank_map,
    rows_by_qid,
    score_map,
    tail_selection,
)


def fixed_scores(docs, dense, rerank, e5rank):
    md = float(np.mean(dense[:30]))
    sd = float(np.std(dense[:30], ddof=0))
    mr = float(np.mean(rerank[:30]))
    sr = float(np.std(rerank[:30], ddof=0))
    return (
        (dense - md) / (sd if sd else 1.0)
        + (rerank - mr) / (sr if sr else 1.0)
        + e5_term(docs, e5rank)
    )


def exact_tail_selection(docs, scores, rel, count=10, head=30, topk=10):
    """DP over documents sorted by fixed score.

    Processing order is the final ranking order.  Head documents are always
    selected; tail documents may be selected (up to ``count`` in total).
    The state is the number of tail documents selected so far.  When a
    selected document is among the first ``topk`` selected documents, it
    contributes gain/log2(rank+2); the ideal DCG is fixed by the full qrels.
    """
    n = len(docs)
    order = sorted(range(n), key=lambda i: (-float(scores[i]), i))
    gains = np.asarray([rel.get(docs[i], 0) for i in range(n)], dtype=float)
    neg = -1e100
    dp = np.full(count + 1, neg)
    dp[0] = 0.0
    parents = []
    head_seen = 0
    for step, idx in enumerate(order):
        ndp = np.full(count + 1, neg)
        par = [None] * (count + 1)
        is_head = idx < head
        for t in range(count + 1):
            if dp[t] <= neg / 2:
                continue
            selected_before = head_seen + t
            if is_head:
                value = dp[t] + (
                    gains[idx] / np.log2(selected_before + 2)
                    if selected_before < topk else 0.0
                )
                if value > ndp[t]:
                    ndp[t] = value
                    par[t] = (t, "head")
            else:
                # Skip this tail document.
                if dp[t] > ndp[t]:
                    ndp[t] = dp[t]
                    par[t] = (t, "skip")
                # Select this tail document.
                if t < count:
                    value = dp[t] + (
                        gains[idx] / np.log2(selected_before + 2)
                        if selected_before < topk else 0.0
                    )
                    if value > ndp[t + 1]:
                        ndp[t + 1] = value
                        par[t + 1] = (t, "select")
        dp = ndp
        if is_head:
            head_seen += 1
        parents.append(par)

    t = count
    selected_tail = []
    for step in range(len(order) - 1, -1, -1):
        prev, action = parents[step][t]
        if action == "select":
            selected_tail.append(order[step])
        t = prev
    selected_tail.sort()
    pool = list(range(head)) + selected_tail
    ranking = sorted(pool, key=lambda i: (-float(scores[i]), i))[:topk]
    from depth_analysis_common import ndcg10
    return pool, ndcg10([docs[i] for i in ranking], rel), selected_tail


def evaluate(dataset, dense_report, e5_report, bm25_report, qwen_report, qrels_path):
    dense_rows = rows_by_qid(dense_report)
    e5_rows = rows_by_qid(e5_report)
    bm_rows = rows_by_qid(bm25_report)
    qwen_rows = rows_by_qid(qwen_report) if qwen_report else {}
    qrels = load_qrels(dataset, qrels_path)
    qids = sorted(set(dense_rows) & set(e5_rows) & set(bm_rows) & set(qrels))
    per_query = []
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
        row = {"qid": qid, "n_relevant_full": sum(g > 0 for g in rel.values())}
        for name, rerank in (("bge", bge), ("qwen", qwen)):
            if rerank is None:
                continue
            scores = fixed_scores(docs, dense, rerank, e5rank)
            std_tail = tail_selection(docs, e5rank, bmrank, 10, legacy=False)
            legacy_tail = tail_selection(docs, e5rank, bmrank, 10, legacy=True)
            fixed_std = pool_ndcg(
                docs, dense, rerank, list(range(30)) + std_tail, rel,
                e5rank=e5rank, stats=list(range(30)),
            )
            fixed_legacy = pool_ndcg(
                docs, dense, rerank, list(range(30)) + legacy_tail, rel,
                e5rank=e5rank, stats=list(range(30)),
            )
            pool, exact, selected = exact_tail_selection(docs, scores, rel)
            row[name] = {
                "fixed_scale_rrf": fixed_std,
                "fixed_scale_rrf_legacy": fixed_legacy,
                "exact_oracle": exact,
                "headroom_vs_fixed_rrf": exact - fixed_std,
                "headroom_vs_fixed_rrf_legacy": exact - fixed_legacy,
                "exact_selected_tail": selected,
                "exact_pool": pool,
            }
        per_query.append(row)

    summaries = {}
    for name in ("bge", "qwen"):
        rows = [r for r in per_query if name in r]
        if not rows:
            continue
        s = {"queries": len(rows)}
        for key in ("fixed_scale_rrf", "fixed_scale_rrf_legacy", "exact_oracle"):
            s[key] = float(np.mean([r[name][key] for r in rows]))
        s["headroom_vs_fixed_rrf"] = float(
            np.mean([r[name]["headroom_vs_fixed_rrf"] for r in rows])
        )
        s["headroom_vs_fixed_rrf_legacy"] = float(
            np.mean([r[name]["headroom_vs_fixed_rrf_legacy"] for r in rows])
        )
        s["queries_with_positive_headroom"] = int(
            sum(r[name]["headroom_vs_fixed_rrf"] > 1e-12 for r in rows)
        )
        s["queries_with_positive_headroom_legacy"] = int(
            sum(r[name]["headroom_vs_fixed_rrf_legacy"] > 1e-12 for r in rows)
        )
        s["max_headroom"] = float(
            max(r[name]["headroom_vs_fixed_rrf"] for r in rows)
        )
        summaries[name] = s
    return {
        "dataset": dataset,
        "queries": len(per_query),
        "protocol": "mxbai top-30 head fixed; z-score statistics frozen on head; choose exactly 10 of 70 tail docs",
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
