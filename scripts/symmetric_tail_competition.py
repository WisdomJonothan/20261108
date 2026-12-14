#!/usr/bin/env python3
"""Symmetric controls for the controlled tail-competition experiment.

The original protocol fixed the mxbai top-30 head, let BGE choose the ten
mxbai-tail competitors, then let BGE choose ten BM25-tail competitors while
excluding the first set; Qwen reused BGE's chosen tails.  That makes the two
sides asymmetric.  This script adds three controls:

* ``independent``: each reranker chooses ten competitors from each source
  pool using its own scores, without cross-arm exclusion;
* ``symmetric_intersection``: start from the independent picks, remove the
  intersection from both arms and refill symmetrically, repeating until the
  two arms are disjoint;
* ``swapped_order``: choose the BM25-tail arm first, then exclude it from the
  mxbai-tail arm.

The original protocol is retained as ``original`` for comparison.  Both arms
use the same head, size, and reranker, and qrels are used only to exclude
relevant documents from the competing tail.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from depth_analysis_common import load_qrels, ndcg10  # noqa: E402
from selection_common import bootstrap, rows_by_qid, score_map  # noqa: E402


def pick(pool, scores, blocked, limit=10):
    eligible = [d for d in pool if d not in blocked and d not in set()]
    eligible.sort(key=lambda d: (-float(scores.get(d, -1e30)), d))
    return eligible[:limit]


def ranking_ndcg(head, tail, scores, rel, topk=10):
    docs = head + tail
    values = []
    for d in docs:
        if d not in scores:
            raise KeyError(f"missing reranker score for {d}")
        values.append(scores[d])
    order = np.argsort(-np.asarray(values, dtype=float), kind="stable")[:topk]
    return ndcg10([docs[i] for i in order], rel)


def independent_pair(mx_pool, bm_pool, scores, limit=10):
    return pick(mx_pool, scores, set(), limit), pick(bm_pool, scores, set(), limit)


def symmetric_pair(mx_pool, bm_pool, scores, limit=10, max_rounds=30):
    blocked = set()
    mx, bm = [], []
    for _ in range(max_rounds):
        need_mx = limit - len(mx)
        need_bm = limit - len(bm)
        # Both arms refill simultaneously, excluding the other arm's current
        # picks and every document in the symmetric blocked set.
        new_mx = pick([d for d in mx_pool if d not in blocked],
                      scores, set(mx) | set(bm), need_mx) if need_mx > 0 else []
        new_bm = pick([d for d in bm_pool if d not in blocked],
                      scores, set(mx) | set(bm), need_bm) if need_bm > 0 else []
        # ``pick`` receives the other arm as blocked; own picks are already
        # present and are excluded by the explicit set union below.
        new_mx = [d for d in new_mx if d not in mx and d not in bm][:need_mx]
        new_bm = [d for d in new_bm if d not in mx and d not in bm and d not in new_mx][:need_bm]
        mx.extend(new_mx)
        bm.extend(new_bm)
        overlap = set(mx) & set(bm)
        if not overlap:
            if len(mx) == limit and len(bm) == limit:
                return mx, bm
            if not new_mx and not new_bm:
                return None
            continue
        # Symmetric exclusion: remove overlap from both arms and never use it
        # again in either arm.
        blocked |= overlap
        mx = [d for d in mx if d not in overlap]
        bm = [d for d in bm if d not in overlap]
    return None


def evaluate(dataset, dense_report, bm25_report, qwen_dense, qwen_bm25, qrels_path,
             require_head_relevant=True):
    dense = rows_by_qid(dense_report)
    bm25 = rows_by_qid(bm25_report)
    qd = rows_by_qid(qwen_dense) if qwen_dense else {}
    qb = rows_by_qid(qwen_bm25) if qwen_bm25 else {}
    qrels = load_qrels(dataset, qrels_path)
    all_rows = {}
    for qid in sorted(set(dense) & set(bm25) & set(qrels)):
        dr, br = dense[qid], bm25[qid]
        rel = {str(d): int(g) for d, g in qrels[qid].items()}
        head = [str(d) for d in dr["docs"][:30]]
        if require_head_relevant and not any(d in rel for d in head):
            continue
        mx_docs = [str(d) for d in dr["docs"]]
        bm_docs = [str(d) for d in br["docs"]]
        mx_pool = [d for d in mx_docs[30:100] if d not in rel and d not in head]
        bm_pool = [d for d in bm_docs[30:100] if d not in rel and d not in head]
        # Deduplicate while preserving retriever order.
        mx_pool = list(dict.fromkeys(mx_pool))
        bm_pool = list(dict.fromkeys(bm_pool))
        bge_mx = score_map(dr)
        bge_bm = score_map(br)
        bge_scores = dict(bge_bm)
        bge_scores.update(bge_mx)
        models = {"bge": bge_scores}
        qwen_mx = qwen_bm = None
        if qid in qd and qid in qb:
            qwen_mx = score_map(qd[qid])
            qwen_bm = score_map(qb[qid])
            qs = dict(qwen_bm)
            qs.update(qwen_mx)
            models["qwen"] = qs
        row = {"qid": qid, "n_relevant_full": sum(g > 0 for g in rel.values()),
               "pool_sizes": {"mx": len(mx_pool), "bm": len(bm_pool)}}
        row["tails"] = {}
        for mode in ("original", "independent", "symmetric_intersection", "swapped_order"):
            row["tails"][mode] = {}
        # Original: BGE chooses mx first, then BM excluding mx; Qwen reuses it.
        orig_mx = pick(mx_pool, bge_mx, set(), 10)
        orig_bm = pick(bm_pool, bge_bm, set(orig_mx), 10)
        row["tails"]["original"] = {"bge": (orig_mx, orig_bm),
                                     "qwen": (orig_mx, orig_bm)}
        for model in ("bge", "qwen"):
            if model not in models:
                row["tails"]["original"].pop(model, None)
                continue
            scores = models[model]
            # Independent uses each reranker's own scores on each pool.
            if model == "bge":
                mx_scores, bm_scores = bge_mx, bge_bm
            else:
                mx_scores, bm_scores = qwen_mx, qwen_bm
            ind_mx = pick(mx_pool, mx_scores, set(), 10)
            ind_bm = pick(bm_pool, bm_scores, set(), 10)
            row["tails"]["independent"][model] = (ind_mx, ind_bm)
            sym = symmetric_pair(mx_pool, bm_pool, scores, 10)
            if sym is not None:
                row["tails"]["symmetric_intersection"][model] = sym
            swap_bm = pick(bm_pool, bm_scores, set(), 10)
            swap_mx = pick(mx_pool, mx_scores, set(swap_bm), 10)
            row["tails"]["swapped_order"][model] = (swap_mx, swap_bm)
            row[f"{model}_scores"] = (mx_scores, bm_scores)
        row["rel"] = rel
        row["head"] = head
        all_rows[qid] = row

    # Evaluate each mode/model on the common query set where both arms exist.
    modes = ("original", "independent", "symmetric_intersection", "swapped_order")
    per_query = []
    for qid, row in all_rows.items():
        rec = {"qid": qid, "n_relevant_full": row["n_relevant_full"]}
        for mode in modes:
            for model in ("bge", "qwen"):
                pair = row["tails"][mode].get(model)
                if not pair:
                    continue
                mx_tail, bm_tail = pair
                if len(mx_tail) != 10 or len(bm_tail) != 10:
                    continue
                # Find combined score map (stored separately from the tail).
                if model == "bge":
                    scores = dict(score_map_from_row(dense[qid]))
                    scores.update(score_map_from_row(bm25[qid]))
                else:
                    scores = dict(score_map_from_row(qd[qid]))
                    scores.update(score_map_from_row(qb[qid]))
                rec.setdefault(mode, {})[model] = {
                    "mx": ranking_ndcg(row["head"], mx_tail, scores, row["rel"]),
                    "bm": ranking_ndcg(row["head"], bm_tail, scores, row["rel"]),
                    "mx_tail": mx_tail, "bm_tail": bm_tail,
                }
        if all(mode in rec and "bge" in rec[mode] and "qwen" in rec[mode] for mode in modes):
            per_query.append(rec)

    summaries = {}
    for mode in modes:
        summaries[mode] = {}
        for model in ("bge", "qwen"):
            vals = [r[mode][model]["mx"] - r[mode][model]["bm"] for r in per_query]
            if not vals:
                continue
            summaries[mode][model] = bootstrap(vals)
            summaries[mode][model]["mean_mxbai_tail"] = float(
                np.mean([r[mode][model]["mx"] for r in per_query])
            )
            summaries[mode][model]["mean_bm25_tail"] = float(
                np.mean([r[mode][model]["bm"] for r in per_query])
            )
    return {
        "dataset": dataset,
        "queries": len(per_query),
        "protocol": "mxbai top-30 head fixed; each arm adds 10 non-relevant tail documents",
        "summaries": summaries,
        "per_query": per_query,
    }


def score_map_from_row(row):
    return {str(d): float(s) for d, s in zip(row["docs"], row["bge"])}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--dense-report", type=Path, required=True)
    ap.add_argument("--bm25-report", type=Path, required=True)
    ap.add_argument("--qwen-dense-report", type=Path, default=None)
    ap.add_argument("--qwen-bm25-report", type=Path, default=None)
    ap.add_argument("--qrels", default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--allow-head-without-relevant", action="store_true")
    args = ap.parse_args()
    result = evaluate(
        args.dataset, args.dense_report, args.bm25_report,
        args.qwen_dense_report, args.qwen_bm25_report, args.qrels,
        require_head_relevant=not args.allow_head_without_relevant,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "per_query"}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
