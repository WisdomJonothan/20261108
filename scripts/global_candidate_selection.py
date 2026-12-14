#!/usr/bin/env python3
"""Fixed-budget global candidate selection from the mxbai top-100.

The selector uses standard truncated three-way RRF over mxbai, E5 and BM25:

    U(d) = 1/(60+r_m(d)) + 1/(60+r_e(d)) + 1/(60+r_b(d))

where a missing rank contributes zero.  It chooses K documents without
forcing the mxbai top-30 head.  The chosen K documents are reranked by BGE or
Qwen and fused with the existing mxbai/reranker/E5 score.  Evaluation uses
full official qrels.  This is an offline replay: reranker scores were already
computed for the mxbai top-100.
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
    bootstrap,
    global_selection,
    pool_ndcg,
    rank_map,
    rows_by_qid,
    score_map,
    triple_rrf_scores,
)

BUDGETS = (10, 15, 20, 25, 30, 40, 50, 100)


def evaluate(dataset, dense_report, e5_report, bm25_report, qwen_report, qrels_path,
             budgets=BUDGETS):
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
        rrf = triple_rrf_scores(docs, e5rank, bmrank)
        row = {
            "qid": qid,
            "n_relevant_full": sum(g > 0 for g in rel.values()),
            "rrf_top25_tail_count": int(
                sum(i >= 30 for i in global_selection(docs, e5rank, bmrank, 25))
            ),
            "rrf_top25_head_count": int(
                sum(i < 30 for i in global_selection(docs, e5rank, bmrank, 25))
            ),
        }
        for name, rerank in (("bge", bge), ("qwen", qwen)):
            if rerank is None:
                continue
            values = {}
            for k in budgets:
                if k <= 100:
                    idx = global_selection(docs, e5rank, bmrank, k)
                    values[f"rrf_k{k}"] = pool_ndcg(
                        docs, dense, rerank, idx, rel, e5rank=e5rank
                    )
                    seq = list(range(min(k, 100)))
                    values[f"sequential_k{k}"] = pool_ndcg(
                        docs, dense, rerank, seq, rel, e5rank=e5rank
                    )
            # Explicit reference points used in the review table.
            values["rrf_k40"] = values.get("rrf_k40", pool_ndcg(
                docs, dense, rerank,
                global_selection(docs, e5rank, bmrank, 40), rel, e5rank=e5rank
            ))
            values["k100"] = pool_ndcg(docs, dense, rerank, list(range(100)), rel)
            values["k100_e5"] = pool_ndcg(
                docs, dense, rerank, list(range(100)), rel, e5rank=e5rank
            )
            values["rrf_k25"] = values.get("rrf_k25")
            values["sequential_k25"] = values.get("sequential_k25")
            row[name] = values
        per_query.append(row)

    summaries = {}
    for name in ("bge", "qwen"):
        rows = [r for r in per_query if name in r]
        if not rows:
            continue
        s = {"queries": len(rows)}
        for metric in ("rrf_k25", "sequential_k25", "rrf_k40", "k100", "k100_e5"):
            s[metric] = float(np.mean([r[name][metric] for r in rows]))
        for k in budgets:
            s[f"rrf_k{k}"] = float(np.mean([r[name][f"rrf_k{k}"] for r in rows]))
            s[f"sequential_k{k}"] = float(
                np.mean([r[name][f"sequential_k{k}"] for r in rows])
            )
        s["k25_vs_sequential_k25"] = bootstrap(
            [r[name]["rrf_k25"] - r[name]["sequential_k25"] for r in rows]
        )
        s["k25_vs_rrf_k40"] = bootstrap(
            [r[name]["rrf_k25"] - r[name]["rrf_k40"] for r in rows]
        )
        s["k25_vs_k100_e5"] = bootstrap(
            [r[name]["rrf_k25"] - r[name]["k100_e5"] for r in rows]
        )
        s["k25_vs_open_sequential_k25"] = bootstrap(
            [r[name]["rrf_k25"] - r[name]["sequential_k25"] for r in rows]
        )
        summaries[name] = s
    summaries["selection"] = {
        "rrf_top25_mean_tail": float(
            np.mean([r["rrf_top25_tail_count"] for r in per_query])
        ),
        "rrf_top25_mean_head": float(
            np.mean([r["rrf_top25_head_count"] for r in per_query])
        ),
        "queries": len(per_query),
    }
    return {
        "dataset": dataset,
        "method": "standard truncated three-way RRF (mxbai, E5, BM25), missing rank contributes zero",
        "budgets": list(budgets),
        "queries": len(per_query),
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
    ap.add_argument("--budgets", default=",".join(map(str, BUDGETS)))
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    budgets = tuple(int(x) for x in args.budgets.split(",") if x.strip())
    result = evaluate(
        args.dataset, args.dense_report, args.e5_report, args.bm25_report,
        args.qwen_report, args.qrels, budgets=budgets,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "per_query"}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
