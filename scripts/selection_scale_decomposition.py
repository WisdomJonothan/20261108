#!/usr/bin/env python3
"""Separate candidate-set changes from pool-standardization changes.

For a head-fixed K40 protocol, the sequential arm uses mxbai ranks 31--40
as the ten tail documents; the RRF arm uses ten documents selected from ranks
31--100 by RRF.  Define M(C, P) as nDCG@10 when pool C is ranked with the
z-score statistics estimated on document set P.  The two-order average
decomposition is

    candidate = 0.5[(M(C1,P0)-M(C0,P0)) + (M(C1,P1)-M(C0,P1))]
    scale     = 0.5[(M(C0,P1)-M(C0,P0)) + (M(C1,P1)-M(C1,P0))]
    total     = M(C1,P1) - M(C0,P0)

and candidate + scale == total exactly.  Both the corrected truncated
three-way RRF and the historical E5+BM25-fallback RRF are emitted; the
historical one reproduces the earlier review table and is not a new method.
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
    pool_ndcg,
    rank_map,
    rows_by_qid,
    score_map,
    tail_selection,
)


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
            row[name] = {}
            for label, legacy in (("standard", False), ("legacy", True)):
                tail = tail_selection(docs, e5rank, bmrank, 10, legacy=legacy)
                c0 = list(range(30)) + list(range(30, 40))
                c1 = list(range(30)) + list(tail)
                p0, p1 = c0, c1
                m00 = pool_ndcg(docs, dense, rerank, c0, rel, e5rank, stats=p0)
                m01 = pool_ndcg(docs, dense, rerank, c0, rel, e5rank, stats=p1)
                m10 = pool_ndcg(docs, dense, rerank, c1, rel, e5rank, stats=p0)
                m11 = pool_ndcg(docs, dense, rerank, c1, rel, e5rank, stats=p1)
                candidate = 0.5 * ((m10 - m00) + (m11 - m01))
                scale = 0.5 * ((m01 - m00) + (m11 - m10))
                total = m11 - m00
                row[name][label] = {
                    "m00": m00, "m01": m01, "m10": m10, "m11": m11,
                    "total": total, "candidate": candidate, "scale": scale,
                    "identity_error": abs((candidate + scale) - total),
                }
            row[name]["sequential_k40"] = row[name]["standard"]["m00"]
            row[name]["rrf_k40_standard"] = row[name]["standard"]["m11"]
            row[name]["rrf_k40_legacy"] = row[name]["legacy"]["m11"]
        per_query.append(row)

    summaries = {}
    for name in ("bge", "qwen"):
        rows = [r for r in per_query if name in r]
        if not rows:
            continue
        s = {"queries": len(rows)}
        for label in ("standard", "legacy"):
            s[label] = {}
            for metric in ("m00", "m01", "m10", "m11", "total", "candidate", "scale"):
                vals = [r[name][label][metric] for r in rows]
                s[label][metric] = float(np.mean(vals))
            s[label]["candidate_ci95"] = bootstrap(
                [r[name][label]["candidate"] for r in rows]
            )
            s[label]["scale_ci95"] = bootstrap(
                [r[name][label]["scale"] for r in rows]
            )
            s[label]["max_abs_identity_error"] = max(
                r[name][label]["identity_error"] for r in rows
            )
        summaries[name] = s
    return {
        "dataset": dataset,
        "queries": len(per_query),
        "protocol": "mxbai top-30 head fixed; tail 10 from sequential or RRF; two-order average decomposition",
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
