#!/usr/bin/env python3
"""Candidate-versus-calibration decomposition for global RRF K25.

Define M(C, P) as nDCG@10 after ranking pool C using the mean/sd of dense
and reranker scores estimated on P (plus E5 support).  C0 is sequential mxbai
K25 and C1 is standard three-way RRF K25.  The symmetric two-order decomposition

    candidate = 0.5 * [(M(C1,P0)-M(C0,P0)) + (M(C1,P1)-M(C0,P1))]
    scale     = 0.5 * [(M(C0,P1)-M(C0,P0)) + (M(C1,P1)-M(C1,P0))]
    total     = M(C1,P1) - M(C0,P0)

satisfies candidate + scale == total.  It separates which documents enter the
25-document pool from changing the z-score statistics used to calibrate them.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from selection_calibration import all_primary  # noqa: E402
from selection_common import bootstrap, global_selection, pool_ndcg  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--draws", type=int, default=10000)
    args = ap.parse_args()
    data = all_primary()
    per_query = []
    for key, entry in sorted(data.items()):
        ds, rr = key.split("::")
        for qid, row in sorted(entry["queries"].items()):
            docs = row["docs"]
            dense = np.asarray(row["dense"], float)
            rerank = np.asarray(row["rerank"], float)
            e5, bm = row["e5rank"], row["bmrank"]
            rel = row["rel"]
            c0 = list(range(25))
            c1 = global_selection(docs, e5, bm, 25)
            m00 = pool_ndcg(docs, dense, rerank, c0, rel, e5rank=e5, stats=c0)
            m01 = pool_ndcg(docs, dense, rerank, c0, rel, e5rank=e5, stats=c1)
            m10 = pool_ndcg(docs, dense, rerank, c1, rel, e5rank=e5, stats=c0)
            m11 = pool_ndcg(docs, dense, rerank, c1, rel, e5rank=e5, stats=c1)
            candidate = 0.5 * ((m10 - m00) + (m11 - m01))
            scale = 0.5 * ((m01 - m00) + (m11 - m10))
            total = m11 - m00
            per_query.append({
                "dataset": ds, "reranker": rr, "qid": qid,
                "m00": float(m00), "m01": float(m01),
                "m10": float(m10), "m11": float(m11),
                "total": float(total), "candidate": float(candidate),
                "scale": float(scale),
                "identity_error": float(abs(candidate + scale - total)),
            })
    summaries = {}
    for ds in sorted({r["dataset"] for r in per_query}):
        for rr in ("bge", "qwen"):
            rows = [r for r in per_query if r["dataset"] == ds and r["reranker"] == rr]
            if not rows:
                continue
            s = {"queries": len(rows)}
            for metric in ("m00", "m01", "m10", "m11", "candidate", "scale", "total"):
                s[metric] = float(np.mean([r[metric] for r in rows]))
            s["candidate_ci95"] = bootstrap([r["candidate"] for r in rows], draws=args.draws)
            s["scale_ci95"] = bootstrap([r["scale"] for r in rows], draws=args.draws)
            s["total_ci95"] = bootstrap([r["total"] for r in rows], draws=args.draws)
            s["max_abs_identity_error"] = float(
                max(r["identity_error"] for r in rows)
            )
            summaries[f"{ds}|{rr}"] = s
    out = {
        "protocol": (
            "C0=sequential mxbai top25; C1=standard truncated three-way RRF top25 "
            "from mxbai top100; P0=statistics estimated on C0; P1=on C1; "
            "M(C,P)=equal-z dense+reranker plus E5 support, nDCG@10 full qrels; "
            "symmetric two-order candidate/scale decomposition"
        ),
        "summaries": summaries,
        "per_query": per_query,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summaries, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
