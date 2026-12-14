#!/usr/bin/env python3
"""Protected-head fixed-budget selection (2026-12-15 review).

For budget K and protected head H, the candidate set is the mxbai top-H
documents plus the top K-H documents by a rank-support score over ranks
H+1..100.  The head is only protected into the reranking pool; final ordering
still comes from equal-z dense+reranker fusion with E5 support.  This is the
unified K/H framework suggested by the review; H=0 is global selection and
H=K is the ordinary sequential baseline.  Selection never uses reranker scores.

The script reproduces the H=10,K=25 table on the six primary cells and runs
the full requested grid on primary cells plus SciDocs and the self-excluded
ArguAna rerun.  All statistics are paired bootstrap over queries.
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from depth_analysis_common import load_json, load_qrels  # noqa: E402
from selection_calibration import all_primary  # noqa: E402
from selection_common import (  # noqa: E402
    bootstrap,
    e5_term,
    protected_selection,
    pool_ndcg,
    rank_map,
)

KS = (15, 20, 25, 30, 40)
HS = (0, 5, 10, 15, 20, 25)
METHODS = ("sequential", "two_way_rrf", "three_way_rrf")


def top10_indices(docs, dense, rerank, pool, e5rank=None):
    pool = list(pool)
    md, sd = float(np.mean(dense[pool])), float(np.std(dense[pool]))
    mr, sr = float(np.mean(rerank[pool])), float(np.std(rerank[pool]))
    fused = (dense[pool] - md) / (sd if sd else 1.0) + (rerank[pool] - mr) / (
        sr if sr else 1.0
    )
    if e5rank is not None:
        fused = fused + e5_term([docs[i] for i in pool], e5rank)
    order = np.argsort(-fused, kind="stable")[:10]
    return [pool[i] for i in order]


def load_raw_external(name, mxbai_path, e5_path, qrels_spec):
    mxbai = {str(r["qid"]): r for r in load_json(mxbai_path)["rows"]}
    e5 = {str(r["qid"]): r for r in load_json(e5_path)["rows"]}
    qrels = load_qrels(name, str(qrels_spec))
    queries = {}
    for q in sorted(set(mxbai) & set(e5) & set(qrels)):
        row = mxbai[q]
        docs = [str(x) for x in row["mxbai_docs"]]
        if len(docs) < 100:
            continue
        queries[q] = {
            "docs": docs,
            "dense": np.asarray(row["mxbai_dense"], dtype=float),
            "rerank": np.asarray(row["mxbai_bge"], dtype=float),
            "bmrank": rank_map({"docs": row.get("bm25_docs", [])}),
            "e5rank": rank_map(e5[q]),
            "rel": {str(d): int(g) for d, g in qrels[q].items()},
        }
    return {name: {"reranker": "bge", "queries": queries}}


def evaluate_group(name, reranker, queries, main=True):
    groups = []
    key_rows = []
    for q, qrow in sorted(queries.items()):
        docs = qrow["docs"]
        dense = np.asarray(qrow["dense"], dtype=float)
        rerank = np.asarray(qrow["rerank"], dtype=float)
        e5rank, bmrank = qrow["e5rank"], qrow["bmrank"]
        rel = qrow["rel"]
        if len(docs) < 100:
            continue
        full = list(range(100))
        k100 = pool_ndcg(docs, dense, rerank, full, rel, e5rank=e5rank)
        top10 = set(top10_indices(docs, dense, rerank, full, e5rank=e5rank))
        for k in KS:
            for method in METHODS:
                if method == "sequential":
                    hs = (k,)
                else:
                    hs = [h for h in HS if h <= k]
                for h in hs:
                    sel = protected_selection(docs, e5rank, bmrank, k, h, method)
                    value = float(pool_ndcg(
                        docs, dense, rerank, sel, rel, e5rank=e5rank
                    ))
                    cover = len(top10.intersection(sel)) / max(len(top10), 1)
                    groups.append({
                        "dataset": name, "reranker": reranker, "K": int(k),
                        "H": int(h), "method": method,
                        "mean_ndcg": value, "k100_top10_coverage": float(cover),
                    })
        seq25 = protected_selection(docs, e5rank, bmrank, 25, 25, "sequential")
        rrf25 = protected_selection(docs, e5rank, bmrank, 25, 0, "three_way_rrf")
        key = protected_selection(docs, e5rank, bmrank, 25, 10, "three_way_rrf")
        key_rows.append({
            "qid": q,
            "dataset": name, "reranker": reranker,
            "key_h10_k25": float(pool_ndcg(
                docs, dense, rerank, key, rel, e5rank=e5rank
            )),
            "sequential_k25": float(pool_ndcg(
                docs, dense, rerank, seq25, rel, e5rank=e5rank
            )),
            "rrf_k25": float(pool_ndcg(
                docs, dense, rerank, rrf25, rel, e5rank=e5rank
            )),
            "k100_e5": float(k100),
            "key_top10_coverage": float(
                len(top10.intersection(key)) / max(len(top10), 1)
            ),
            "sequential_top10_coverage": float(
                len(top10.intersection(seq25)) / max(len(top10), 1)
            ),
            "rrf_top10_coverage": float(
                len(top10.intersection(rrf25)) / max(len(top10), 1)
            ),
        })
    # collapse grid to means
    grid = {}
    for g in groups:
        key = (g["K"], g["H"], g["method"])
        cell = grid.setdefault(key, {"values": [], "covers": []})
        cell["values"].append(g["mean_ndcg"])
        cell["covers"].append(g["k100_top10_coverage"])
    grid_rows = []
    for (k, h, method), cell in sorted(grid.items()):
        grid_rows.append({
            "dataset": name, "reranker": reranker, "K": int(k), "H": int(h),
            "method": method, "mean_ndcg": float(np.mean(cell["values"])),
            "k100_top10_coverage": float(np.mean(cell["covers"])),
            "queries": len(cell["values"]),
        })
    key = {}
    if key_rows:
        vals = np.asarray([r["key_h10_k25"] for r in key_rows])
        seq = np.asarray([r["sequential_k25"] for r in key_rows])
        rrf = np.asarray([r["rrf_k25"] for r in key_rows])
        k100 = np.asarray([r["k100_e5"] for r in key_rows])
        key = {
            "means": {
                "protected_h10_k25": float(vals.mean()),
                "sequential_k25": float(seq.mean()),
                "rrf_k25": float(rrf.mean()),
                "k100_e5": float(k100.mean()),
                "protected_top10_coverage": float(np.mean([r["key_top10_coverage"] for r in key_rows])),
                "sequential_top10_coverage": float(np.mean([r["sequential_top10_coverage"] for r in key_rows])),
                "rrf_top10_coverage": float(np.mean([r["rrf_top10_coverage"] for r in key_rows])),
            },
            "comparisons": {
                "protected_vs_sequential_k25": bootstrap((vals - seq).tolist()),
                "protected_vs_rrf_k25": bootstrap((vals - rrf).tolist()),
                "protected_vs_k100_e5": bootstrap((vals - k100).tolist()),
            },
        }
    return grid_rows, key_rows, key


def collect_external(args):
    out = {}
    sci = Path(args.scidocs_mxbai_report)
    if sci.exists() and Path(args.scidocs_qrels).exists():
        out.update(load_raw_external(
            "scidocs", sci, args.scidocs_e5_report, args.scidocs_qrels
        ))
    argu = Path(args.arguana_mxbai_report)
    if argu.exists() and Path(args.arguana_qrels).exists():
        out.update(load_raw_external(
            "arguana", argu, args.arguana_e5_report, args.arguana_qrels
        ))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--scidocs-mxbai-report", default="C:/RETECO_offload_tmp/arguana_fixed/scidocs_bm25_mxbai_20261214.json")
    ap.add_argument("--scidocs-e5-report", default="C:/RETECO_offload_tmp/arguana_fixed/e5_scidocs_fixed_20261214.json.gz")
    ap.add_argument("--scidocs-qrels", default="C:/RETECO_offload_tmp/scidocs_qrels_test.tsv")
    ap.add_argument("--arguana-mxbai-report", default="C:/RETECO_offload_tmp/arguana_fixed/arguana_mxbai_report_20261214.json")
    ap.add_argument("--arguana-e5-report", default="C:/RETECO_offload_tmp/arguana_fixed/arguana_e5_report_20261214.json")
    ap.add_argument("--arguana-qrels", default="C:/RETECO_offload_tmp/arguana/test.tsv")
    args = ap.parse_args()

    datasets = all_primary()
    external = collect_external(args)
    grid, per_query, key_summary = [], [], {}
    for key, entry in sorted(datasets.items()):
        name, rr = key.split("::")
        g, rows, kk = evaluate_group(name, rr, entry["queries"])
        grid.extend(g)
        per_query.extend(rows)
        key_summary[f"{name}|{rr}"] = kk
    for name, entry in external.items():
        g, rows, kk = evaluate_group(name, "bge", entry["queries"])
        grid.extend(g)
        per_query.extend(rows)
        key_summary[f"{name}|bge"] = kk
    datasets_used = sorted(set(g["dataset"] for g in grid))
    out = {
        "protocol": (
            "fixed-budget protected-head selection from mxbai top-100; "
            "candidate set = original top-H plus top-(K-H) by rank support over H+1..100; "
            "final order = equal-z dense+reranker + 20/(19+rank_E5); "
            "H=0 is global RRF, H=K is sequential; nDCG@10 with full qrels"
        ),
        "datasets": datasets_used,
        "ks": list(KS), "hs": list(HS), "methods": list(METHODS),
        "grid": grid,
        "key_protected_h10_k25": key_summary,
        "key_per_query": per_query,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({
        "datasets": datasets_used,
        "key": {k: v["means"] for k, v in key_summary.items()},
    }, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
