#!/usr/bin/env python3
"""Regret landscape and adaptive protected-head analysis (2026-12-15 review).

For K=25 and H in {0,5,10,15,20,25}, this script records the per-query nDCG
of protected-head three-way-RRF selections, the K100+E5 headroom, and the
oracle over H.  It then trains a simple linear (ridge) model to predict the
nDCG of each H from first-stage features only and chooses argmax predicted
nDCG.  Training is leave-one-dataset-out; the rule is deliberately linear and
is reported even if it does not beat the fixed baselines.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from selection_calibration import all_primary, audit_primary_reports  # noqa: E402
from selection_common import (  # noqa: E402
    bootstrap,
    e5_term,
    global_selection,
    pool_ndcg,
    protected_selection,
    rank_map,
)

K = 25
HS = (0, 5, 10, 15, 20, 25)
METHOD = "three_way_rrf"
FEATURES = (
    "e5_top10_overlap", "bm25_top10_overlap",
    "e5_top25_overlap", "bm25_top25_overlap",
    "dense_gap_1_10", "dense_gap_10_25",
    "rrf_removed_top10", "rrf_added_outside25",
    "mean_abs_rank_gap_top10", "mean_abs_rank_gap_top25",
)


def first_stage_features(qrow):
    docs = qrow["docs"]
    dense = np.asarray(qrow["dense"], float)
    e5rank, bmrank = qrow["e5rank"], qrow["bmrank"]
    top10 = set(docs[:10]); top25 = set(docs[:25])
    e5_top10 = {d for d, r in e5rank.items() if r <= 10}
    bm_top10 = {d for d, r in bmrank.items() if r <= 10}
    e5_top25 = {d for d, r in e5rank.items() if r <= 25}
    bm_top25 = {d for d, r in bmrank.items() if r <= 25}
    sd = float(dense.std()) or 1.0
    # global_selection returns integer positions in docs; the overlap features
    # below compare document IDs, so convert the positions back to IDs.
    rrf25 = {docs[i] for i in global_selection(docs, e5rank, bmrank, K)}
    gaps10 = [abs(e5rank.get(d, 101) - (i + 1)) for i, d in enumerate(docs[:10])]
    gaps25 = [abs(e5rank.get(d, 101) - (i + 1)) for i, d in enumerate(docs[:25])]
    return np.asarray([
        len(top10 & e5_top10) / 10.0,
        len(top10 & bm_top10) / 10.0,
        len(top25 & e5_top25) / 25.0,
        len(top25 & bm_top25) / 25.0,
        (dense[0] - dense[9]) / sd,
        (dense[9] - dense[24]) / sd,
        float(len(top10 - rrf25)),
        float(len(rrf25 - top25)),
        float(np.mean(gaps10)),
        float(np.mean(gaps25)),
    ], dtype=float)


def build_cells(datasets):
    cells = {}
    for key, entry in datasets.items():
        ds, rr = key.split("::")
        rows = {}
        for q in sorted(entry["queries"]):
            qrow = entry["queries"][q]
            if len(qrow["docs"]) < 100:
                continue
            docs = qrow["docs"]
            dense = np.asarray(qrow["dense"], float)
            rerank = np.asarray(qrow["rerank"], float)
            rel, e5rank, bmrank = qrow["rel"], qrow["e5rank"], qrow["bmrank"]
            values = {}
            for h in HS:
                sel = protected_selection(docs, e5rank, bmrank, K, h, METHOD)
                values[h] = float(pool_ndcg(docs, dense, rerank, sel, rel, e5rank=e5rank))
            rows[q] = {
                "features": first_stage_features(qrow),
                "values": values,
                "sequential_k25": float(pool_ndcg(
                    docs, dense, rerank, list(range(K)), rel, e5rank=e5rank)),
                "k100_e5": float(pool_ndcg(
                    docs, dense, rerank, list(range(100)), rel, e5rank=e5rank)),
            }
        cells.setdefault(ds, {})[rr] = rows
    return cells


def fit_adaptive(train_rows, target_rows):
    Xtr = np.vstack([r["features"] for r in train_rows])
    ytr = np.asarray([[r["values"][h] for h in HS] for r in train_rows], float)
    scaler = StandardScaler().fit(Xtr)
    models = []
    for j in range(len(HS)):
        m = Ridge(alpha=1.0).fit(scaler.transform(Xtr), ytr[:, j])
        models.append(m)
    Xte = scaler.transform(np.vstack([r["features"] for r in target_rows]))
    pred = np.column_stack([m.predict(Xte) for m in models])
    choice = np.argmax(pred, axis=1)
    actual = np.asarray([[r["values"][h] for h in HS] for r in target_rows], float)
    return choice, actual[np.arange(len(target_rows)), choice], actual


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--draws", type=int, default=4000)
    args = ap.parse_args()
    report_audit = audit_primary_reports()
    cells = build_cells(all_primary())
    summaries = {}
    comparisons = {}
    per_query = {}
    for rr in ("bge", "qwen"):
        for target in ("fiqa", "nfcorpus", "scifact"):
            rows = cells[target][rr]
            qids = sorted(rows)
            target_rows = [rows[q] for q in qids]
            train_rows = [
                r for ds, rrs in cells.items() if ds != target
                for r in rrs[rr].values()
            ]
            choice, adaptive, actual = fit_adaptive(train_rows, target_rows)
            oracle = actual.max(axis=1)
            h0 = actual[:, HS.index(0)]
            h10 = actual[:, HS.index(10)]
            seq = np.asarray([r["sequential_k25"] for r in target_rows], float)
            k100 = np.asarray([r["k100_e5"] for r in target_rows], float)
            key = f"{target}|{rr}"
            summaries[key] = {
                "queries": len(qids),
                "adaptive": float(adaptive.mean()),
                "fixed_h0_rrf_k25": float(h0.mean()),
                "fixed_h10_rrf_k25": float(h10.mean()),
                "sequential_k25": float(seq.mean()),
                "k100_e5": float(k100.mean()),
                "oracle_h_k25": float(oracle.mean()),
                "k100_minus_adaptive_regret": float((k100 - adaptive).mean()),
                "k100_minus_sequential_headroom": float((k100 - seq).mean()),
                "chosen_h_counts": {str(h): int((choice == j).sum()) for j, h in enumerate(HS)},
            }
            comparisons[key + "|adaptive_vs_fixed_h0"] = bootstrap(
                (adaptive - h0).tolist(), draws=args.draws)
            comparisons[key + "|adaptive_vs_fixed_h10"] = bootstrap(
                (adaptive - h10).tolist(), draws=args.draws)
            comparisons[key + "|adaptive_vs_sequential"] = bootstrap(
                (adaptive - seq).tolist(), draws=args.draws)
            comparisons[key + "|adaptive_vs_k100"] = bootstrap(
                (adaptive - k100).tolist(), draws=args.draws)
            per_query[key] = [
                {
                    "qid": q,
                    "choice_h": int(HS[c]),
                    "adaptive": float(a),
                    "values": {str(h): float(v) for h, v in zip(HS, arr)},
                    "sequential_k25": float(s),
                    "k100_e5": float(k),
                }
                for q, c, a, arr, s, k in zip(qids, choice, adaptive, actual, seq, k100)
            ]
            print(f"done {rr} {target}", flush=True)
    out = {
        "protocol": (
            "K25 fixed-head protection with three-way RRF; ridge regression "
            "per H trained leave-one-dataset-out on first-stage features; "
            "argmax predicted nDCG; exploratory adaptive rule, negative "
            "results reported as-is"
        ),
        "features": list(FEATURES), "K": K, "H_grid": list(HS),
        "summaries": summaries, "comparisons": comparisons,
        "per_query": per_query, "report_audit": report_audit,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summaries, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
