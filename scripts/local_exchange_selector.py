#!/usr/bin/env python3
"""Local exchange selector on top of the sequential K25 pool.

Starting from the ordinary mxbai top-25 documents, the selector may replace up
to B documents with alternatives from the top-R outside pool (R=20 by
standard three-way RRF over ranks 26..100).  A LightGBM regressor is trained
on the signed single-swap nDCG difference

    delta(i, j) = M(C0 - {i} + {j}) - M(C0),  C0 = sequential top-25

using only first-stage features.  Training is leave-one-dataset-out over the
three primary datasets, separately for BGE and Qwen labels.  This is an
exploratory local-search pilot; the greedy composition of predicted
single-swap deltas is approximate, and negative results are reported as-is.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from depth_analysis_common import dcg, ndcg10  # noqa: E402
from learned_set_selector import feature_frame  # noqa: E402
from selection_calibration import all_primary, audit_primary_reports  # noqa: E402
from selection_common import (  # noqa: E402
    bootstrap,
    e5_term,
    pool_ndcg,
    top_indices_by_score,
    triple_rrf_scores,
)

START_K = 25
OUTSIDE_R = 20
STEPS = (3, 5)
TAUS = (0.0, 0.0005, 0.001, 0.002, 0.005, 0.01)
EXTRA_IDX = (0, 1, 7, 18)  # rank, dense z, RRF, head indicator


def pair_deltas(qrow, base, outsiders):
    """Return flattened signed deltas (inside-major) for all 25 x R swaps."""
    docs = qrow["docs"]
    dense = np.asarray(qrow["dense"], float)
    rerank = np.asarray(qrow["rerank"], float)
    md, sd = float(dense.mean()), float(dense.std(ddof=0))
    mr, sr = float(rerank.mean()), float(rerank.std(ddof=0))
    fused = (dense - md) / (sd or 1.0) + (rerank - mr) / (sr or 1.0)
    fused = fused + e5_term(docs, qrow["e5rank"])
    rel = qrow["rel"]
    rel_vec = np.asarray([float(rel.get(d, 0)) for d in docs], float)
    discounts = 1.0 / np.log2(2.0 + np.arange(10, dtype=float))
    ideal = sorted((float(v) for v in rel.values()), reverse=True)[:10]
    denom = float(dcg(ideal)) if ideal else 0.0
    base = np.asarray(base, int)
    outside = np.asarray(outsiders, int)
    base_scores = fused[base]
    base_rel = rel_vec[base]
    order = np.argsort(-base_scores, kind="stable")[:10]
    base_dcg = float(np.sum(base_rel[order] * discounts[:len(order)]))
    base_metric = base_dcg / denom if denom else 0.0
    out_rel = rel_vec[outside]
    m = len(outside)
    deltas = np.empty((len(base), m), dtype=float)
    for ii in range(len(base)):
        mat = np.tile(base_scores, (m, 1))
        mat[:, ii] = fused[outside]
        cols = np.argsort(-mat, axis=1, kind="stable")[:, :10]
        gains = np.where(cols == ii, out_rel[:, None], base_rel[cols])
        dcg_vals = np.sum(gains * discounts[:cols.shape[1]], axis=1)
        deltas[ii, :] = (dcg_vals / denom if denom else 0.0) - base_metric
    return deltas.reshape(-1)


def pair_features(X, base, outsiders):
    A = np.asarray(X, float)[np.asarray(base, int)]
    B = np.asarray(X, float)[np.asarray(outsiders, int)]
    diff = (B[None, :, :] - A[:, None, :]).reshape(-1, X.shape[1])
    a = np.repeat(A, len(B), axis=0)[:, EXTRA_IDX]
    b = np.tile(B, (len(A), 1))[:, EXTRA_IDX]
    return np.concatenate([diff, a, b], axis=1).astype(np.float32)


def build_cell(entry):
    cells = {}
    for q in sorted(entry["queries"]):
        qrow = entry["queries"][q]
        docs = qrow["docs"]
        if len(docs) < 100:
            continue
        X = feature_frame(qrow)
        base = list(range(START_K))
        rrf = triple_rrf_scores(docs, qrow["e5rank"], qrow["bmrank"])
        outside_pool = [i for i in range(100) if i not in set(base)]
        outsiders = top_indices_by_score(rrf, OUTSIDE_R, outside_pool)
        dense = np.asarray(qrow["dense"], float)
        rerank = np.asarray(qrow["rerank"], float)
        rel, e5rank = qrow["rel"], qrow["e5rank"]
        cells[q] = {
            "qrow": qrow, "X": X, "base": base, "outsiders": outsiders,
            "features": pair_features(X, base, outsiders),
            "labels": pair_deltas(qrow, base, outsiders),
            "sequential_k25": float(pool_ndcg(docs, dense, rerank, base, rel, e5rank=e5rank)),
            "rrf_k25": float(pool_ndcg(
                docs, dense, rerank,
                top_indices_by_score(rrf, START_K, list(range(100))),
                rel, e5rank=e5rank)),
            "k100_e5": float(pool_ndcg(
                docs, dense, rerank, list(range(100)), rel, e5rank=e5rank)),
        }
    return cells


def train(cells, reranker):
    Xs, ys = [], []
    for ds, entries in cells.items():
        if ds == reranker:
            continue
        for item in entries.values():
            Xs.append(item["features"])
            ys.append(item["labels"])
    X = np.vstack(Xs); y = np.concatenate(ys)
    model = lgb.LGBMRegressor(
        n_estimators=160, learning_rate=0.05, num_leaves=15,
        min_child_samples=100, subsample=0.8, subsample_freq=1,
        colsample_bytree=0.8, reg_lambda=1.0, random_state=20261215,
        n_jobs=4, verbose=-1,
    )
    model.fit(X, y)
    return model


def greedy_select(item, pred, steps, tau):
    R = len(item["outsiders"])
    used = set()
    removed = set()
    swaps = []
    for _ in range(steps):
        best = None
        for ii in range(START_K):
            if ii in removed:
                continue
            for jj in range(R):
                if jj in used:
                    continue
                v = float(pred[ii, jj])
                if v > tau and (best is None or v > best[0]):
                    best = (v, ii, jj)
        if best is None:
            break
        _, ii, jj = best
        removed.add(ii); used.add(jj)
        swaps.append([int(ii), int(jj), float(pred[ii, jj])])
    selected = [i for i in item["base"] if i not in removed]
    selected.extend(int(item["outsiders"][jj]) for jj in used)
    return selected, swaps


def eval_local(item, pred, steps, tau):
    selected, swaps = greedy_select(item, pred, steps, tau)
    qrow = item["qrow"]
    value = float(pool_ndcg(
        qrow["docs"], np.asarray(qrow["dense"], float),
        np.asarray(qrow["rerank"], float), selected, qrow["rel"],
        e5rank=qrow["e5rank"]))
    return value, swaps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--draws", type=int, default=2000)
    args = ap.parse_args()
    report_audit = audit_primary_reports()
    datasets = all_primary()
    cells = {}
    for key, entry in datasets.items():
        ds, rr = key.split("::")
        cells.setdefault(ds, {})[rr] = build_cell(entry)
        print(f"built {ds}::{rr}: {len(cells[ds][rr])} queries", flush=True)
    summary = {}
    per_query = {}
    comparisons = {}
    # leave-one-dataset-out, separate model per reranker
    for rr in ("bge", "qwen"):
        for target in ("fiqa", "nfcorpus", "scifact"):
            train_cells = {ds: cells[ds][rr] for ds in ("fiqa", "nfcorpus", "scifact") if ds != target}
            model = train(train_cells, "none")
            target_cells = cells[target][rr]
            for q in sorted(target_cells):
                item = target_cells[q]
                pred = model.predict(item["features"]).reshape(START_K, OUTSIDE_R)
                row = {
                    "qid": q, "dataset": target, "reranker": rr,
                    "sequential_k25": item["sequential_k25"],
                    "rrf_k25": item["rrf_k25"],
                    "k100_e5": item["k100_e5"],
                }
                for B in STEPS:
                    for tau in TAUS:
                        val, swaps = eval_local(item, pred, B, tau)
                        row[f"local_B{B}_tau{tau}"] = val
                        if B == STEPS[0] and tau == 0.0:
                            row["swaps_B3_tau0"] = swaps
                per_query.setdefault(f"{target}|{rr}", []).append(row)
            for B in STEPS:
                for tau in TAUS:
                    key = f"{target}|{rr}|B{B}|tau{tau}"
                    vals = np.asarray([r[f"local_B{B}_tau{tau}"] for r in per_query[f"{target}|{rr}"]])
                    seq = np.asarray([r["sequential_k25"] for r in per_query[f"{target}|{rr}"]])
                    rrf = np.asarray([r["rrf_k25"] for r in per_query[f"{target}|{rr}"]])
                    k100 = np.asarray([r["k100_e5"] for r in per_query[f"{target}|{rr}"]])
                    summary[key] = {
                        "dataset": target, "reranker": rr, "B": B, "tau": tau,
                        "mean_local": float(vals.mean()),
                        "mean_sequential_k25": float(seq.mean()),
                        "mean_rrf_k25": float(rrf.mean()),
                        "mean_k100_e5": float(k100.mean()),
                    }
                    comparisons[key + "|vs_sequential"] = bootstrap(
                        (vals - seq).tolist(), draws=args.draws)
                    comparisons[key + "|vs_rrf"] = bootstrap(
                        (vals - rrf).tolist(), draws=args.draws)
                    comparisons[key + "|vs_k100_e5"] = bootstrap(
                        (vals - k100).tolist(), draws=args.draws)
            print(f"done {target}::{rr}", flush=True)
    out = {
        "protocol": (
            "local exchange selector from sequential K25; outside top-20 by "
            "three-way RRF; signed single-swap nDCG labels with fixed top-100 "
            "calibration; LightGBM regression on first-stage features only; "
            "leave-one-dataset-out; greedy up to B swaps with predicted delta "
            "> tau; results are exploratory and may be negative"
        ),
        "start_k": START_K, "outside_r": OUTSIDE_R,
        "steps": list(STEPS), "taus": list(TAUS),
        "features": "31 = 23 pair differences + inside/outside rank,dense,rrf,head",
        "summary": summary, "comparisons": comparisons,
        "per_query": per_query, "report_audit": report_audit,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v["mean_local"] for k, v in summary.items()}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
