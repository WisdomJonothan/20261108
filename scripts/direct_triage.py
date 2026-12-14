#!/usr/bin/env python3
"""Direct retain/filter triage on top of the fixed RRF K25 candidate set.

A LightGBM regressor trained only on source datasets predicts the within-pool
reranker z-score from first-stage features.  At inference time:
  retain_high_r   keep the r highest-predicted docs without reranking and
                  rerank the remaining 25-r docs; retained docs use predicted
                  z in the final fusion
  filter_bottom_r drop the r lowest-predicted docs and rerank the remaining
                  25-r docs
Both policies report the actual number of reranked pairs and paired nDCG@10
against full reranking of the same K25 set.  This is a pilot, not a deployed
system; retained/filtered decisions use no target labels.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from depth_analysis_common import ndcg10  # noqa: E402
from learned_set_selector import feature_frame  # noqa: E402
from selection_common import bootstrap, e5_term, global_selection  # noqa: E402
from selection_calibration import all_primary  # noqa: E402

R_VALUES = (0, 5, 10, 15, 20)
POLICIES = ("retain_high", "filter_bottom")


def zscore(x):
    x = np.asarray(x, float)
    return (x - x.mean()) / (x.std() or 1.0), x.mean(), (x.std() or 1.0)


def query_rows(qrow):
    docs = qrow["docs"]
    sel = global_selection(docs, qrow["e5rank"], qrow["bmrank"], 25)
    dense = np.asarray(qrow["dense"], float)
    rerank = np.asarray(qrow["rerank"], float)
    z_d, _, _ = zscore(dense[sel])
    z_r, _, _ = zscore(rerank[sel])
    X = feature_frame(qrow)[np.asarray(sel, dtype=int)]
    return sel, z_d, z_r, X


def fused_ndcg(docs, sel, z_d, z_r, e5rank, rel, topk=10):
    fused = z_d + z_r + e5_term([docs[i] for i in sel], e5rank)
    order = np.argsort(-fused, kind="stable")[:topk]
    return float(ndcg10([docs[sel[i]] for i in order], rel))


def build_table(entry):
    table = {}
    for q in sorted(entry["queries"]):
        qrow = entry["queries"][q]
        if len(qrow["docs"]) < 40:
            continue
        sel, z_d, z_r, X = query_rows(qrow)
        table[q] = {"qrow": qrow, "sel": sel, "z_d": z_d, "z_r": z_r, "X": X}
    return table


def train_models(tables, reranker):
    Xs, ys = [], []
    for ds, rrs in tables.items():
        for q, item in rrs[reranker].items():
            Xs.append(item["X"])
            ys.append(item["z_r"])
    X = np.vstack(Xs); y = np.concatenate(ys)
    # release predictions must be comparable to within-pool z; a shallow model
    # with strong regularisation avoids extrapolating outside [-2, 2].
    m = lgb.LGBMRegressor(
        n_estimators=200, learning_rate=0.03, num_leaves=7,
        min_child_samples=20, subsample=0.8, colsample_bytree=0.8,
        random_state=20261214, n_jobs=4, verbose=-1,
    )
    m.fit(X, y)
    return m


def run_policy(item, pred, policy, r):
    qrow = item["qrow"]; docs = qrow["docs"]; sel = item["sel"]
    order = np.argsort(-pred, kind="stable")
    if policy == "retain_high":
        keep = np.ones(len(sel), dtype=bool)
        z_r = item["z_r"].copy()
        z_r[order[:r]] = pred[order[:r]]
        eval_sel = sel
        cost = len(sel) - r
    else:  # filter_bottom
        drop = set(order[-r:].tolist()) if r else set()
        keep = np.asarray([i not in drop for i in range(len(sel))])
        eval_sel = [sel[i] for i in range(len(sel)) if keep[i]]
        z_r = item["z_r"][keep]
        z_d = item["z_d"][keep]
        cost = len(sel) - r
    if policy == "retain_high":
        z_d = item["z_d"]
    value = fused_ndcg(docs, eval_sel, z_d, z_r, qrow["e5rank"], qrow["rel"])
    return value, cost


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--draws", type=int, default=2000)
    args = ap.parse_args()
    datasets = all_primary()
    tables = {}
    for key, entry in datasets.items():
        ds, rr = key.split("::")
        tables.setdefault(ds, {})[rr] = build_table(entry)
    summaries = {}
    comps = []
    for ds, rrs in tables.items():
        for rr, table in rrs.items():
            train = {tds: trrs for tds, trrs in tables.items() if tds != ds}
            model = train_models(train, rr)
            qs = sorted(table)
            base_full = []
            for q in qs:
                item = table[q]
                base_full.append(run_policy(item, model.predict(item["X"]), "retain_high", 0)[0])
            for policy in POLICIES:
                for r in R_VALUES:
                    vals, costs = [], []
                    for q in qs:
                        item = table[q]
                        pred = model.predict(item["X"])
                        v, cost = run_policy(item, pred, policy, r)
                        vals.append(v); costs.append(cost)
                    vals = np.asarray(vals, float)
                    diff = vals - np.asarray(base_full, float)
                    key = f"{ds}|{rr}|{policy}|r={r}"
                    summaries[key] = {
                        "dataset": ds, "reranker": rr, "policy": policy, "r": r,
                        "mean_ndcg": float(vals.mean()), "mean_reranked": float(np.mean(costs)),
                        "mean_reranked_fraction": float(np.mean(costs) / 25.0),
                        "full_k25_ndcg": float(np.mean(base_full)),
                    }
                    comp = bootstrap(diff.tolist(), draws=args.draws)
                    comp.update({"dataset": ds, "reranker": rr, "policy": policy,
                                 "r": r, "mean_reranked": float(np.mean(costs)),
                                 "versus": "full_k25"})
                    comps.append(comp)
    out = {
        "protocol": "LightGBM within-pool reranker-z predictor; first-stage features only; leave-one-dataset-out primary; retain_high uses predicted z for retained docs, filter_bottom drops docs; no target labels",
        "features": "learned_set_selector.FEATURES",
        "policies": list(POLICIES), "r_values": list(R_VALUES),
        "budget": 25, "summaries": summaries, "comparisons": comps,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summaries, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
