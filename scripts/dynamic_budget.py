#!/usr/bin/env python3
"""Query-adaptive reranking budget from first-stage signals.

For each query the policy predicts nDCG@10 at fixed budgets K=25,40,100 and
chooses the budget maximising predicted quality minus a linear per-document
cost ``lambda * (K-25)/75``.  The regressors only see first-stage features;
labels and held-out selection metrics are never used as features.  Primary
collections use leave-one-dataset-out training.  A label-aware oracle and the
fixed-budget policies are reported as upper-bounds and baselines.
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
from selection_common import bootstrap, global_selection, pool_ndcg, triple_rrf_scores  # noqa: E402
from selection_calibration import all_primary  # noqa: E402

BUDGETS = (25, 40, 100)
LAMBDAS = (0.0, 0.0005, 0.001, 0.002, 0.005)
FEATURES = (
    "mean_dense_z_top25", "std_dense_z_top25", "min_dense_z_top25",
    "rrf_gap_1_25", "rrf_gap_25_40", "rrf_std_top25",
    "missing_e5_top25", "missing_bm25_top25",
    "all3_top25", "all3_top10", "overlap_mx_e5_top10", "overlap_mx_bm_top10",
    "mean_rank_spread_top25", "frac_tail_top25", "mean_mxbai_rank_top25",
)


def _ranks(docs, e5rank, bmrank):
    return np.asarray([e5rank.get(d, 101) for d in docs], float), np.asarray(
        [bmrank.get(d, 101) for d in docs], float
    )


def query_features(qrow):
    docs = qrow["docs"]
    dense = np.asarray(qrow["dense"], float)
    z = (dense - dense.mean()) / (dense.std() or 1.0)
    e5, bm = _ranks(docs, qrow["e5rank"], qrow["bmrank"])
    rrf = triple_rrf_scores(docs, qrow["e5rank"], qrow["bmrank"])
    order = np.argsort(-rrf, kind="stable")
    top25 = order[:25]
    top10 = order[:10]
    mx_rank = np.arange(1, len(docs) + 1)
    spread = (np.abs(mx_rank[top25] - e5[top25]) + np.abs(mx_rank[top25] - bm[top25])) / 2.0
    overlap_e5 = len(set(top10.tolist()) & set(np.argsort(e5)[:10].tolist()))
    overlap_bm = len(set(top10.tolist()) & set(np.argsort(bm)[:10].tolist()))
    all3 = (e5 <= 100) & (bm <= 100)
    return np.asarray([
        z[top25].mean(), z[top25].std(), z[top25].min(),
        rrf[top25[0]] - rrf[top25[-1]],
        rrf[top25[-1]] - rrf[order[39]],
        rrf[top25].std(),
        (e5[top25] > 100).mean(), (bm[top25] > 100).mean(),
        all3[top25].mean(), all3[top10].mean(),
        overlap_e5 / 10.0, overlap_bm / 10.0,
        spread.mean(), (mx_rank[top25] > 30).mean(), mx_rank[top25].mean(),
    ], dtype=float)


def metric(qrow, k, docs, k_metric=10):
    selected = global_selection(docs, qrow["e5rank"], qrow["bmrank"], k)
    return float(pool_ndcg(
        docs, np.asarray(qrow["dense"], float), np.asarray(qrow["rerank"], float),
        selected, qrow["rel"], e5rank=qrow["e5rank"], topk=k_metric
    ))


def build_table(entry):
    qrows = {}
    for q in sorted(entry["queries"]):
        qrow = entry["queries"][q]
        if len(qrow["docs"]) < 40:
            continue
        qrows[q] = {
            "X": query_features(qrow),
            "y": np.asarray([metric(qrow, k, qrow["docs"]) for k in BUDGETS], float),
        }
    return qrows


def train_models(qrows, seed=20261214):
    X = np.vstack([v["X"] for v in qrows.values()])
    models = []
    for bi in range(len(BUDGETS)):
        y = np.concatenate([v["y"][[bi]] for v in qrows.values()])
        m = lgb.LGBMRegressor(
            n_estimators=250, learning_rate=0.03, num_leaves=7,
            min_child_samples=8, subsample=0.8, colsample_bytree=0.8,
            random_state=seed + bi, n_jobs=4, verbose=-1,
        )
        m.fit(X, y)
        models.append(m)
    return models


def predict(models, X):
    return np.column_stack([m.predict(X) for m in models])


def choose_budgets(pred, lam):
    utility = pred - lam * (np.asarray(BUDGETS, float)[None, :] - BUDGETS[0]) / (BUDGETS[-1] - BUDGETS[0])
    return np.argmax(utility, axis=1)


def evaluate_policy(qrows, pred, lam):
    chosen_idx = choose_budgets(pred, lam)
    chosen_k = np.asarray(BUDGETS)[chosen_idx]
    y = np.vstack([qrows[q]["y"] for q in sorted(qrows)])
    actual = y[np.arange(len(y)), chosen_idx]
    return actual, chosen_k, chosen_idx


def oracle_policy(qrows, lam):
    y = np.vstack([qrows[q]["y"] for q in sorted(qrows)])
    utility = y - lam * (np.asarray(BUDGETS, float)[None, :] - BUDGETS[0]) / (BUDGETS[-1] - BUDGETS[0])
    idx = np.argmax(utility, axis=1)
    return y[np.arange(len(y)), idx], np.asarray(BUDGETS)[idx]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--draws", type=int, default=2000)
    args = ap.parse_args()
    datasets = all_primary()
    by_ds = {}
    for key, entry in datasets.items():
        ds, rr = key.split("::")
        by_ds.setdefault(ds, {})[rr] = entry
    tables = {}
    for ds, rrs in by_ds.items():
        tables[ds] = {rr: build_table(entry) for rr, entry in rrs.items()}
    summaries = {}
    rows = []
    for ds, rrs in tables.items():
        for rr, qrows in rrs.items():
            train = {}
            for tds, trrs in tables.items():
                if tds == ds:
                    continue
                for q, v in trrs[rr].items():
                    train[(tds, q)] = v
            models = train_models(train)
            qs = sorted(qrows)
            pred = predict(models, np.vstack([qrows[q]["X"] for q in qs]))
            fixed = {k: np.asarray([qrows[q]["y"][BUDGETS.index(k)] for q in qs]) for k in BUDGETS}
            for lam in LAMBDAS:
                actual, chosen_k, chosen_idx = evaluate_policy(qrows, pred, lam)
                key = f"{ds}|{rr}|lambda={lam}"
                summary = {
                    "dataset": ds, "reranker": rr, "lambda": lam,
                    "mean_ndcg": float(actual.mean()),
                    "mean_budget": float(chosen_k.mean()),
                    "chosen_k25": float((chosen_k == 25).mean()),
                    "chosen_k40": float((chosen_k == 40).mean()),
                    "chosen_k100": float((chosen_k == 100).mean()),
                    "fixed_k25": float(fixed[25].mean()), "fixed_k40": float(fixed[40].mean()),
                    "fixed_k100": float(fixed[100].mean()),
                }
                oracle_y, oracle_k = oracle_policy(qrows, lam)
                summary["oracle_ndcg"] = float(oracle_y.mean())
                summary["oracle_mean_budget"] = float(oracle_k.mean())
                summaries[key] = summary
                for k in BUDGETS:
                    diff = actual - fixed[k]
                    comp = bootstrap(diff.tolist(), draws=args.draws)
                    comp.update({"dataset": ds, "reranker": rr, "lambda": lam,
                                 "versus": f"fixed_k{k}", "budget": float(chosen_k.mean())})
                    rows.append(comp)
    out = {
        "protocol": "First-stage feature LightGBM regressor predicts nDCG at K=25/40/100; choose argmax(predicted_ndcg - lambda*(K-25)/75); leave-one-dataset-out primary",
        "features": list(FEATURES), "budgets": list(BUDGETS), "lambdas": list(LAMBDAS),
        "summaries": summaries, "comparisons": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summaries, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
