"""V3: two-round fixed-budget candidate allocation with partial rerank signals.

Protocol (fixed total budget K=15):
  * candidate universe is mxbai top-100;
  * stage-1 selectors are two-way RRF top-15 and the exact two-stage selector;
  * the intersection C0 is reranked in round 1 (common set);
  * the remaining r=15-|C0| slots are filled from the union of both top-15
    selections by a LightGBM policy trained with leave-one-dataset-out;
  * only first-stage features and the observed rerank scores of C0 are used at
    selection time.  Final ranking uses the standard pooled-z fusion with the
    E5 support term over the selected 15 documents.

The supervised target is the greedy full-information oracle subset of size r
from the disagreement set.  This is a two-round experiment, not a deployable
selector; labels and features are kept auditable in the output.
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from learned_set_selector import feature_frame  # noqa: E402
from selection_calibration import all_primary  # noqa: E402
from selection_common import bootstrap  # noqa: E402
from two_stage_selector import (  # noqa: E402
    baseline_indices,
    pool_ndcg_from_pool,
    two_stage_indices,
)

DATASETS = ("fiqa", "nfcorpus", "scifact")
RERANKERS = ("bge", "qwen")
K = 15
SEED = 20261215
CONTEXT_COLS = [0, 1, 3, 4, 6, 7, 10, 15, 16]
CE_NAMES = [
    "ce_observed_n",
    "ce_slope_shrunk",
    "ce_corr",
    "ce_residual_std",
    "ce_pred_candidate",
    "ce_candidate_dense_z",
    "ce_candidate_minus_common_pred",
]


def _common_and_d(rows, ds):
    """Return per-query common/stage1 selections and disagreement indices."""
    out = {}
    for qid in sorted(rows):
        row = rows[qid]
        b = set(baseline_indices(row, K))
        t = set(two_stage_indices(row, k=K))
        common = sorted(b & t)
        d = sorted((b | t) - set(common))
        out[qid] = (row, common, d)
    return out


def _ce_features(row, common, j, docx, rrf2_scores):
    """First-round rerank features for candidate j using only common docs."""
    dense = np.asarray(row["dense"], dtype=float)
    rerank = np.asarray(row["rerank"], dtype=float)
    n = len(common)
    # candidate dense relation to common (always defined)
    if n:
        cm = dense[common]
        cm_mean, cm_std = float(cm.mean()), float(cm.std())
    else:
        cm_mean, cm_std = float(dense.mean()), float(dense.std())
    cz = (float(dense[j]) - cm_mean) / (cm_std or 1.0)
    if n >= 2:
        x = dense[common]
        y = rerank[common]
        xm, ym = float(x.mean()), float(y.mean())
        xc, yc = x - xm, y - ym
        var = float((xc * xc).mean())
        cov = float((xc * yc).mean())
        slope = cov / var if var > 0 else 0.0
        slope_shrunk = slope * n / (n + 5.0)
        pred = ym + slope_shrunk * (float(dense[j]) - xm)
        resid = y - (ym + slope_shrunk * (x - xm))
        resid_std = float(resid.std())
        corr = (
            float(np.corrcoef(x, y)[0, 1])
            if float(x.std()) > 0 and float(y.std()) > 0
            else 0.0
        )
        pred_common = ym
        minus = pred - pred_common
    else:
        slope_shrunk = 0.0
        corr = 0.0
        pred = 0.0
        resid_std = 0.0
        minus = 0.0
    return [
        float(n),
        float(slope_shrunk),
        float(corr),
        float(resid_std),
        float(pred if n >= 2 else 0.0),
        float(cz),
        float(minus if n >= 2 else 0.0),
    ]


def _features_for_candidate(row, common, j, docx, rrf2_rank):
    f = [float(v) for v in docx[j]]
    ctx = []
    for c in CONTEXT_COLS:
        vals = docx[np.asarray(common, dtype=int), c] if common else np.asarray([], dtype=float)
        if len(vals):
            ctx += [float(vals.mean()), float(vals.std()), float(vals.min()), float(vals.max())]
        else:
            ctx += [0.0, 0.0, 0.0, 0.0]
    ce = _ce_features(row, common, j, docx, rrf2_rank)
    return f + ctx + ce


def _names():
    # learned_set_selector FEATURES is the canonical 23-dim first-stage block.
    from learned_set_selector import FEATURES
    names = list(FEATURES)
    for c in CONTEXT_COLS:
        for s in ("mean", "std", "min", "max"):
            names.append(f"ctx_common_{s}_{FEATURES[c]}")
    return names + list(CE_NAMES)


def _bootstrap_diff(values_a, values_b, seed=SEED, draws=2000):
    """Paired bootstrap CI for mean(a-b), resampling query ids."""
    a = np.asarray(values_a, dtype=float)
    b = np.asarray(values_b, dtype=float)
    rng = np.random.default_rng(seed)
    n = len(a)
    diffs = []
    for _ in range(draws):
        idx = rng.integers(0, n, n)
        diffs.append(float(a[idx].mean() - b[idx].mean()))
    diffs.sort()
    point = float(a.mean() - b.mean())
    lo = float(diffs[int(0.025 * (draws - 1))])
    hi = float(diffs[int(0.975 * (draws - 1))])
    return {"mean_a": float(a.mean()), "mean_b": float(b.mean()),
            "diff": point, "ci95": [lo, hi], "n": int(n)}


def build_dataset(primary, ds):
    """Build feature rows and greedy labels for one dataset and both rerankers."""
    out = {}
    for rr in RERANKERS:
        rows = primary[f"{ds}::{rr}"]["queries"]
        selection = _common_and_d(rows, ds)
        qids = sorted(rows)
        docx_by_q = {}
        # feature_frame is first-stage only; reuse across rerankers where possible
        for qid in qids:
            docx_by_q[qid] = np.asarray(feature_frame(rows[qid]), dtype=float)
        out[rr] = {"qids": qids, "rows": rows, "selection": selection,
                   "docx": docx_by_q}
    return out


def prepare_rows(primary, ds):
    data = build_dataset(primary, ds)
    rows_out = {rr: [] for rr in RERANKERS}
    meta = {"common_sizes": {}, "greedy_improvement": {}, "n_skipped": {}}
    for rr in RERANKERS:
        sel = data[rr]["selection"]
        rows = data[rr]["rows"]
        docx = data[rr]["docx"]
        all_common = [len(sel[qid][1]) for qid in data[rr]["qids"]]
        skipped = 0
        for qid in data[rr]["qids"]:
            row, common, d = sel[qid]
            r = K - len(common)
            if r <= 0 or not d:
                skipped += 1
                continue
            # greedy full-information oracle subset from d (size r)
            chosen, cur = [], set(common)
            base_metric = pool_ndcg_from_pool(row, sorted(cur))
            remaining = list(d)
            for _ in range(r):
                best_j, best_m = None, -1.0
                for j in remaining:
                    m = pool_ndcg_from_pool(row, sorted(cur | {j}))
                    if m > best_m + 1e-15:
                        best_m, best_j = m, j
                if best_j is None:
                    # all candidates add no metric gain: keep deterministic order
                    best_j = remaining[0]
                chosen.append(best_j)
                cur.add(best_j)
                remaining.remove(best_j)
            oracle_metric = pool_ndcg_from_pool(row, sorted(cur))
            y = [1.0 if j in set(chosen) else 0.0 for j in d]
            X = np.asarray(
                [_features_for_candidate(row, common, j, docx[qid], None) for j in d],
                dtype=float,
            )
            rows_out[rr].append({
                "qid": qid, "common": common, "d": d, "r": r, "X": X, "y": y,
                "oracle_metric": oracle_metric, "base_metric": float(base_metric),
                "greedy_improvement": float(oracle_metric - base_metric),
                "common_n": len(common),
            })
        cs = all_common
        meta["common_sizes"][rr] = {
            "mean": float(np.mean(cs)) if cs else 0.0,
            "median": float(np.median(cs)) if cs else 0.0,
            "min": int(min(cs)) if cs else 0,
            "max": int(max(cs)) if cs else 0,
        } if cs else {}
        meta["n_skipped"][rr] = int(skipped)
        meta["greedy_improvement"][rr] = float(
            np.mean([x["greedy_improvement"] for x in rows_out[rr]])
        ) if rows_out[rr] else 0.0
    return data, rows_out, meta


def _select_top(row_data, probs):
    r = row_data["r"]
    d = row_data["d"]
    # Tie-break by cheap first-stage triple-RRF feature column (7).
    order = sorted(
        range(len(d)),
        key=lambda k: (-float(probs[k]), -float(row_data["X"][k, 7]), d[k]),
    )[:r]
    return [d[k] for k in order]


def _metric_for_selection(row, common, chosen):
    return pool_ndcg_from_pool(row, sorted(set(common) | set(chosen)))


def run_v3(primary, out_path, seed=SEED):
    all_rows = {rr: {} for rr in RERANKERS}
    meta = {rr: {} for rr in RERANKERS}
    for ds in DATASETS:
        base_data, row_data, ds_meta = prepare_rows(primary, ds)
        for rr in RERANKERS:
            all_rows[rr][ds] = row_data[rr]
            meta[rr][ds] = ds_meta["common_sizes"][rr]
            meta[rr][ds]["greedy_improvement"] = ds_meta["greedy_improvement"][rr]

    results = {}
    for rr in RERANKERS:
        results[rr] = {"datasets": {}}
        for test_ds in DATASETS:
            train = []
            for ds in DATASETS:
                if ds == test_ds:
                    continue
                for item in all_rows[rr][ds]:
                    train.append((item["X"], item["y"]))
            if not train:
                continue
            Xtr = np.vstack([t[0] for t in train])
            ytr = np.concatenate([np.asarray(t[1], dtype=float) for t in train])
            test = all_rows[rr][test_ds]
            item_map = {x["qid"]: x for x in test}
            qids_all = sorted(primary[f"{test_ds}::{rr}"]["queries"])
            preds = {}
            for variant in ("with_ce", "no_ce"):
                if variant == "with_ce":
                    Xtr_use = Xtr
                else:
                    Xtr_use = Xtr[:, : len(_names()) - len(CE_NAMES)]
                model = lgb.LGBMClassifier(
                    n_estimators=250, learning_rate=0.04, num_leaves=31,
                    min_child_samples=30, subsample=0.9, colsample_bytree=0.9,
                    random_state=seed, verbosity=-1,
                )
                model.fit(Xtr_use, ytr)
                vals = []
                for qid in qids_all:
                    item = item_map.get(qid)
                    if item is None:
                        row = primary[f"{test_ds}::{rr}"]["queries"][qid]
                        vals.append(pool_ndcg_from_pool(row, sorted(two_stage_indices(row, k=K))))
                        continue
                    Xu = item["X"] if variant == "with_ce" else item["X"][:, : Xtr_use.shape[1]]
                    p = model.predict_proba(Xu)[:, 1] if len(Xu) else np.asarray([])
                    chosen = _select_top(item, p)
                    m = _metric_for_selection(
                        primary[f"{test_ds}::{rr}"]["queries"][qid],
                        item["common"], chosen,
                    )
                    vals.append(m)
                preds[variant] = vals
            # Baselines and oracle on the complete query set.
            bvals, tsvals, oravals, gvals, common_ns = [], [], [], [], []
            for qid in qids_all:
                row = primary[f"{test_ds}::{rr}"]["queries"][qid]
                bvals.append(pool_ndcg_from_pool(row, sorted(baseline_indices(row, K))))
                tsvals.append(pool_ndcg_from_pool(row, sorted(two_stage_indices(row, k=K))))
                item = item_map.get(qid)
                if item is None:
                    oravals.append(tsvals[-1])
                    gvals.append(0.0)
                    common_ns.append(K)
                else:
                    oravals.append(item["oracle_metric"])
                    gvals.append(item["greedy_improvement"])
                    common_ns.append(item["common_n"])
            results[rr]["datasets"][test_ds] = {
                "n_queries": len(qids_all),
                "n_training_rows_for_fold": len(test),
                "baseline_two_way": float(np.mean(bvals)),
                "two_stage": float(np.mean(tsvals)),
                "v3_with_ce": float(np.mean(preds["with_ce"])),
                "v3_no_ce": float(np.mean(preds["no_ce"])),
                "v3_greedy_oracle": float(np.mean(oravals)),
                "greedy_gain_over_common": float(np.mean(gvals)),
                "comparisons": {
                    "v3_with_ce_minus_two_way": _bootstrap_diff(preds["with_ce"], bvals, seed=seed),
                    "v3_with_ce_minus_two_stage": _bootstrap_diff(preds["with_ce"], tsvals, seed=seed),
                    "v3_with_ce_minus_no_ce": _bootstrap_diff(preds["with_ce"], preds["no_ce"], seed=seed),
                    "v3_no_ce_minus_two_stage": _bootstrap_diff(preds["no_ce"], tsvals, seed=seed),
                },
                "per_query": {
                    "qid": qids_all,
                    "common_n": common_ns,
                    "with_ce": preds["with_ce"],
                    "no_ce": preds["no_ce"],
                    "two_way": bvals,
                    "two_stage": tsvals,
                    "greedy_oracle": oravals,
                },
            }
        # macro average over datasets (equal dataset weights)
        cells = results[rr]["datasets"]
        results[rr]["macro"] = {
            k: float(np.mean([cells[d][k] for d in DATASETS]))
            for k in ("baseline_two_way", "two_stage", "v3_with_ce", "v3_no_ce",
                      "v3_greedy_oracle", "greedy_gain_over_common")
        }
    # Reranker average per dataset, matching E1/E2 convention
    avg = {}
    for ds in DATASETS:
        avg[ds] = {
            k: float(np.mean([
                results[rr]["datasets"][ds][k] for rr in RERANKERS
            ]))
            for k in ("baseline_two_way", "two_stage", "v3_with_ce", "v3_no_ce",
                      "v3_greedy_oracle", "greedy_gain_over_common")
        }
    avg["macro"] = {
        k: float(np.mean([avg[ds][k] for ds in DATASETS]))
        for k in ("baseline_two_way", "two_stage", "v3_with_ce", "v3_no_ce",
                  "v3_greedy_oracle", "greedy_gain_over_common")
    }
    payload = {
        "protocol": {
            "budget_k": K,
            "round1": "intersection of two-way RRF top-15 and exact two-stage top-15",
            "round2": "learned fill of r=15-|common| from disagreement set (union minus common)",
            "selection_features": "23 first-stage features + common-set context + CE calibration of common docs",
            "label": "greedy full-information oracle subset of size r",
            "training": "leave-one-dataset-out LightGBM classifier",
            "evaluation": "exact pooled-z two-stage final fusion over selected 15 docs",
            "note": "Offline cached simulation; final-ranking rerank scores are used only for evaluation after selection."
        },
        "features": len(_names()),
        "feature_names": _names(),
        "meta": meta,
        "results": results,
        "reranker_average": avg,
    }
    with gzip.open(out_path, "wt", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=True, sort_keys=True)
    return payload


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "results/analysis/two_round_budget_20261215.json.gz")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    primary = all_primary()
    if args.limit:
        for ds in DATASETS:
            for rr in RERANKERS:
                rows = primary[f"{ds}::{rr}"]["queries"]
                keep = sorted(rows)[: args.limit]
                primary[f"{ds}::{rr}"]["queries"] = {q: rows[q] for q in keep}
    payload = run_v3(primary, args.out)
    print(json.dumps({
        "out": args.out,
        "reranker_average": payload["reranker_average"],
        "meta": payload["meta"],
    }, indent=2))


if __name__ == "__main__":
    main()
