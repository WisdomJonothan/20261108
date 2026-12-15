"""E7--E12: utility-prediction hypotheses and simple-selection baselines.

All experiments use the cached 100-document mxbai reports for FiQA, NFCorpus
and SciFact, separately for BGE and Qwen rerankers.  They are diagnostic
offline experiments, not deployable selectors.

The fixed local reference set S0 is the two-way mxbai+E5 RRF top-15.  The
removed document e is the weakest document of S0 under the cheap first-stage
two-way RRF score (deterministic, no reranker score used to choose e).  For
each of the 85 outsiders j we construct S_j = (S0 - {e}) + {j}, observe the
oracle nDCG@10 difference delta_j = M(S_j) - M(S0), and decompose it exactly
into new-relevant gain, removed-relevant loss and shared-relevant rank change.
The model features never include BGE/Qwen scores, except in the explicitly
marked partial-rerank variant E10 where the rerank scores of the common
top-15 documents are revealed.

E7  single-document first-stage features (23) predict delta (LightGBM and Ridge)
E8  separate regressors for new / removed / shared vs direct delta regression
E9  add current-set context (selected-set statistics, removed-e features, common count)
E10 add partial rerank features for the first-round common document subset
E11 per-document utility selector vs whole-set choice (Ridge) between S0 and S1
E12 random swaps, simple swap rules, full candidate-selection policy baselines

Leave-one-dataset-out training is used for every learned model.  The headline
aggregation averages BGE and Qwen per-query outcomes and then the three
datasets; per-cell values are stored separately.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import pickle
import sys
import zlib
from pathlib import Path

import lightgbm as lgb
import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from depth_analysis_common import dcg, ndcg10  # noqa: E402
from learned_set_selector import FEATURES, feature_frame  # noqa: E402
from selection_calibration import all_primary  # noqa: E402
from selection_common import (  # noqa: E402
    bootstrap,
    e5_term,
    stratified_bootstrap,
    triple_rrf_scores,
    two_way_rrf_scores,
)
from two_stage_selector import (  # noqa: E402
    baseline_indices,
    final_order,
    stage1_indices,
    two_stage_indices,
)

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ("fiqa", "nfcorpus", "scifact")
RERANKERS = ("bge", "qwen")
K = 15
SEED = 20261215
E_IDX = [0, 1, 3, 4, 5, 6, 7, 10, 17, 18]
STAT_IDX = [1, 4, 6, 7, 10, 15, 16]
WS_COLS = [1, 4, 6, 7, 10, 15, 16]
WEIGHT_GRID = [
    (wd, we, wb)
    for wd in (0, 1, 2)
    for we in (0, 1, 2)
    for wb in (0, 1, 2)
    if (wd, we, wb) != (0, 0, 0)
]
CTX_NAMES = (
    [f"ctx_s0_mean_{i}" for i in STAT_IDX]
    + [f"ctx_s0_std_{i}" for i in STAT_IDX]
    + [f"ctx_e_{FEATURES[i]}" for i in E_IDX]
    + ["ctx_common_fraction", "ctx_rrf2_top10_gap"]
)
PARTIAL_NAMES = [
    "partial_known_rerank_mean",
    "partial_known_rerank_std",
    "partial_known_rerank_min",
    "partial_known_rerank_max",
    "partial_known_rerank_p25",
    "partial_known_rerank_p75",
    "partial_e_known",
    "partial_e_rerank_z",
    "partial_common_fraction",
    "partial_predicted_rerank_from_dense",
]


def _strict_outside(primary, rr, limit=None):
    out = {}
    for ds in DATASETS:
        rows = primary[f"{ds}::{rr}"]["queries"]
        qs = sorted(rows)
        if limit is not None:
            qs = qs[:limit]
        out[ds] = (qs, rows)
    return out


def _pool_state(row, pool, rel, idcg):
    """nDCG@10 and per-relevant-document discounted contributions of a pool."""
    order = final_order(row, pool)
    rank = {d: i + 1 for i, d in enumerate(order)}
    cont = {}
    for i in pool:
        d = str(row["docs"][i])
        g = int(rel.get(d, 0))
        if g <= 0:
            continue
        r = rank.get(d, 0)
        disc = 1.0 / math.log2(r + 1) if 0 < r <= 10 else 0.0
        cont[d] = (g * disc / idcg) if idcg else 0.0
    return float(sum(cont.values())), cont, order


def _vec_state(pool, dense, rerank, e5vec, rel_vec, discount10, idcg):
    """Fast nDCG and per-document contribution vector for a 15-doc pool."""
    idx = np.asarray(pool, dtype=int)
    md = dense[idx]
    sd = float(md.std())
    mr = rerank[idx]
    sr = float(mr.std())
    fused = (md - float(md.mean())) / (sd if sd else 1.0)
    fused = fused + (mr - float(mr.mean())) / (sr if sr else 1.0)
    fused = fused + e5vec[idx]
    order = idx[np.argsort(-fused, kind="stable")]
    cont = np.zeros(len(dense), dtype=float)
    top = order[:10]
    cont[top] = rel_vec[top] * discount10[: len(top)] / idcg
    return float(cont.sum()), cont, order


def _decompose_swap(base_cont, new_cont, delta):
    base_set, new_set = set(base_cont), set(new_cont)
    new_gain = float(sum(new_cont[d] for d in new_set - base_set))
    removed_loss = float(-sum(base_cont[d] for d in base_set - new_set))
    shared = float(
        sum(new_cont[d] - base_cont.get(d, 0.0) for d in base_set & new_set)
    )
    total = new_gain + removed_loss + shared
    return new_gain, removed_loss, shared, abs(total - delta)


def _set_summary(docx, pool, cols):
    feats = []
    for c in cols:
        v = docx[np.asarray(pool, int), c]
        feats += [float(v.mean()), float(v.std()), float(v.max()), float(v.min())]
    return feats


def _ws_features(docx, pool, rrf2):
    vals = []
    for c in WS_COLS:
        v = docx[np.asarray(pool, int), c]
        vals += [float(v.mean()), float(v.std())]
    return vals


def _lgb_fit_predict(Xtr, ytr, Xte):
    model = lgb.LGBMRegressor(
        n_estimators=120,
        learning_rate=0.05,
        num_leaves=31,
        min_child_samples=80,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.85,
        reg_lambda=1.0,
        random_state=SEED,
        n_jobs=4,
        verbose=-1,
    )
    model.fit(np.asarray(Xtr, dtype=np.float32), np.asarray(ytr, dtype=float))
    return model.predict(np.asarray(Xte, dtype=np.float32))


def _ridge_fit_predict(Xtr, ytr, Xte):
    scaler = StandardScaler()
    Xtr_s = scaler.fit_transform(np.asarray(Xtr, dtype=np.float64))
    Xte_s = scaler.transform(np.asarray(Xte, dtype=np.float64))
    model = Ridge(alpha=1.0)
    model.fit(Xtr_s, np.asarray(ytr, dtype=float))
    return model.predict(Xte_s)


def build_bundle(primary, rr, limit=None):
    query_specs = _strict_outside(primary, rr, limit)
    cells = {}
    identity_errors = []
    for ds in DATASETS:
        qs, rows = query_specs[ds]
        single_rows, ctx_rows, partial_rows = [], [], []
        y_delta, y_new, y_removed, y_shared = [], [], [], []
        j_rel_all, e_rel_all = [], []
        docx_all, doc_label_all, doc_mask_all = [], [], []
        qids, groups = [], []
        base_m_list, oracle_delta_list, oracle_ndcg_list = [], [], []
        random_delta_list = []
        rule_delta = {k: [] for k in (
            "rrf2_top", "rrf3_top", "dense_top", "e5_top", "bm25_top", "next_mxbai",
            "true_relevance_top",
        )}
        policy_methods = {}
        weight_policy = []
        ws_init, ws_partial, y_ws = [], [], []
        n_queries = 0
        v2_budget_unions, v2_budget_overs, v2_known_contains_e_list = [], [], []
        for qid in qs:
            row = rows[qid]
            if len(row["docs"]) != 100:
                continue
            q = dict(row)
            q["docs"] = [str(d) for d in row["docs"]]
            q["e5rank"] = {str(d): int(r) for d, r in row["e5rank"].items()}
            q["bmrank"] = {str(d): int(r) for d, r in row["bmrank"].items()}
            q["rel"] = {str(d): int(g) for d, g in row["rel"].items()}
            docs = q["docs"]
            rel = q["rel"]
            idcg = dcg(sorted((float(g) for g in rel.values()), reverse=True)[:10])
            if idcg <= 0:
                continue
            docx = feature_frame(q).astype(np.float32)
            dense = np.asarray(q["dense"], float)
            rerank = np.asarray(q["rerank"], float)
            e5vec = e5_term(docs, q["e5rank"])
            rel_vec = np.asarray([float(rel.get(d, 0)) for d in docs], float)
            discount10 = 1.0 / np.log2(2.0 + np.arange(10, dtype=float))
            rrf2 = two_way_rrf_scores(docs, q["e5rank"])
            rrf3 = triple_rrf_scores(docs, q["e5rank"], q["bmrank"])

            s0 = baseline_indices(q, K)
            # Keep the standard 25-document stage-1 pool for K<=25; for
            # larger budgets the stage-1 pool must be at least K.
            s1 = two_stage_indices(q, max(25, K), K)
            s3_15 = stage1_indices(q, K)
            s25 = stage1_indices(q, 25)
            base_m, base_cont_vec, base_order = _vec_state(
                s0, dense, rerank, e5vec, rel_vec, discount10, idcg
            )
            base_rel_set = {i for i in s0 if rel_vec[i] > 0}
            e = min(s0, key=lambda i: (rrf2[i], i))
            base_minus_e = [i for i in s0 if i != e]
            common = sorted(set(s0) & set(s1), key=lambda i: (-rrf2[i], i))

            ctx = []
            for c in STAT_IDX:
                v = docx[np.asarray(s0, int), c]
                ctx += [float(v.mean()), float(v.std())]
            ctx += [float(docx[e, c]) for c in E_IDX]
            ctx += [len(common) / float(K)]
            s0_rrf = sorted((float(rrf2[i]) for i in s0), reverse=True)
            ctx += [float(s0_rrf[9] - s0_rrf[10]) if len(s0_rrf) > 10 else 0.0]

            # V2 must never rerank a document that it then removes: e is
            # already scored only if it is in ``known``; excluding it keeps
            # |known union final_selected| <= K for every swap candidate.
            known = [j for j in common if j != e][:min(10, K - 1)]
            if known:
                kv = rerank[np.asarray(known, int)]
                kmean, kstd = float(kv.mean()), float(kv.std())
                kmin, kmax = float(kv.min()), float(kv.max())
                kp25, kp75 = float(np.percentile(kv, 25)), float(np.percentile(kv, 75))
            else:
                kmean = kstd = kmin = kmax = kp25 = kp75 = 0.0
            partial = [
                kmean,
                kstd,
                kmin,
                kmax,
                kp25,
                kp75,
                float(e in known),
                (float(rerank[e] - kmean) / kstd) if (e in known and kstd) else 0.0,
                len(common) / float(K),
            ]
            # Per-query linear calibration from dense z to the revealed rerank
            # scores; shrunk because only up to ten known docs are available.
            if known:
                kd = docx[np.asarray(known, int), 1].astype(float)
                kd_mean = float(kd.mean())
                kd_var = float(kd.var())
                kcov = float(np.mean((kd - kd_mean) * (kv - kv.mean())))
                slope = (kcov / kd_var) if kd_var > 1e-8 else 0.0
                slope *= float(len(known)) / float(len(known) + 5)
                intercept = kmean - slope * kd_mean
            else:
                slope = 0.0
                intercept = 0.0

            outsiders = [i for i in range(100) if i not in s0]
            v2_budget_max_union = max(
                (len(set(known) | set(base_minus_e + [j])) for j in outsiders),
                default=K,
            )
            v2_budget_over = int(v2_budget_max_union > K)
            v2_known_contains_e = int(e in known)
            v2_budget_unions.append(v2_budget_max_union)
            v2_budget_overs.append(v2_budget_over)
            v2_known_contains_e_list.append(v2_known_contains_e)
            deltas = []
            start = len(y_delta)
            for j in outsiders:
                pool = base_minus_e + [j]
                m1, new_cont_vec, _ = _vec_state(
                    pool, dense, rerank, e5vec, rel_vec, discount10, idcg
                )
                delta = m1 - base_m
                new_set = set(pool)
                new_rel_set = {i for i in new_set if rel_vec[i] > 0}
                ng = float(sum(new_cont_vec[i] for i in new_rel_set - base_rel_set))
                nl = float(-sum(base_cont_vec[i] for i in base_rel_set - new_rel_set))
                ns = float(sum(
                    new_cont_vec[i] - base_cont_vec[i]
                    for i in base_rel_set & new_rel_set
                ))
                err = abs(ng + nl + ns - delta)
                identity_errors.append(err)
                single_rows.append(docx[j])
                ctx_rows.append(ctx)
                partial_rows.append(
                    partial + [float(intercept + slope * float(docx[j, 1]))]
                )
                y_delta.append(delta)
                y_new.append(ng)
                y_removed.append(nl)
                y_shared.append(ns)
                j_rel_all.append(float(rel_vec[j]))
                e_rel_all.append(float(rel_vec[e]))
                deltas.append(delta)
            end = len(y_delta)
            # Simple swap rules over the same outsider rows.
            pos = {j: start + z for z, j in enumerate(outsiders)}
            rule_choice = {
                "rrf2_top": max(outsiders, key=lambda i: (rrf2[i], -i)),
                "rrf3_top": max(outsiders, key=lambda i: (rrf3[i], -i)),
                "dense_top": max(outsiders, key=lambda i: (dense[i], -i)),
                "e5_top": min(outsiders, key=lambda i: (q["e5rank"].get(docs[i], 10000), i)),
                "bm25_top": min(outsiders, key=lambda i: (q["bmrank"].get(docs[i], 10000), i)),
                "next_mxbai": min(outsiders),
                "true_relevance_top": max(outsiders, key=lambda i: (rel_vec[i], rrf2[i], -i)),
            }
            for name, idx in rule_choice.items():
                rule_delta[name].append(float(y_delta[pos[idx]]))
            qids.append(str(qid))
            groups.append((start, end))
            base_m_list.append(float(base_m))
            od = float(max(deltas)) if deltas else 0.0
            oracle_delta_list.append(od)
            oracle_ndcg_list.append(float(base_m + od))
            random_delta_list.append(float(np.mean(deltas)) if deltas else 0.0)

            # Per-document sampled exchange labels for E11.
            rng = np.random.default_rng(zlib.crc32(f"{ds}|{qid}|{rr}".encode()) & 0xFFFFFFFF)
            top4 = sorted(outsiders, key=lambda i: (-rrf3[i], i))[:4]
            rest = [i for i in outsiders if i not in top4]
            rng.shuffle(rest)
            sample = top4 + rest[: max(0, 8 - len(top4))]
            samp_delta = {j: [] for j in sample}
            sel_delta = {i: [] for i in s0}
            for i in s0:
                for j in sample:
                    pool = [x for x in s0 if x != i] + [j]
                    m1 = _vec_state(
                        pool, dense, rerank, e5vec, rel_vec, discount10, idcg
                    )[0]
                    dd = m1 - base_m
                    sel_delta[i].append(dd)
                    samp_delta[j].append(dd)
            lvec = np.full(100, np.nan, dtype=np.float32)
            mask = np.zeros(100, dtype=bool)
            for i in s0:
                # Retention value: removing a useful document lowers nDCG.
                lvec[i] = float(-np.mean(sel_delta[i]))
                mask[i] = True
            for j in sample:
                lvec[j] = float(np.mean(samp_delta[j]))
                mask[j] = True
            docx_all.append(docx)
            doc_label_all.append(lvec)
            doc_mask_all.append(mask)

            # Full-coverage policy baselines and selected linear-fusion grid.
            def pstate(pool):
                return float(_vec_state(
                    pool, dense, rerank, e5vec, rel_vec, discount10, idcg
                )[0])

            pol = {
                "two_way_rrf_k15": float(base_m),
                "two_stage_k15": pstate(s1),
                "three_way_rrf_k15": pstate(s3_15),
                "sequential_k15": pstate(list(range(K))),
                "dense_top15": pstate(sorted(range(100), key=lambda i: (-dense[i], i))[:K]),
                "e5_top15": pstate(sorted(range(100), key=lambda i: (q["e5rank"].get(docs[i], 10000), i))[:K]),
                "bm25_top15": pstate(sorted(range(100), key=lambda i: (q["bmrank"].get(docs[i], 10000), i))[:K]),
                "full_mxbai100": pstate(list(range(100))),
            }
            for name, val in pol.items():
                policy_methods.setdefault(name, []).append(val)
            dens_z = docx[:, 1].astype(float)
            e5s = docx[:, 15].astype(float)
            bms = docx[:, 16].astype(float)
            wvals = []
            for wd, we, wb in WEIGHT_GRID:
                sc = wd * dens_z + we * e5s + wb * bms
                top = sorted(range(100), key=lambda i: (-sc[i], i))[:K]
                wvals.append(pstate(top))
            weight_policy.append(wvals)

            # Whole-set choice between S0 and S1.
            ws_init.append(
                _ws_features(docx, s0, rrf2) + _ws_features(docx, s1, rrf2)
                + [len(common) / float(K)]
            )
            ws_partial.append([float(x) for x in partial[:6]] + [len(common) / float(K)])
            y_ws.append(float(pol["two_stage_k15"] - base_m))
            n_queries += 1

        single_rows = np.asarray(single_rows, dtype=np.float32)
        ctx_rows = np.asarray(ctx_rows, dtype=np.float32)
        partial_rows = np.asarray(partial_rows, dtype=np.float32)
        cells[ds] = {
            "qids": qids,
            "groups": groups,
            "single": single_rows,
            "context": ctx_rows,
            "partial": partial_rows,
            "y_delta": np.asarray(y_delta, float),
            "y_new": np.asarray(y_new, float),
            "y_removed": np.asarray(y_removed, float),
            "y_shared": np.asarray(y_shared, float),
            "j_rel": np.asarray(j_rel_all, float),
            "e_rel": np.asarray(e_rel_all, float),
            "docx": np.asarray(docx_all, dtype=np.float32),
            "doc_label": np.asarray(doc_label_all, dtype=np.float32),
            "doc_mask": np.asarray(doc_mask_all, bool),
            "base_m": np.asarray(base_m_list, float),
            "oracle_delta": np.asarray(oracle_delta_list, float),
            "oracle_ndcg": np.asarray(oracle_ndcg_list, float),
            "random_delta": np.asarray(random_delta_list, float),
            "rule_delta": {k: np.asarray(v, float) for k, v in rule_delta.items()},
            "policy_methods": {k: np.asarray(v, float) for k, v in policy_methods.items()},
            "weight_policy": np.asarray(weight_policy, float),
            "ws_init": np.asarray(ws_init, dtype=np.float32),
            "ws_partial": np.asarray(ws_partial, dtype=np.float32),
            "y_ws": np.asarray(y_ws, float),
            "v2_budget_union_sizes": np.asarray(v2_budget_unions, int),
            "v2_budget_over_queries": int(sum(v2_budget_overs)),
            "v2_known_contains_e": int(sum(v2_known_contains_e_list)),
        }
    return {"cells": cells, "identity_errors": identity_errors}


def _features(cell, kind):
    if kind == "A":
        return cell["single"]
    if kind == "B":
        return np.concatenate([cell["single"], cell["context"]], axis=1)
    if kind == "C":
        return np.concatenate([cell["single"], cell["context"], cell["partial"]], axis=1)
    raise ValueError(kind)


def _query_metrics_base(cell):
    return {
        "qids": cell["qids"],
        "base_m": cell["base_m"],
        "oracle_delta": cell["oracle_delta"],
        "oracle_ndcg": cell["oracle_ndcg"],
        "random_delta": cell["random_delta"],
    }


def _top1_query_outcomes(pred, y_delta, groups, base_m, oracle_delta, oracle_ndcg):
    sel_delta, sel_ndcg, hits = [], [], []
    for (st, en), b, od, on in zip(groups, base_m, oracle_delta, oracle_ndcg):
        sl = pred[st:en]
        k = int(np.argmax(sl))
        d = float(y_delta[st + k])
        sel_delta.append(d)
        sel_ndcg.append(float(b + d))
        hits.append(float(d >= od - 1e-12))
    return np.asarray(sel_delta), np.asarray(sel_ndcg), np.asarray(hits)


def _regression_fit(bundle):
    cells = bundle["cells"]
    datasets = list(DATASETS)
    # held-out predictions for direct A/B/C, decomposition C, and Ridge A.
    preds = {
        m: {ds: None for ds in datasets}
        for m in ("A_direct", "A_ridge", "B_direct", "C_direct", "C_decomposed")
    }
    comp_preds = {ds: {} for ds in datasets}
    for held in datasets:
        train = [d for d in datasets if d != held]
        XAtr = np.concatenate([_features(cells[d], "A") for d in train], axis=0)
        XBtr = np.concatenate([_features(cells[d], "B") for d in train], axis=0)
        XCtr = np.concatenate([_features(cells[d], "C") for d in train], axis=0)
        ytr = np.concatenate([cells[d]["y_delta"] for d in train])
        Xte = {
            "A": _features(cells[held], "A"),
            "B": _features(cells[held], "B"),
            "C": _features(cells[held], "C"),
        }
        preds["A_direct"][held] = _lgb_fit_predict(XAtr, ytr, Xte["A"])
        preds["A_ridge"][held] = _ridge_fit_predict(XAtr, ytr, Xte["A"])
        preds["B_direct"][held] = _lgb_fit_predict(XBtr, ytr, Xte["B"])
        preds["C_direct"][held] = _lgb_fit_predict(XCtr, ytr, Xte["C"])
        new_p = _lgb_fit_predict(
            XCtr, np.concatenate([cells[d]["y_new"] for d in train]), Xte["C"]
        )
        rem_p = _lgb_fit_predict(
            XCtr, np.concatenate([cells[d]["y_removed"] for d in train]), Xte["C"]
        )
        shp = _lgb_fit_predict(
            XCtr, np.concatenate([cells[d]["y_shared"] for d in train]), Xte["C"]
        )
        preds["C_decomposed"][held] = new_p + rem_p + shp
        comp_preds[held] = {"new": new_p, "removed": rem_p, "shared": shp}
    return preds, comp_preds


def _relevance_diagnostics(cell):
    """E7: how much swap-utility variance is explained by doc-level qrels alone."""
    y = np.asarray(cell["y_delta"], float)
    j = np.asarray(cell["j_rel"], float)
    e = np.asarray(cell["e_rel"], float)
    ss = float(np.sum((y - y.mean()) ** 2)) if len(y) else 0.0

    def eta_and_means(cols):
        keys = list(zip(*[c.tolist() for c in cols]))
        buckets = {}
        for i, key in enumerate(keys):
            buckets.setdefault(key, []).append(float(y[i]))
        if ss <= 0:
            return 0.0, {}
        between = sum(len(v) * (float(np.mean(v)) - float(y.mean())) ** 2 for v in buckets.values())
        means = {
            "|".join(str(int(k)) for k in key): {
                "n": len(v), "mean_delta": float(np.mean(v))
            }
            for key, v in sorted(buckets.items())
        }
        return between / ss, means

    eta_j, means_j = eta_and_means([(j > 0).astype(int)])
    eta_e, means_e = eta_and_means([(e > 0).astype(int)])
    eta_je, means_je = eta_and_means([(j > 0).astype(int), (e > 0).astype(int)])
    return {
        "rows": int(len(y)),
        "fraction_incoming_relevant": float((j > 0).mean()) if len(y) else 0.0,
        "fraction_removed_relevant": float((e > 0).mean()) if len(y) else 0.0,
        "eta2_incoming_relevance": eta_j,
        "eta2_removed_relevance": eta_e,
        "eta2_joint_relevance": eta_je,
        "mean_delta_by_incoming_relevance": means_j,
        "mean_delta_by_removed_relevance": means_e,
        "mean_delta_by_joint_relevance": means_je,
    }


def analyze_reranker(primary, rr, bundle):
    cells = bundle["cells"]
    preds, comp_preds = _regression_fit(bundle)
    methods = list(preds) + [
        "local_random_swap", "local_oracle_swap",
        "local_rule_rrf2_top", "local_rule_rrf3_top", "local_rule_dense_top",
        "local_rule_e5_top", "local_rule_bm25_top", "local_rule_next_mxbai",
        "policy_two_way_rrf_k15", "policy_two_stage_k15",
        "policy_three_way_rrf_k15", "policy_sequential_k15",
        "policy_dense_top15", "policy_e5_top15", "policy_bm25_top15",
        "policy_full_mxbai100", "policy_linear_fusion_lodo",
        "e11_per_doc_utility", "e11_whole_set_ridge_initial",
        "e11_whole_set_ridge_partial", "e11_whole_set_oracle",
    ]
    result = {"reranker": rr, "cells": {}, "identity":{"max_abs_error": 0.0}}
    if bundle["identity_errors"]:
        result["identity"]["max_abs_error"] = float(np.max(bundle["identity_errors"]))
    per_query_ndcg = {ds: {m: [] for m in methods} for ds in DATASETS}
    query_ids = {ds: cells[ds]["qids"] for ds in DATASETS}
    cell_summary = {}

    for ds in DATASETS:
        cell = cells[ds]
        qids = cell["qids"]
        base_m = cell["base_m"]
        out = {}
        # Direct/decomposition features.
        for m in preds:
            pred = preds[m][ds]
            sel_d, sel_n, hits = _top1_query_outcomes(
                pred, cell["y_delta"], cell["groups"], base_m,
                cell["oracle_delta"], cell["oracle_ndcg"],
            )
            sp = float(spearmanr(pred, cell["y_delta"]).statistic)
            mae = float(np.mean(np.abs(pred - cell["y_delta"])))
            rmse = float(np.sqrt(np.mean((pred - cell["y_delta"]) ** 2)))
            denom = float(np.sum((cell["y_delta"] - cell["y_delta"].mean()) ** 2))
            r2 = 1.0 - float(np.sum((pred - cell["y_delta"]) ** 2)) / denom if denom else 0.0
            out[m] = {
                "spearman": sp, "mae": mae, "rmse": rmse, "r2": r2,
                "mean_selected_delta": float(sel_d.mean()),
                "mean_selected_ndcg": float(sel_n.mean()),
                "top1_hit_rate": float(hits.mean()),
                "n_rows": int(len(pred)),
            }
            per_query_ndcg[ds][m] = sel_n.tolist()
        # Component-level diagnostics for E8.
        out["component_diagnostics"] = {}
        for comp in ("new", "removed", "shared"):
            truth = cells[ds][f"y_{comp}"]
            pp = comp_preds[ds][comp]
            out["component_diagnostics"][comp] = {
                "spearman": float(spearmanr(pp, truth).statistic),
                "mae": float(np.mean(np.abs(pp - truth))),
                "truth_mean": float(truth.mean()),
                "truth_std": float(truth.std()),
            }
        out["label_identity"] = {
            "max_abs_error": float(
                np.max(np.abs(cell["y_new"] + cell["y_removed"] + cell["y_shared"] - cell["y_delta"]))
            )
        }
        out["e7_relevance_diagnostics"] = _relevance_diagnostics(cell)
        # Local swap baselines.
        def add_local(name, ndcg):
            out[name] = {
                "mean_selected_ndcg": float(np.mean(ndcg)),
                "mean_selected_delta": float(np.mean(np.asarray(ndcg) - base_m)),
            }
            per_query_ndcg[ds][name] = list(map(float, ndcg))
        add_local("local_oracle_swap", cell["oracle_ndcg"])
        add_local("local_random_swap", base_m + cell["random_delta"])
        for rule, vals in cell["rule_delta"].items():
            add_local(f"local_rule_{rule}", base_m + vals)
        # Full candidate policies.
        for pname, vals in cell["policy_methods"].items():
            add_local(f"policy_{pname}", vals)
        # Local LODO linear fusion weights (choose by the other two datasets).
        for held in DATASETS:
            if held != ds:
                continue
            train_idx = [list(DATASETS).index(d) for d in DATASETS if d != ds]
            # mean weight-policy nDCG per dataset, then equal-dataset average
            # (datasets have different query counts, so shapes cannot stack)
            mean_train = np.mean(
                [cells[d]["weight_policy"].mean(axis=0) for d in DATASETS if d != ds],
                axis=0,
            )
            best_w = int(np.argmax(mean_train))
            add_local(
                "policy_linear_fusion_lodo",
                cells[ds]["weight_policy"][:, best_w],
            )
        # E11 whole-set Ridge LODO (fill below after loop over held-out ds).
        cell_summary[ds] = out

    # E11: per-document utility selector and whole-set choice.
    # Whole-set Ridge LODO.
    for ds in DATASETS:
        train = [d for d in DATASETS if d != ds]
        cell = cells[ds]
        for kind in ("ws_init", "ws_partial"):
            Xtr = np.concatenate([cells[d][kind] for d in train], axis=0)
            ytr = np.concatenate([cells[d]["y_ws"] for d in train])
            Xte = cell[kind]
            pred = _ridge_fit_predict(Xtr, ytr, Xte)
            chosen = np.where(pred > 0.0, cell["policy_methods"]["two_stage_k15"], cell["policy_methods"]["two_way_rrf_k15"])
            name = "e11_whole_set_ridge_initial" if kind == "ws_init" else "e11_whole_set_ridge_partial"
            cell_summary[ds][name] = {
                "mean_selected_ndcg": float(chosen.mean()),
                "accuracy_choose_better": float(
                    np.mean((pred > 0) == (cell["y_ws"] > 0))
                ),
                "n_queries": int(len(pred)),
            }
            per_query_ndcg[ds][name] = chosen.tolist()
        cell_summary[ds]["e11_whole_set_oracle"] = {
            "mean_selected_ndcg": float(
                np.maximum(cell["policy_methods"]["two_way_rrf_k15"], cell["policy_methods"]["two_stage_k15"]).mean()
            )
        }
        per_query_ndcg[ds]["e11_whole_set_oracle"] = np.maximum(
            cell["policy_methods"]["two_way_rrf_k15"], cell["policy_methods"]["two_stage_k15"]
        ).tolist()

    # Per-document selector: train on labeled rows from the other two datasets,
    # predict all 100 documents for the held-out dataset, and select top-15.
    for ds in DATASETS:
        train = [d for d in DATASETS if d != ds]
        Xtr = np.concatenate(
            [cells[d]["docx"][cells[d]["doc_mask"]] for d in train], axis=0
        )
        ytr = np.concatenate(
            [cells[d]["doc_label"][cells[d]["doc_mask"]] for d in train], axis=0
        )
        model = lgb.LGBMRegressor(
            n_estimators=120, learning_rate=0.05, num_leaves=31,
            min_child_samples=80, subsample=0.8, subsample_freq=1,
            colsample_bytree=0.85, reg_lambda=1.0, random_state=SEED,
            n_jobs=4, verbose=-1,
        )
        model.fit(Xtr, ytr)
        docx = cells[ds]["docx"]
        ndcgs = []
        rows = primary[f"{ds}::{rr}"]["queries"]
        for qi, qid in enumerate(cells[ds]["qids"]):
            pred_doc = model.predict(docx[qi])
            top = sorted(range(100), key=lambda i: (-float(pred_doc[i]), i))[:K]
            row = rows[qid]
            q = dict(row)
            q["docs"] = [str(d) for d in row["docs"]]
            q["rel"] = {str(d): int(g) for d, g in row["rel"].items()}
            rel = q["rel"]
            idcg = dcg(sorted((float(g) for g in rel.values()), reverse=True)[:10])
            m, _, _ = _pool_state(q, top, rel, idcg)
            ndcgs.append(float(m))
        cell_summary[ds]["e11_per_doc_utility"] = {
            "mean_selected_ndcg": float(np.mean(ndcgs)),
            "n_queries": int(len(ndcgs)),
        }
        per_query_ndcg[ds]["e11_per_doc_utility"] = ndcgs

    result["cells"] = cell_summary
    result["per_query_ndcg"] = per_query_ndcg
    result["query_ids"] = query_ids
    return result


def aggregate(results_by_rr, bundle_by_rr):
    """Macro tables averaged over rerankers per query, then datasets."""
    # collect cell means per dataset/cell/reranker/method from results
    rrs = tuple(results_by_rr.keys())
    method_names = sorted(
        set().union(*[
            set(results_by_rr[rr]["cells"][ds].keys())
            for rr in rrs for ds in DATASETS
        ])
    )
    # only methods with mean_selected_ndcg
    method_names = [
        m for m in method_names
        if all(
            isinstance(results_by_rr[rr]["cells"][ds].get(m), dict)
            and "mean_selected_ndcg" in results_by_rr[rr]["cells"][ds].get(m, {})
            for rr in rrs for ds in DATASETS
        )
    ]
    tables = {"by_cell": {}, "by_dataset_reranker": {}, "macro": {}}
    for ds in DATASETS:
        tables["by_cell"][ds] = {}
        for rr in rrs:
            tables["by_cell"][ds][rr] = {
                m: float(results_by_rr[rr]["cells"][ds][m]["mean_selected_ndcg"])
                for m in method_names
            }
    # Per-query reranker average, then dataset mean.
    per_query_avg = {m: {} for m in method_names}
    for ds in DATASETS:
        qsets = [set(results_by_rr[rr]["query_ids"][ds]) for rr in rrs]
        common = sorted(set.intersection(*qsets))
        # align per_query lists by qid index (all cells have same qid ordering)
        idx = {
            rr: {q: i for i, q in enumerate(results_by_rr[rr]["query_ids"][ds])}
            for rr in rrs
        }
        per_query_avg_ds = {}
        for m in method_names:
            vals = []
            for q in common:
                vv = [
                    results_by_rr[rr]["per_query_ndcg"][ds][m][idx[rr][q]]
                    for rr in rrs
                ]
                vals.append(float(np.mean(vv)))
            per_query_avg_ds[m] = vals
            per_query_avg[m][ds] = vals
            tables["by_dataset_reranker"][ds] = tables["by_dataset_reranker"].get(ds, {})
            tables["by_dataset_reranker"][ds][m] = float(np.mean(vals))
    for m in method_names:
        tables["macro"][m] = float(
            np.mean([np.mean(per_query_avg[m][ds]) for ds in DATASETS])
        )
    # Key paired bootstrap comparisons: rerankers are averaged per query,
    # then datasets are resampled independently and weighted equally.
    def paired_by_dataset(a, b):
        return {
            ds: np.asarray(per_query_avg[a][ds], dtype=float)
            - np.asarray(per_query_avg[b][ds], dtype=float)
            for ds in DATASETS
        }
    comps = {}
    pairs = [
        ("A_direct", "policy_two_way_rrf_k15"),
        ("A_ridge", "policy_two_way_rrf_k15"),
        ("B_direct", "policy_two_way_rrf_k15"),
        ("C_direct", "policy_two_way_rrf_k15"),
        ("C_decomposed", "policy_two_way_rrf_k15"),
        ("B_direct", "A_direct"),
        ("C_direct", "B_direct"),
        ("C_direct", "A_direct"),
        ("C_decomposed", "C_direct"),
        ("C_decomposed", "A_direct"),
        ("A_ridge", "A_direct"),
        ("e11_per_doc_utility", "e11_whole_set_ridge_initial"),
        ("e11_per_doc_utility", "e11_whole_set_ridge_partial"),
        ("e11_per_doc_utility", "e11_whole_set_oracle"),
        ("e11_per_doc_utility", "policy_two_stage_k15"),
        ("e11_per_doc_utility", "policy_three_way_rrf_k15"),
        ("e11_whole_set_ridge_initial", "policy_two_way_rrf_k15"),
        ("e11_whole_set_ridge_partial", "e11_whole_set_ridge_initial"),
        ("e11_whole_set_oracle", "policy_two_stage_k15"),
        ("policy_two_stage_k15", "policy_two_way_rrf_k15"),
        ("policy_three_way_rrf_k15", "policy_two_way_rrf_k15"),
        ("policy_linear_fusion_lodo", "policy_two_way_rrf_k15"),
        ("local_oracle_swap", "policy_two_way_rrf_k15"),
        ("local_oracle_swap", "C_direct"),
        ("local_rule_rrf2_top", "policy_two_way_rrf_k15"),
        ("local_rule_true_relevance_top", "policy_two_way_rrf_k15"),
        ("local_rule_true_relevance_top", "A_direct"),
        ("local_rule_bm25_top", "policy_two_way_rrf_k15"),
        ("local_rule_bm25_top", "local_rule_dense_top"),
        ("local_rule_bm25_top", "local_rule_rrf3_top"),
        ("local_rule_bm25_top", "policy_two_stage_k15"),
        ("local_rule_bm25_top", "C_decomposed"),
        ("local_rule_bm25_top", "policy_full_mxbai100"),
    ]
    for a, b in pairs:
        if a in per_query_avg and b in per_query_avg:
            comps[f"{a}_minus_{b}"] = stratified_bootstrap(
                paired_by_dataset(a, b), draws=4000, seed=SEED
            )
    tables["bootstrap"] = comps
    return tables


def to_jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="debug: first N queries per dataset")
    ap.add_argument("--rerankers", default="bge,qwen")
    ap.add_argument(
        "--cache-dir", type=Path,
        default=Path(os.environ.get("RETECO_CACHE_DIR", str(ROOT / ".cache" / "utility"))),
    )
    ap.add_argument("--reuse-cache", action="store_true")
    ap.add_argument("--out", type=Path, default=ROOT / "results/analysis/utility_hypotheses_20261215.json.gz")
    args = ap.parse_args()

    primary = all_primary()
    rrs = tuple(x.strip() for x in args.rerankers.split(",") if x.strip())
    bundles, results = {}, {}
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    for rr in rrs:
        cpath = args.cache_dir / f"bundle_{rr}_{args.limit}.pkl"
        if args.reuse_cache and cpath.exists():
            with open(cpath, "rb") as f:
                bundle = pickle.load(f)
        else:
            bundle = build_bundle(primary, rr, args.limit)
            with open(cpath, "wb") as f:
                pickle.dump(bundle, f)
        bundles[rr] = bundle
        results[rr] = analyze_reranker(primary, rr, bundle)
        print("analyzed", rr, "rows", sum(len(b["y_delta"]) for b in bundle["cells"].values()), flush=True)

    out = {
        "protocol": {
            "datasets": list(DATASETS),
            "rerankers": list(rrs),
            "K": K,
            "note": ("E7-E12 diagnostic offline hypotheses; qrel labels appear only in targets/oracles, never features. "
                     "V2 revision: e is excluded from the revealed known set so the reranked union never exceeds K."),
        },
        "feature_names": {
            "single": list(FEATURES),
            "context": CTX_NAMES,
            "partial": PARTIAL_NAMES,
        },
        "identity": {
            "max_abs_error": max(
                r["identity"]["max_abs_error"] for r in results.values()
            ),
            "v2_budget_over_queries": int(sum(
                b["cells"][ds]["v2_budget_over_queries"]
                for b in bundles.values() for ds in DATASETS
            )),
            "v2_known_contains_e": int(sum(
                b["cells"][ds]["v2_known_contains_e"]
                for b in bundles.values() for ds in DATASETS
            )),
            "v2_budget_max_union": int(max(
                int(b["cells"][ds]["v2_budget_union_sizes"].max())
                for b in bundles.values() for ds in DATASETS
            )),
        },
        "results": results,
        "macro": aggregate(results, bundles),
    }
    with gzip.open(args.out, "wt", encoding="utf-8") as f:
        json.dump(to_jsonable(out), f, ensure_ascii=False)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
