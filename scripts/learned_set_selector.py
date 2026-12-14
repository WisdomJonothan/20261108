#!/usr/bin/env python3
"""Set-level marginal-utility selector with LightGBM LambdaRank.

The selector sees only first-stage information available before reranking:
mxbai rank/score, E5 rank, BM25 rank, their rank gaps and standard three-way
RRF score.  It never sees BGE or Qwen scores.

Two label variants are trained:
  relevance    binary qrel relevance (the earlier negative baseline)
  utility      offline set-exchange marginal value.  Starting from the frozen
               RRF K25 set C and a fixed sample of 12 alternative documents
               J outside C, define the swap delta D(i,j) = M(C - {i} + {j})
               - M(C).  The label of i in C is mean_j D(i,j); the label of j
               in J is mean_i D(i,j).  M is nDCG@10 of equal-z dense+reranker
               fusion with E5 support, using fixed mxbai-top100 calibration
               statistics so the label measures candidate membership rather
               than a changing pool scale.  Utility is averaged over the
               available rerankers; it is a label only and never a selection
               feature.

Primary datasets use leave-one-dataset-out training; external collections use
the model trained on all three primary datasets.  The selected top-K documents
are then reranked with the cached BGE/Qwen scores and evaluated with the same
pool fusion as the earlier fixed-budget experiments.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from depth_analysis_common import dcg, ndcg10  # noqa: E402
from selection_calibration import (  # noqa: E402
    DATASETS,
    all_primary,
    audit_primary_reports,
    external_dataset,
)
from selection_common import (  # noqa: E402
    bootstrap,
    e5_term,
    global_selection,
    triple_rrf_scores,
)

FEATURES = (
    "mxbai_rank",
    "mxbai_z",
    "mxbai_percentile",
    "e5_rank",
    "e5_inv",
    "bm25_rank",
    "bm25_inv",
    "rrf",
    "rank_gap_e5",
    "rank_gap_bm25",
    "support_count",
    "in_e5_10",
    "in_e5_30",
    "in_bm_10",
    "in_bm_30",
    "e5_support_20",
    "bm25_support_20",
    "head_indicator",
    "boundary_distance",
    "log_mxbai_rank",
    "query_dense_std",
    "query_missing_e5",
    "query_missing_bm25",
)


def one_doc_features(qrow, dense, e5rank, bmrank, rrf, dense_std, miss_e5, miss_bm):
    docs = qrow["docs"]
    n = len(docs)
    e5_present = sum(1 for d in docs if d in e5rank)
    bm_present = sum(1 for d in docs if d in bmrank)
    rows = []
    for i, d in enumerate(docs):
        er = e5rank.get(d, 101)
        br = bmrank.get(d, 101)
        r = i + 1
        support = (1 if r <= 100 else 0) + (1 if er <= 100 else 0) + (1 if br <= 100 else 0)
        rows.append([
            r,
            dense[i],
            (n - r) / max(n - 1, 1),
            float(er),
            1.0 / (60.0 + er) if er <= 100 else 0.0,
            float(br),
            1.0 / (60.0 + br) if br <= 100 else 0.0,
            float(rrf[i]),
            abs(er - r) / 100.0,
            abs(br - r) / 100.0,
            support,
            1.0 if er <= 10 else 0.0,
            1.0 if er <= 30 else 0.0,
            1.0 if br <= 10 else 0.0,
            1.0 if br <= 30 else 0.0,
            20.0 / (19.0 + er) if er <= 100 else 0.0,
            20.0 / (19.0 + br) if br <= 100 else 0.0,
            1.0 if r <= 30 else 0.0,
            (r - 25) / 75.0,
            np.log1p(r),
            dense_std,
            1.0 - e5_present / max(n, 1),
            1.0 - bm_present / max(n, 1),
        ])
    return np.asarray(rows, dtype=np.float32)


def feature_frame(qrow):
    docs = qrow["docs"]
    dense = np.asarray(qrow["dense"], dtype=float)
    z = (dense - dense.mean()) / (dense.std() or 1.0)
    fake = dict(qrow)
    fake["dense"] = z.tolist()
    rrf = triple_rrf_scores(docs, qrow["e5rank"], qrow["bmrank"])
    return one_doc_features(
        qrow, np.asarray(fake["dense"], float), qrow["e5rank"], qrow["bmrank"],
        rrf, float(dense.std()), 0.0, 0.0,
    )


def pool_metric(qrow, indices):
    docs = qrow["docs"]
    dense = np.asarray(qrow["dense"], float)
    rerank = np.asarray(qrow["rerank"], float)
    sel = np.asarray(list(indices), dtype=int)
    if len(sel) == 0:
        return 0.0
    md = dense[sel].mean(); sd = dense[sel].std()
    mr = rerank[sel].mean(); sr = rerank[sel].std()
    fused = (dense[sel] - md) / (sd or 1.0) + (rerank[sel] - mr) / (sr or 1.0)
    fused = fused + e5_term([docs[i] for i in sel], qrow["e5rank"])
    order = np.argsort(-fused, kind="stable")[:10]
    return ndcg10([docs[sel[i]] for i in order], qrow["rel"])


def fixed_pool_metric(qrow, indices):
    """Set metric with calibration statistics fixed to the mxbai top-100.

    Exchange labels must measure candidate membership, not a changing
    within-pool z-score; fixing the mean/sd over all 100 candidates mirrors
    the candidate/scale separation used in the earlier decomposition.
    """
    docs = qrow["docs"]
    dense = np.asarray(qrow["dense"], float)
    rerank = np.asarray(qrow["rerank"], float)
    sel = np.asarray(list(indices), dtype=int)
    if len(sel) == 0:
        return 0.0
    all_idx = np.arange(len(docs))
    md, sd = float(dense[all_idx].mean()), float(dense[all_idx].std(ddof=0))
    mr, sr = float(rerank[all_idx].mean()), float(rerank[all_idx].std(ddof=0))
    fused = (dense[sel] - md) / (sd or 1.0) + (rerank[sel] - mr) / (sr or 1.0)
    fused = fused + e5_term([docs[i] for i in sel], qrow["e5rank"])
    order = np.argsort(-fused, kind="stable")[:10]
    return ndcg10([docs[sel[i]] for i in order], qrow["rel"])


def marginal_labels(qrow, k=25):
    """Full k x (100-k) exchange marginal labels, with the correct sign.

    For inside document i, ``-mean_j delta(i,j)`` is its *retention value*:
    replacing an important document lowers nDCG, so the sign flip makes a
    positive label mean "this document should be kept".  For outside document
    j, ``mean_i delta(i,j)`` is its exchange value.  All outside documents are
    labelled; no unevaluated document gets a neutral pseudo-label.

    The metric M is the fixed top-100 calibrated equal-z dense+reranker fusion
    with E5 support, so the label measures candidate membership rather than a
    changing within-pool scale.  Each row's ideal DCG is fixed by the query's
    full qrels, exactly as in ndcg10().
    """
    docs = qrow["docs"]
    base = list(global_selection(docs, qrow["e5rank"], qrow["bmrank"], k))
    base = np.asarray(base, dtype=int)
    base_set = set(base.tolist())
    outside = np.asarray([i for i in range(len(docs)) if i not in base_set], dtype=int)
    labels = np.zeros(len(docs), dtype=np.float32)
    if len(base) == 0 or len(outside) == 0:
        return labels
    dense = np.asarray(qrow["dense"], float)
    rerank = np.asarray(qrow["rerank"], float)
    all_idx = np.arange(len(docs))
    md, sd = float(dense.mean()), float(dense.std(ddof=0))
    mr, sr = float(rerank.mean()), float(rerank.std(ddof=0))
    fused = ((dense - md) / (sd or 1.0)) + ((rerank - mr) / (sr or 1.0))
    fused = fused + e5_term(docs, qrow["e5rank"])
    rel = qrow["rel"]
    rel_vec = np.asarray([float(rel.get(d, 0)) for d in docs], dtype=float)
    discounts = 1.0 / np.log2(2.0 + np.arange(10, dtype=float))
    ideal = sorted((float(v) for v in rel.values()), reverse=True)[:10]
    denom = float(dcg(ideal)) if ideal else 0.0
    base_rel = rel_vec[base]
    out_rel = rel_vec[outside]
    base_scores = fused[base]
    base_order = np.argsort(-base_scores, kind="stable")[:10]
    base_dcg = float(np.sum(base_rel[base_order] * discounts[:len(base_order)]))
    base_metric = base_dcg / denom if denom else 0.0
    # Vectorised over all outside alternatives for each inside position.
    deltas = np.empty((len(base), len(outside)), dtype=float)
    m = len(outside)
    for ii in range(len(base)):
        mat = np.tile(base_scores, (m, 1))
        mat[:, ii] = fused[outside]
        cols = np.argsort(-mat, axis=1, kind="stable")[:, :10]
        gains = np.where(cols == ii, out_rel[:, None], base_rel[cols])
        dcg_vals = np.sum(gains * discounts[:cols.shape[1]], axis=1)
        metrics = dcg_vals / denom if denom else np.zeros(m)
        deltas[ii, :] = metrics - base_metric
    inside_sum = -deltas.mean(axis=1)
    outside_sum = deltas.mean(axis=0)
    labels[base] = inside_sum
    labels[outside] = outside_sum
    return labels


def grade_from_utility(u):
    # LightGBM lambdarank needs integer relevance labels.  Preserve the sign
    # and use a small upper grade for clearly beneficial swaps.
    return np.where(u > 1e-9, 2, np.where(u < -1e-9, 0, 1)).astype(np.int32)


def gather_primary(datasets):
    """Return per-dataset query rows with per-reranker utility labels.

    Features never contain BGE/Qwen scores.  Utility labels are computed
    separately for BGE and Qwen with their own full 25x75 exchange grid; the
    earlier averaged label and 25x12 subsample are intentionally not used.
    """
    grouped = {}
    for key, entry in datasets.items():
        name, rr = key.split("::")
        grouped.setdefault(name, {})[rr] = entry
    data = {}
    for ds, rr_entries in grouped.items():
        base_entry = rr_entries["bge"]
        qrows = {}
        for q, qrow in base_entry["queries"].items():
            if q not in rr_entries.get("qwen", {}).get("queries", {}):
                continue
            qwen_row = rr_entries["qwen"]["queries"][q]
            # Features use first-stage signals only (no rerank score).
            item = {
                "base": qrow,
                "rerank_qwen": qwen_row["rerank"],
                "X": feature_frame(qrow),
                "rel": qrow["rel"],
            }
            b = dict(qrow)
            b["rerank"] = qrow["rerank"]
            qq = dict(qrow)
            qq["rerank"] = qwen_row["rerank"]
            item["utility_bge"] = marginal_labels(b, 25)
            item["utility_qwen"] = marginal_labels(qq, 25)
            item["relevance"] = np.asarray(
                [1.0 if qrow["rel"].get(d, 0) > 0 else 0.0 for d in qrow["docs"]],
                dtype=np.float32,
            )
            item["ids"] = qrow["docs"]
            qrows[q] = item
        data[ds] = qrows
        print(f"labels {ds}: {len(qrows)} queries (full 25x75 per reranker)", flush=True)
    return data


def frame_from_queries(qrows, label_field, folds, reranker_key="bge"):
    Xs, ys, gs, qids = [], [], [], []
    ykey = "utility_" + reranker_key
    for q in sorted(qrows):
        item = qrows[q]
        if not folds(q):
            continue
        X = item["X"]
        if label_field == "utility":
            y = grade_from_utility(item[ykey])
        else:
            y = item["relevance"].astype(np.int32)
        Xs.append(X); ys.append(y); gs.append(len(y)); qids.append(q)
    return np.vstack(Xs), np.concatenate(ys), gs, qids


def train_model(X, y, groups, seed=20261214):
    if len(y) == 0:
        return None
    # Ensure at least two label values in a group for ranking; if degenerate,
    # fall back to binary labels.
    if len(np.unique(y)) < 2:
        y = np.where(y > 0, 1, 0).astype(np.int32)
    model = lgb.LGBMRanker(
        objective="lambdarank",
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=15,
        min_child_samples=20,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=seed,
        n_jobs=4,
        verbose=-1,
    )
    model.fit(X, y, group=groups)
    return model


def evaluate_selector(qrows, model, rr_key, k=25):
    vals = []
    for q in sorted(qrows):
        item = qrows[q]
        base = item["base"]
        if rr_key == "qwen":
            row = dict(base); row["rerank"] = item["rerank_qwen"]
        else:
            row = base
        pred = model.predict(item["X"]) if model is not None else item["X"][:, 0] * -1
        selected = np.argsort(-pred, kind="stable")[:k]
        vals.append(pool_metric(row, selected))
    return np.asarray(vals, float)


def rrf_baseline(qrows, rr_key, k):
    vals = []
    for q in sorted(qrows):
        item = qrows[q]; base = item["base"]
        row = dict(base)
        if rr_key == "qwen":
            row["rerank"] = item["rerank_qwen"]
        selected = global_selection(base["docs"], base["e5rank"], base["bmrank"], k)
        vals.append(pool_metric(row, selected))
    return np.asarray(vals, float)


def make_external_data(extra_name, path, reranker="bge"):
    entries = external_dataset(extra_name, path, reranker)
    key = next(iter(entries))
    entry = entries[key]
    out = {}
    for q, qrow in entry["queries"].items():
        item = {
            "base": qrow,
            "rerank_qwen": qrow["rerank"],
            "X": feature_frame(qrow),
            "rel": qrow["rel"],
        }
        item["utility_bge"] = marginal_labels(qrow, 25)
        item["utility_qwen"] = item["utility_bge"]
        item["relevance"] = np.asarray(
            [1.0 if qrow["rel"].get(d, 0) > 0 else 0.0 for d in qrow["docs"]],
            dtype=np.float32,
        )
        item["ids"] = qrow["docs"]
        out[q] = item
    return {extra_name: out}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--extra-name")
    ap.add_argument("--extra-mxbai-report", type=Path)
    ap.add_argument("--only-extra", action="store_true")
    args = ap.parse_args()
    datasets = all_primary()
    report_audit = audit_primary_reports()
    data = gather_primary(datasets)
    rows = []
    models_report = {}
    datasets_for_eval = list(data)
    if args.only_extra:
        datasets_for_eval = []
    for ds in datasets_for_eval:
        for rr in ("bge", "qwen"):
            for label_field in ("relevance", "utility"):
                if label_field == "relevance":
                    fdep = lambda q, name=ds: True
                    # build training rows from all datasets except held-out
                    Xs, ys, gs = [], [], []
                    for train_ds, qrowmap in data.items():
                        if train_ds == ds:
                            continue
                        X, y, g, _ = frame_from_queries(qrowmap, "relevance", lambda q: True)
                        Xs.append(X); ys.append(y); gs.extend(g)
                    X = np.vstack(Xs); y = np.concatenate(ys)
                else:
                    Xs, ys, gs = [], [], []
                    for train_ds, qrowmap in data.items():
                        if train_ds == ds:
                            continue
                        X, y, g, _ = frame_from_queries(
                            qrowmap, "utility", lambda q: True, reranker_key=rr
                        )
                        Xs.append(X); ys.append(y); gs.extend(g)
                    X = np.vstack(Xs); y = np.concatenate(ys)
                model = train_model(X, y, gs)
                vals = evaluate_selector(data[ds], model, rr, 25)
                vals40 = evaluate_selector(data[ds], model, rr, 40)
                rrf25 = rrf_baseline(data[ds], rr, 25)
                rrf40 = rrf_baseline(data[ds], rr, 40)
                key = f"{ds}|{rr}|{label_field}"
                rows.append({"dataset": ds, "reranker": rr, "label": label_field,
                             "mean_selected_k25": float(vals.mean()),
                             "mean_selected_k40": float(vals40.mean()),
                             "mean_rrf_k25": float(rrf25.mean()),
                             "mean_rrf_k40": float(rrf40.mean())})
                rows.append({"dataset": ds, "reranker": rr, "label": label_field,
                             "kind": "paired", "k": "k25", "versus": "rrf_k25",
                             "values": [float(x) for x in (vals - rrf25)]})
                rows.append({"dataset": ds, "reranker": rr, "label": label_field,
                             "kind": "paired", "k": "k40", "versus": "rrf_k40",
                             "values": [float(x) for x in (vals40 - rrf40)]})
    # external evaluation uses model trained on all primary datasets
    if args.extra_name:
        ext = make_external_data(args.extra_name, args.extra_mxbai_report, "bge")
        qmap = ext[args.extra_name]
        for label_field in ("relevance", "utility"):
            Xs, ys, gs = [], [], []
            for ds, qrowmap in data.items():
                X, y, g, _ = frame_from_queries(
                    qrowmap, label_field, lambda q: True, reranker_key="bge"
                )
                Xs.append(X); ys.append(y); gs.extend(g)
            model = train_model(np.vstack(Xs), np.concatenate(ys), gs)
            vals = evaluate_selector(qmap, model, "bge", 25)
            vals40 = evaluate_selector(qmap, model, "bge", 40)
            rrf25 = rrf_baseline(qmap, "bge", 25)
            rrf40 = rrf_baseline(qmap, "bge", 40)
            rows.append({"dataset": args.extra_name, "reranker": "bge", "label": label_field,
                         "kind": "summary", "mean_selected_k25": float(vals.mean()),
                         "mean_selected_k40": float(vals40.mean()),
                         "mean_rrf_k25": float(rrf25.mean()), "mean_rrf_k40": float(rrf40.mean())})
            rows.append({"dataset": args.extra_name, "reranker": "bge", "label": label_field,
                         "kind": "paired", "k": "k25", "versus": "rrf_k25",
                         "values": [float(x) for x in (vals - rrf25)]})
            rows.append({"dataset": args.extra_name, "reranker": "bge", "label": label_field,
                         "kind": "paired", "k": "k40", "versus": "rrf_k40",
                         "values": [float(x) for x in (vals40 - rrf40)]})
    # collect summaries and CIs
    summaries = {}; comparisons = {}
    for r in rows:
        if r.get("kind") == "paired":
            key = f"{r['dataset']}|{r['reranker']}|{r['label']}|{r['k']}"
            comparisons[key] = bootstrap(r["values"], draws=4000)
        elif "kind" not in r or r.get("kind") == "summary":
            key = f"{r['dataset']}|{r['reranker']}|{r['label']}"
            summaries[key] = {k: v for k, v in r.items() if k not in ("kind",)}
    out = {
        "protocol": (
            "LightGBM LambdaRank selector; first-stage features only; "
            "leave-one-dataset-out primary; external trained on all primary; "
            "utility labels are full 25x75 exchanges per reranker with "
            "retention value -mean_j delta(i,j) for inside docs"
        ),
        "features": list(FEATURES),
        "label_variants": ["relevance", "utility"],
        "exchange_grid": {"inside": 25, "outside": 75, "pairs_per_query_per_reranker": 1875},
        "utility_label_sign": "inside=-mean(delta); outside=mean(delta)",
        "reranker_audit": report_audit,
        "summaries": summaries,
        "comparisons_vs_rrf": comparisons,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({"summaries": summaries, "comparisons": comparisons}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
