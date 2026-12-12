"""Cross candidate width with the pool used to standardize fusion scores."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from conditional_residual_retrieval import file_sha, load, save
from cross_source_rank_roles import key
from eval_deep_cutoff_bge import indexed
from score_query_fusion_ce import digest


def scale_features(dense, ce):
    visible = ce[:30]
    ce_spread = max(visible.std(), 1e-6)
    dense_spread = max(dense[:30].std(), 1e-6)
    return [np.log(ce_spread), (visible[:10].mean()-visible[-10:].mean()) / ce_spread,
            np.log(max(dense.std(), 1e-6) / dense_spread),
            (max(visible) - np.median(visible)) / ce_spread]


def scale_target(ce):
    return np.log(max(ce.std(), 1e-6) / max(ce[:30].std(), 1e-6))


def fit_scale(x, y):
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return make_pipeline(StandardScaler(), Ridge(alpha=10.)).fit(x, y)


def estimated_ce_scales(rows, values):
    x = np.array([scale_features(*v) for v in values])
    y = np.array([scale_target(ce) for _, ce in values])
    by_fold = np.array([r["fold"] for r in rows])
    scales = {}
    for f in np.unique(by_fold):
        fitting = by_fold != f
        held = ~fitting
        if {r["component"] for r, use in zip(rows, fitting, strict=True) if use} & {
            r["component"] for r, use in zip(rows, held, strict=True) if use
        }:
            raise ValueError("A query-support component crosses folds")
        offset = float(np.median(y[fitting]))
        spans = np.quantile(y[fitting], [.02, .98])
        model = fit_scale(x[fitting], y[fitting])
        predictions = np.clip(model.predict(x[held]), *spans)
        for i, estimate in zip(np.flatnonzero(held), predictions, strict=True):
            scales[i] = (offset, estimate)
    return scales


def scaled_shortlist(docs, dense, ce, dense_width, ce_multiplier):
    weight_dense = max(dense[:dense_width].std(), 1e-6)
    weight_ce = max(ce[:30].std(), 1e-6) * ce_multiplier
    combined = dense[:30]/weight_dense + ce[:30]/weight_ce
    return [docs[i] for i in np.argsort(-combined, kind="stable")[:10]]


def reorder(documents, dense, ce, width, normalizer):
    fused = np.zeros(width)
    for scores in (dense, ce):
        reference = scores[:normalizer]
        scale = reference.std()
        if scale > 1e-12:
            fused += (scores[:width] - reference.mean()) / scale
    return [documents[i] for i in np.argsort(-fused, kind="stable")[:10]]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "archive", "crossfit", "output"):
        cli.add_argument("--"+name, type=Path, required=True)
    cli.add_argument("--predict-full-scales", action="store_true")
    args = cli.parse_args()
    if args.output.exists():
        cli.error("Use a fresh output path")
    start = perf_counter()
    baseline = load(args.baseline)
    if digest(baseline["rows"]) != baseline["sha256"] or len(baseline["rows"]) != 1211:
        raise ValueError("Original held-out shortlist records changed")
    banks = {}
    for fold, expected in baseline["folds"].items():
        ce_path = args.archive / f"native_crossfit_fold{fold}_tuned_scores_20261203.json.gz"
        dense_path = args.crossfit / f"fold{fold}" / "held-retrieval.json.gz"
        if file_sha(ce_path) != expected["archive"] or file_sha(dense_path) != expected["retrieval"]:
            raise ValueError("Reuse the exact frozen score banks")
        banks[fold] = [indexed(load(path)["rows"]) for path in (ce_path, dense_path)]
    ranked_inputs = []
    for row in baseline["rows"]:
        ce, dense = (bank[key(row)] for bank in banks[str(row["fold"])])
        docs = dense["docs"]
        if docs != ce["docs"] or docs[:30] != row["docs"]:
            raise ValueError("Inconsistent candidate lists")
        values = np.array(dense["dense"]), np.array([p["score"] for p in ce["documents"]])
        ranked_inputs.append((docs, values))
    scales = {}
    if args.predict_full_scales:
        scales = estimated_ce_scales(baseline["rows"], [values for _, values in ranked_inputs])
    rows = []
    for i, (row, (docs, values)) in enumerate(zip(baseline["rows"], ranked_inputs, strict=True)):
        for depth in (30, 100):
            if reorder(docs, *values, depth, depth) != row["ranks"][f"raw{depth}_fusion"]:
                raise ValueError("A standard fusion control failed to reconstruct")
        ranks = row["ranks"] | {
            "pool30_calibrate100_fusion": reorder(docs, *values, 30, 100),
            "pool100_calibrate30_fusion": reorder(docs, *values, 100, 30),
        }
        if args.predict_full_scales:
            offset, estimate = scales[i]
            ranks["pool30_dense100_ce30_fusion"] = scaled_shortlist(docs, *values, 100, 1.)
            ranks["pool30_dense100_ce_median_fusion"] = scaled_shortlist(docs, *values, 100, np.exp(offset))
            ranks["pool30_dense100_ce_predict_fusion"] = scaled_shortlist(docs, *values, 100, np.exp(estimate))
        rows.append({k: row[k] for k in ("domain", "qid", "fold", "component", "logical_inputs")} | dict(ranks=ranks))
    save(args.output, dict(rows=rows, sha256=digest(rows), judges=baseline["judges"],
                          baseline_sha256=file_sha(args.baseline), wall_seconds=perf_counter()-start))


if __name__ == "__main__":
    main()
