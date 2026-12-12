"""P1: depth-aware relevance calibration on frozen RETECO TRAIN banks.

Pointwise logistic regression and LightGBM LambdaRank use only inference-time
features (dense score/rank, BGE score/rank, score margins, score spreads, input
length).  Models are cross-fitted by the existing shared-evidence fold split:
train on two folds, predict the held fold.  No dev or test query is read.

The BGE scores themselves are out-of-fold, but an inner retraining of BGE for
each calibration fold is not performed.  Treat these numbers as development
evidence, not as the final nested-CV result; the same caveat applies to the
fixed-weight analysis in eval_candidate_width_p0.py.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

import eval_candidate_width_p0 as p0

try:
    import lightgbm as lgb
except ImportError:  # pragma: no cover
    lgb = None

FEATURES = (
    "dense_z", "bge_z", "dense_rank", "bge_rank", "rank_diff",
    "dense_pct", "bge_pct", "bge_margin10", "dense_margin10",
    "spread_ratio", "log_tokens", "model_inputs", "bge_top10", "dense_top10",
    "z_product", "z_diff",
)


def features_for(row, width):
    dense = np.asarray(row["dense"][:width], dtype=np.float64)
    tuned = np.asarray(row["tuned"][:width], dtype=np.float64)
    n = len(dense)
    dr = np.empty(n, dtype=np.float64)
    br = np.empty(n, dtype=np.float64)
    dr[np.argsort(-dense, kind="stable")] = np.arange(1, n + 1)
    br[np.argsort(-tuned, kind="stable")] = np.arange(1, n + 1)
    dz, bz = p0.z(dense), p0.z(tuned)
    d10 = np.sort(dense)[-min(10, n)]
    b10 = np.sort(tuned)[-min(10, n)]
    spread = math_log_ratio(tuned.std(), dense.std())
    tokens = np.log1p(np.asarray(row["input_tokens"][:width], dtype=np.float64))
    inputs = np.asarray(row["model_inputs"][:width], dtype=np.float64)
    x = np.column_stack([
        dz, bz, dr, br, br - dr, dr / n, br / n,
        tuned - b10, dense - d10, np.full(n, spread), tokens, inputs,
        (br <= 10).astype(np.float64), (dr <= 10).astype(np.float64),
        dz * bz, dz - bz,
    ])
    return x


def math_log_ratio(a, b):
    return float(np.log((float(a) + 1e-9) / (float(b) + 1e-9)))


def top_ten(order, docs):
    return [docs[i] for i in order[:10]]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--archive", type=Path, default=Path("results/analysis"))
    ap.add_argument("--crossfit", type=Path, default=Path("D:/RETECO/experiments/native-crossfit-20261203"))
    ap.add_argument("--data", type=Path, default=Path("D:/RETECO/data/track1_tempo"))
    ap.add_argument("--baseline", type=Path, default=Path("results/analysis/deep_cutoff_bge_base_20261213.json.gz"))
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--widths", default="30,50,100")
    args = ap.parse_args()
    if args.output.exists():
        raise SystemExit(f"Use a fresh output path: {args.output}")
    if lgb is None:
        raise SystemExit("lightgbm is required")
    widths = [int(x) for x in args.widths.split(",")]

    ns = SimpleNamespace(archive=args.archive, crossfit=args.crossfit, data=args.data,
                         baseline=args.baseline, strict_artifacts=True)
    banks = p0.build(ns)
    gold = {d: p0.load_qrels(args.data / d / "qrels_train.txt") for d in p0.DOMAINS}
    rows = []
    for key in sorted(banks, key=lambda x: (p0.DOMAINS.index(x[0]), x[1])):
        b = banks[key]
        rows.append(dict(b, gold=set(gold[b["domain"]][b["qid"]])))
    print(f"[cal] {len(rows)} queries, widths={widths}", flush=True)

    from analyze_bright_boundary_transfer import paired_intervals

    methods = ("logreg", "lambdarank")
    all_metrics = {}
    all_rows = []
    importances = {m: np.zeros(len(FEATURES)) for m in methods}
    coefs = []
    for width in widths:
        print(f"[cal] width {width}: building features", flush=True)
        xs, ys, qids = {}, {}, {}
        for qi, r in enumerate(rows):
            xs[qi] = features_for(r, width)
            ys[qi] = np.asarray([1.0 if d in r["gold"] else 0.0 for d in r["docs"][:width]])
            qids[qi] = (r["domain"], r["qid"])

        pred = {m: {} for m in methods}
        fold_info = {}
        for fold in range(3):
            train_q = [qi for qi, r in enumerate(rows) if r["fold"] != fold]
            test_q = [qi for qi, r in enumerate(rows) if r["fold"] == fold]
            X_train = np.vstack([xs[qi] for qi in train_q])
            y_train = np.concatenate([ys[qi] for qi in train_q])
            group = [len(ys[qi]) for qi in train_q]
            mu = X_train.mean(axis=0)
            sd = X_train.std(axis=0)
            sd[sd <= 1e-12] = 1.0
            Z_train = (X_train - mu) / sd

            lr = LogisticRegression(C=1.0, max_iter=3000, solver="lbfgs", n_jobs=4)
            lr.fit(Z_train, y_train)
            coefs.append(dict(fold=fold, coef=dict(zip(FEATURES, lr.coef_[0].tolist()))))
            for qi in test_q:
                z = (xs[qi] - mu) / sd
                pred["logreg"][qi] = lr.predict_proba(z)[:, 1]

            ranker = lgb.LGBMRanker(
                objective="lambdarank", n_estimators=300, learning_rate=0.05,
                num_leaves=31, min_child_samples=50, subsample=0.8,
                colsample_bytree=0.8, reg_lambda=1.0, random_state=20261213,
                label_gain=[0, 1], ndcg_eval_at=[10], n_jobs=4, verbose=-1,
            )
            ranker.fit(Z_train, y_train, group=group)
            imports = np.asarray(ranker.feature_importances_, dtype=np.float64)
            importances["lambdarank"] += imports
            for qi in test_q:
                z = (xs[qi] - mu) / sd
                pred["lambdarank"][qi] = ranker.predict(z)
            fold_info[str(fold)] = dict(
                train_queries=len(train_q), test_queries=len(test_q),
                train_rows=len(y_train), positives=int(y_train.sum()),
                feature_importance=dict(zip(FEATURES, imports.tolist())),
            )
            print(f"[cal] width {width} fold {fold}: train {len(train_q)} test {len(test_q)}", flush=True)

        rec = dict(width=width, methods={}, predictions={})
        for qi, r in enumerate(rows):
            base_order = p0.rank_fusion(r["dense"][:width], r["tuned"][:width])
            base_top = top_ten(base_order, r["docs"][:width])
            cell = dict(domain=r["domain"], qid=r["qid"], component=r["component"],
                        fusion_ndcg=p0.ndcg(base_top, r["gold"]), predictions={})
            for m in methods:
                scores = pred[m][qi]
                order = np.lexsort((r["tuned"][:width], -scores))
                top = top_ten(order, r["docs"][:width])
                cell["predictions"][m] = dict(
                    ndcg=p0.ndcg(top, r["gold"]), top10=top,
                    score=float(scores[np.argmax(scores)]),
                )
            rec["methods"][f"{r['domain']}/{r['qid']}"] = cell
            all_rows.append(dict(width=width, domain=r["domain"], qid=r["qid"],
                                 component=r["component"], fold=r["fold"],
                                 fusion=cell["fusion_ndcg"],
                                 logreg=cell["predictions"]["logreg"]["ndcg"],
                                 lambdarank=cell["predictions"]["lambdarank"]["ndcg"]))
        # Paired bootstrap against equal-z fusion at the same width.  Build the
        # record list locally: all_rows carries every width and cannot supply
        # the per-width group index used by paired_intervals.
        this_rows = [r for r in all_rows if r["width"] == width]
        this_recs = [dict(domain=r["domain"], component=r["component"]) for r in this_rows]
        this_groups = [np.array([i for i, r in enumerate(this_rows) if r["domain"] == d])
                       for d in p0.DOMAINS]
        this_components = [r["component"] for r in this_rows]
        keys = [f"{r['domain']}/{r['qid']}" for r in this_rows]
        for m in methods:
            diffs = np.asarray([rec["methods"][k]["predictions"][m]["ndcg"]
                                - rec["methods"][k]["fusion_ndcg"] for k in keys])[:, None]
            rec["paired"] = rec.get("paired", {})
            rec["paired"][m] = paired_intervals(
                this_recs, this_groups, diffs, p0.DOMAINS, ["delta"], this_components)
        all_metrics[str(width)] = rec
        this = [x for x in all_rows if x["width"] == width]
        print(f"[cal] width {width} domain-macro: "
              f"fusion={p0.macro(this, 'fusion'):.6f} "
              f"logreg={p0.macro(this, 'logreg'):.6f} "
              f"lambdarank={p0.macro(this, 'lambdarank'):.6f}",
              flush=True)

    payload = dict(
        meta=dict(questions=len(rows), widths=widths, features=list(FEATURES),
                  caveat=("Cross-fitted by existing folds, but BGE scores were not retrained inside each "
                          "calibration fold. These are development numbers; final claims need a fully "
                          "nested training/calibration/test protocol. Unjudged documents are treated as "
                          "non-relevant labels, not confirmed negatives.")),
        metrics=all_metrics,
        domain_macro={str(w): {m: p0.macro([r for r in all_rows if r["width"] == w], m)
                               for m in ("fusion", "logreg", "lambdarank")}
                      for w in widths},
        feature_importance={m: dict(zip(FEATURES, (v / max(1, len(widths) * 3)).tolist()))
                            for m, v in importances.items()},
        logreg_coefficients=coefs,
        rows=all_rows,
    )
    p0.save(args.output, payload)
    print(json.dumps(dict(output=str(args.output), domain_macro=payload["domain_macro"]), indent=2))


if __name__ == "__main__":
    main()
