"""P1 follow-up: feature-group and global-weight controls on frozen RETECO TRAIN.

Three questions, all at K=30/50/100:
  1. Does one global fusion weight alpha beat equal-z fusion?
  2. Does a depth-only relevance model add anything over scores?
  3. Does a score-only model reproduce the all-feature calibration?

Cross-fitting uses the existing shared-evidence folds. The BGE logits are the
released out-of-fold scores, so this is development evidence, not a fully
nested final result. No dev/test query is read.
"""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

import eval_candidate_width_p0 as p0


GROUPS = {
    "score": (
        "dense_z", "bge_z", "bge_margin10", "dense_margin10",
        "spread_ratio", "z_diff", "z_product",
    ),
    "depth": (
        "dense_rank", "bge_rank", "rank_diff", "dense_pct", "bge_pct",
        "bge_top10", "dense_top10",
    ),
    "both": (
        "dense_z", "bge_z", "bge_rank", "rank_diff", "bge_pct",
        "bge_margin10", "dense_margin10", "spread_ratio", "bge_top10",
        "z_diff", "z_product",
    ),
}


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
    ratio = float(np.log((float(tuned.std()) + 1e-9) / (float(dense.std()) + 1e-9)))
    x = {
        "dense_z": dz, "bge_z": bz,
        "dense_rank": dr, "bge_rank": br, "rank_diff": br - dr,
        "dense_pct": dr / n, "bge_pct": br / n,
        "bge_margin10": tuned - b10, "dense_margin10": dense - d10,
        "spread_ratio": np.full(n, ratio),
        "bge_top10": (br <= 10).astype(np.float64),
        "dense_top10": (dr <= 10).astype(np.float64),
        "z_product": dz * bz, "z_diff": dz - bz,
    }
    return x


def top10_ndcg(scores, row, width):
    tuned = np.asarray(row["tuned"][:width], dtype=np.float64)
    order = np.lexsort((tuned, -np.asarray(scores, dtype=np.float64)))
    top = [row["docs"][i] for i in order[:10]]
    return p0.ndcg(top, row["gold"])


def macro(records, key, domains):
    vals = []
    for domain in domains:
        xs = [r[key] for r in records if r["domain"] == domain]
        vals.append(float(np.mean(xs)) if xs else 0.0)
    return float(np.mean(vals))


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
    widths = [int(x) for x in args.widths.split(",")]

    ns = SimpleNamespace(archive=args.archive, crossfit=args.crossfit, data=args.data,
                         baseline=args.baseline, strict_artifacts=True)
    banks = p0.build(ns)
    gold = {d: p0.load_qrels(args.data / d / "qrels_train.txt") for d in p0.DOMAINS}
    rows = []
    for key in sorted(banks, key=lambda x: (p0.DOMAINS.index(x[0]), x[1])):
        b = banks[key]
        rows.append(dict(b, gold=set(gold[b["domain"]][b["qid"]])))
    print(f"[variants] {len(rows)} queries, widths={widths}", flush=True)

    alphas = np.round(np.arange(0.40, 2.201, 0.05), 2)
    out = {"meta": {"questions": len(rows), "widths": widths, "alphas": alphas.tolist(),
                    "caveat": "Frozen OOF BGE scores; cross-fitted by query folds, not nested BGE retraining."},
           "domain_macro": {}, "per_fold_alpha": {}, "rows": []}

    for width in widths:
        print(f"[variants] width {width}: features", flush=True)
        feats = [features_for(r, width) for r in rows]
        y = {qi: np.asarray([1.0 if d in r["gold"] else 0.0 for d in r["docs"][:width]])
             for qi, r in enumerate(rows)}
        base = {}
        for qi, r in enumerate(rows):
            base[qi] = top10_ndcg(p0.z(np.asarray(r["dense"][:width]))
                                  + p0.z(np.asarray(r["tuned"][:width])), r, width)
        recs = {name: [] for name in ("fusion", "global_alpha", "logreg_score", "logreg_depth", "logreg_both")}
        fold_alpha = {}
        for qi, r in enumerate(rows):
            recs["fusion"].append(dict(domain=r["domain"], qid=r["qid"], component=r["component"],
                                       ndcg=base[qi]))
        for fold in range(3):
            train_q = [qi for qi, r in enumerate(rows) if r["fold"] != fold]
            test_q = [qi for qi, r in enumerate(rows) if r["fold"] == fold]
            # Global alpha: choose the best domain macro on the two training folds.
            best = None
            for alpha in alphas:
                vals = []
                for qi in train_q:
                    r = rows[qi]
                    nd = top10_ndcg(p0.z(np.asarray(r["dense"][:width]))
                                    + alpha * p0.z(np.asarray(r["tuned"][:width])), r, width)
                    vals.append(dict(domain=r["domain"], ndcg=nd))
                score = macro(vals, "ndcg", p0.DOMAINS)
                if best is None or score > best[0]:
                    best = (score, float(alpha))
            fold_alpha[str(fold)] = {"alpha": best[1], "train_macro": best[0]}
            for qi in test_q:
                r = rows[qi]
                recs["global_alpha"].append(dict(
                    domain=r["domain"], qid=r["qid"], component=r["component"],
                    ndcg=top10_ndcg(p0.z(np.asarray(r["dense"][:width]))
                                    + best[1] * p0.z(np.asarray(r["tuned"][:width])), r, width)))

            for group, names in GROUPS.items():
                X_train = np.vstack([np.column_stack([feats[qi][n] for n in names]) for qi in train_q])
                y_train = np.concatenate([y[qi] for qi in train_q])
                scaler = StandardScaler().fit(X_train)
                lr = LogisticRegression(C=1.0, max_iter=3000, solver="lbfgs", n_jobs=4)
                lr.fit(scaler.transform(X_train), y_train)
                key = f"logreg_{group}"
                for qi in test_q:
                    r = rows[qi]
                    z = scaler.transform(np.column_stack([feats[qi][n] for n in names]))
                    recs[key].append(dict(domain=r["domain"], qid=r["qid"], component=r["component"],
                                          ndcg=top10_ndcg(lr.predict_proba(z)[:, 1], r, width)))
            print(f"[variants] width {width} fold {fold}: alpha={best[1]:.2f}", flush=True)

        scores = {name: macro(recs[name], "ndcg", p0.DOMAINS) for name in recs}
        out["domain_macro"][str(width)] = scores
        out["per_fold_alpha"][str(width)] = fold_alpha
        for name, records in recs.items():
            for r in records:
                out["rows"].append(dict(width=width, method=name, **r))
        print(f"[variants] width {width}: " + " ".join(f"{k}={v:.6f}" for k, v in scores.items()), flush=True)

    p0.save(args.output, out)
    print(json.dumps(out["domain_macro"], indent=2))


if __name__ == "__main__":
    main()
