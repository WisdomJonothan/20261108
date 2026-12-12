"""K=30 fixed-reference calibration, trained on RETECO and tested on BRIGHT.

The candidate pool is the raw dense top 30. Dense scores are standardized with
the top-100 dense spread (free, already retrieved); BGE scores are standardized
within the 30 scored documents. A seven-feature logistic model is fit on all
RETECO TRAIN queries and applied, without BRIGHT fitting, to BRIGHT.
"""

import argparse
import gzip
import json
import unicodedata
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

import eval_candidate_width_p0 as p0

FEATURES = (
    "dense_z_ref", "bge_z30", "bge_margin10", "dense_margin10",
    "spread_ratio_ref", "z_diff_ref", "z_product_ref",
)


def feature_matrix(dense, tuned, dense_ref):
    dense = np.asarray(dense, dtype=np.float64)
    tuned = np.asarray(tuned, dtype=np.float64)
    dense_ref = np.asarray(dense_ref, dtype=np.float64)
    n = len(dense)
    dz = p0.z(dense_ref)[:n]
    bz = p0.z(tuned)
    d10 = np.sort(dense)[-min(10, n)]
    b10 = np.sort(tuned)[-min(10, n)]
    ratio = float(np.log((float(dense_ref.std()) + 1e-9) / (float(tuned.std()) + 1e-9)))
    return np.column_stack([
        dz, bz, tuned - b10, dense - d10,
        np.full(n, ratio), dz - bz, dz * bz,
    ])


def top10(order, docs):
    return [docs[i] for i in order[:10]]


def ndcg(top, gold):
    return p0.ndcg(top, gold)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=Path("D:/RETECO/data/track1_tempo"))
    ap.add_argument("--crossfit", type=Path, default=Path("D:/RETECO/experiments/native-crossfit-20261203"))
    ap.add_argument("--baseline", type=Path, default=Path("results/analysis/deep_cutoff_bge_base_20261213.json.gz"))
    ap.add_argument("--bright", type=Path, default=Path("results/analysis"))
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    if args.output.exists():
        raise SystemExit(f"Use a fresh output path: {args.output}")

    ns = SimpleNamespace(archive=Path("results/analysis"), crossfit=args.crossfit, data=args.data,
                         baseline=args.baseline, strict_artifacts=True)
    banks = p0.build(ns)
    gold = {d: p0.load_qrels(args.data / d / "qrels_train.txt") for d in p0.DOMAINS}
    ret_rows = []
    for key in sorted(banks, key=lambda x: (p0.DOMAINS.index(x[0]), x[1])):
        b = banks[key]
        ret_rows.append(dict(b, gold=set(gold[b["domain"]][b["qid"]])))

    width_results = json.load(gzip.open(args.bright / "bright_bge_width_results_20261213.json.gz", "rt"))
    truth = {(r["domain"], unicodedata.normalize("NFC", r["qid"])): set(r["positive_ids"])
             for r in width_results["rows"]}
    collections = sorted({r["domain"] for r in width_results["rows"]})

    # Fit on all RETECO K=30 with the fixed dense reference.
    X, y = [], []
    for r in ret_rows:
        dense_ref = np.asarray(r["dense"][:100], dtype=np.float64)
        tuned = np.asarray(r["tuned"][:30], dtype=np.float64)
        X.append(feature_matrix(dense_ref[:30], tuned, dense_ref))
        y.append(np.asarray([1.0 if d in r["gold"] else 0.0 for d in r["docs"][:30]]))
    X = np.vstack(X); y = np.concatenate(y)
    scaler = StandardScaler().fit(X)
    lr = LogisticRegression(C=1.0, max_iter=3000, solver="lbfgs", n_jobs=4).fit(scaler.transform(X), y)
    print(f"[fixed-ref] fit {len(y)} rows, {int(y.sum())} positives", flush=True)

    rows = []
    for coll in collections:
        ret = json.load(gzip.open(args.bright / f"bright_full_pipeline_{coll}_retrieval_20261202.json.gz", "rt"))["rows"]
        tun = json.load(gzip.open(args.bright / f"bright_full_pipeline_{coll}_tuned_scores_20261202.json.gz", "rt"))["rows"]
        for r, s in zip(ret, tun):
            docs = r["docs"][:30]
            dense_ref = np.asarray(r["dense"]["frozen"][:100], dtype=np.float64)
            dense = dense_ref[:30]
            tuned = np.asarray([d["score"] for d in s["documents"][:30]], dtype=np.float64)
            gold = truth[(r["domain"], unicodedata.normalize("NFC", r["qid"]))]
            ref_scores = p0.z(dense_ref)[:30] + p0.z(tuned)
            lr_scores = lr.predict_proba(scaler.transform(feature_matrix(dense, tuned, dense_ref)))[:, 1]
            rows.append(dict(
                domain=r["domain"], qid=r["qid"],
                fusion30=ndcg(top10(p0.rank_fusion(dense, tuned), docs), gold),
                fixed_ref=ndcg(top10(np.argsort(-ref_scores, kind="stable"), docs), gold),
                logreg=ndcg(top10(np.lexsort((tuned, -lr_scores)), docs), gold),
            ))

    domains = sorted({r["domain"] for r in rows})
    def macro(key):
        return float(np.mean([np.mean([r[key] for r in rows if r["domain"] == d]) for d in domains]))
    result = {k: macro(k) for k in ("fusion30", "fixed_ref", "logreg")}
    payload = dict(meta=dict(features=list(FEATURES), fit="all RETECO K=30, fixed dense ref 100, 30 BGE scores",
                             test="BRIGHT frozen top-30, no BRIGHT fitting"),
                   domain_macro=result, rows=rows)
    p0.save(args.output, payload)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
