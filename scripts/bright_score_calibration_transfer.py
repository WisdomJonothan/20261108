"""External test: train score-shape calibration on RETECO TRAIN, evaluate BRIGHT.

The calibration model sees only dense/BGE scores and their within-query shape.
It is fit on all 1,211 RETECO TRAIN queries at each width and applied, without
any BRIGHT fitting, to the frozen BRIGHT mxbai + tuned-BGE scores. This is a
clean external test for the calibration model (the BGE checkpoint itself was
trained on RETECO, but never on BRIGHT labels).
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
    "dense_z", "bge_z", "bge_margin10", "dense_margin10",
    "spread_ratio", "z_diff", "z_product",
)


def feature_matrix(dense, tuned):
    dense = np.asarray(dense, dtype=np.float64)
    tuned = np.asarray(tuned, dtype=np.float64)
    n = len(dense)
    dz, bz = p0.z(dense), p0.z(tuned)
    d10 = np.sort(dense)[-min(10, n)]
    b10 = np.sort(tuned)[-min(10, n)]
    ratio = float(np.log((float(tuned.std()) + 1e-9) / (float(dense.std()) + 1e-9)))
    return np.column_stack([
        dz, bz, tuned - b10, dense - d10,
        np.full(n, ratio), dz - bz, dz * bz,
    ])


def top10(order, docs):
    return [docs[i] for i in order[:10]]


def ndcg(top, gold):
    return p0.ndcg(top, gold)


def macro(records, domains):
    vals = []
    for domain in domains:
        xs = [r["ndcg"] for r in records if r["domain"] == domain]
        vals.append(float(np.mean(xs)) if xs else 0.0)
    return float(np.mean(vals))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=Path("D:/RETECO/data/track1_tempo"))
    ap.add_argument("--crossfit", type=Path, default=Path("D:/RETECO/experiments/native-crossfit-20261203"))
    ap.add_argument("--baseline", type=Path, default=Path("results/analysis/deep_cutoff_bge_base_20261213.json.gz"))
    ap.add_argument("--bright", type=Path, default=Path("results/analysis"))
    ap.add_argument("--widths", default="30,100")
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    if args.output.exists():
        raise SystemExit(f"Use a fresh output path: {args.output}")
    widths = [int(x) for x in args.widths.split(",")]

    ns = SimpleNamespace(archive=Path("results/analysis"), crossfit=args.crossfit, data=args.data,
                         baseline=args.baseline, strict_artifacts=True)
    banks = p0.build(ns)
    gold = {d: p0.load_qrels(args.data / d / "qrels_train.txt") for d in p0.DOMAINS}
    ret_rows = []
    for key in sorted(banks, key=lambda x: (p0.DOMAINS.index(x[0]), x[1])):
        b = banks[key]
        ret_rows.append(dict(b, gold=set(gold[b["domain"]][b["qid"]])))

    # Gold and ordering for BRIGHT, from the verified width results.
    width_results = json.load(gzip.open(args.bright / "bright_bge_width_results_20261213.json.gz", "rt"))
    truth = {(r["domain"], unicodedata.normalize("NFC", r["qid"])): set(r["positive_ids"]) for r in width_results["rows"]}
    collections = sorted({r["domain"] for r in width_results["rows"]})
    print(f"[bright-x] {len(ret_rows)} RETECO rows, {len(truth)} BRIGHT queries, {collections}", flush=True)

    out = {"meta": {"features": list(FEATURES), "widths": widths,
                    "collections": collections,
                    "note": "Calibration fit on all RETECO TRAIN only; zero BRIGHT fitting."},
           "domain_macro": {}, "rows": []}

    for width in widths:
        X, y = [], []
        for r in ret_rows:
            dense = np.asarray(r["dense"][:width], dtype=np.float64)
            tuned = np.asarray(r["tuned"][:width], dtype=np.float64)
            X.append(feature_matrix(dense, tuned))
            y.append(np.asarray([1.0 if d in r["gold"] else 0.0 for d in r["docs"][:width]]))
        X = np.vstack(X); y = np.concatenate(y)
        scaler = StandardScaler().fit(X)
        lr = LogisticRegression(C=1.0, max_iter=3000, solver="lbfgs", n_jobs=4)
        lr.fit(scaler.transform(X), y)
        print(f"[bright-x] width {width}: fit {len(y)} rows, {int(y.sum())} positives", flush=True)

        per_query = []
        for coll in collections:
            ret = json.load(gzip.open(args.bright / f"bright_full_pipeline_{coll}_retrieval_20261202.json.gz", "rt"))["rows"]
            tun = json.load(gzip.open(args.bright / f"bright_full_pipeline_{coll}_tuned_scores_20261202.json.gz", "rt"))["rows"]
            for r, s in zip(ret, tun):
                # Frozen retrieval order is the first 100 docs; align scores by doc id.
                # The frozen pool is the first 100 entries of the retrieval order;
                # use positions because some BRIGHT doc ids differ only by encoding.
                docs = r["docs"][:width]
                dense = np.asarray(r["dense"]["frozen"][:width], dtype=np.float64)
                tuned = np.asarray([d["score"] for d in s["documents"][:width]], dtype=np.float64)
                key = (r["domain"], unicodedata.normalize("NFC", r["qid"]))
                if key not in truth:
                    raise SystemExit(f"missing truth {key}")
                gold = truth[key]
                fuse_order = p0.rank_fusion(dense, tuned)
                x = scaler.transform(feature_matrix(dense, tuned))
                lr_order = np.lexsort((tuned, -lr.predict_proba(x)[:, 1]))
                per_query.append(dict(
                    domain=r["domain"], qid=r["qid"],
                    fusion=ndcg(top10(fuse_order, docs), gold),
                    logreg=ndcg(top10(lr_order, docs), gold),
                ))
        out["domain_macro"][str(width)] = {
            "fusion": macro([dict(domain=r["domain"], ndcg=r["fusion"]) for r in per_query], collections),
            "logreg": macro([dict(domain=r["domain"], ndcg=r["logreg"]) for r in per_query], collections),
        }
        for r in per_query:
            out["rows"].append(dict(width=width, **r))
        print(f"[bright-x] width {width}: {out['domain_macro'][str(width)]}", flush=True)

    p0.save(args.output, out)
    print(json.dumps(out["domain_macro"], indent=2))


if __name__ == "__main__":
    main()
