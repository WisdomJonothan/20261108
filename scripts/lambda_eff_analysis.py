"""Effective fusion-weight diagnostic.

The RETECO fusion is ``z_d + lambda * z_b``.  Because the two z-score scales
change with candidate depth, the *effective* weight on the BGE component is

    lambda_eff(K) = lambda * sigma_d(K) / sigma_b(K)

This script measures the distribution of lambda_eff at K=30 and K=100, the
rank churn caused by holding lambda fixed while the pool grows, and the depth
gain obtained when lambda is chosen so lambda_eff is held constant.  It is a
mechanism diagnostic, not a new retrieval method.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import zipfile
from pathlib import Path

import numpy as np

from beir_metrics import ndcg_at_10


def boot(values, draws=4000, seed=17):
    values = np.asarray(values, dtype=float)
    if len(values) < 2:
        return None
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(draws, len(values)))
    m = values[idx].mean(axis=1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def z(v):
    v = np.asarray(v, dtype=float)
    s = v.std(ddof=0)
    return (v - v.mean()) / (s if s else 1.0)


def fused_rank(docs, source, bge, lam):
    f = z(source) + lam * z(bge)
    order = np.argsort(-f, kind="stable")
    return [docs[i] for i in order]


def fused_rank_raw(docs, source, bge, lam):
    f = np.asarray(source, dtype=float) + lam * np.asarray(bge, dtype=float)
    order = np.argsort(-f, kind="stable")
    return [docs[i] for i in order]


def load_qrels(dataset, zip_path, data):
    if dataset == "fiqa":
        path = data / "qrels" / "test.tsv"
        out = {}
        with open(path, encoding="utf-8") as fh:
            next(fh, None)
            for line in fh:
                q, d, g = line.rstrip("\n").split("\t")[:3]
                out.setdefault(str(q), {})[str(d)] = int(g)
        return out
    zf = zipfile.ZipFile(zip_path)
    out = {}
    for line in zf.read(f"{dataset}/qrels/test.tsv").decode("utf-8").splitlines()[1:]:
        if line.strip():
            q, d, g = line.split("\t")[:3]
            out.setdefault(str(q), {})[str(d)] = int(g)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--reports", nargs="+", required=True,
                    help="dataset=dense_report:bm25_report:zip_or_data")
    args = ap.parse_args()
    if args.out.exists():
        raise SystemExit("Use a fresh output")

    datasets = {}
    for spec in args.reports:
        head, _, tail = spec.partition("=")
        parts = tail.split(":", 2)
        if len(parts) != 3:
            raise SystemExit(f"bad report spec: {spec}")
        dense_path, bm25_path, source = parts
        datasets[head] = (Path(dense_path), Path(bm25_path), source)

    result = {"lambda": 1.0, "note": "lambda_eff=sigma_d/sigma_b at lambda=1; fixed-weight test uses the median K100 value", "datasets": {}}
    for name, (dpath, bpath, source) in datasets.items():
        d = json.load(gzip.open(dpath, "rt", encoding="utf-8"))
        rows = {str(r["qid"]): r for r in d["rows"]}
        qrels = load_qrels(name, Path(source), Path(source))
        per = []
        for qid, r in rows.items():
            docs = [str(x) for x in r["docs"][:100]]
            src = np.asarray(r["dense"][:100], dtype=float)
            bge = np.asarray(r["bge"][:100], dtype=float)
            vals = {"qid": qid}
            for K in (30, 100):
                sd = float(src[:K].std(ddof=0))
                sb = float(bge[:K].std(ddof=0))
                vals[f"sigma_d{K}"] = sd
                vals[f"sigma_b{K}"] = sb
                vals[f"lambda_eff{K}"] = sd / sb if sb else None
                vals[f"equalz{K}"] = ndcg_at_10(
                    fused_rank(docs[:K], src[:K], bge[:K], 1.0), qrels.get(qid, {})
                )
            # Under the deployed z-fusion the standardized weight is fixed at 1;
            # the raw-scale ratio only matters if one fuses raw scores.
            a = set(fused_rank(docs[:30], src[:30], bge[:30], 1.0)[:10])
            b = set(fused_rank(docs, src, bge, 1.0)[:10])
            vals["z_top10_changed"] = len(a - b) / 10.0
            vals["z_top10_jaccard"] = len(a & b) / len(a | b) if (a | b) else 1.0
            if vals["lambda_eff30"] and vals["lambda_eff100"]:
                vals["lambda_eff_change"] = vals["lambda_eff100"] / vals["lambda_eff30"] - 1.0
                ra = set(fused_rank_raw(docs, src, bge, vals["lambda_eff30"])[:10])
                rb = set(fused_rank_raw(docs, src, bge, vals["lambda_eff100"])[:10])
                vals["raw_top10_changed"] = len(ra - rb) / 10.0
                vals["raw_top10_jaccard"] = len(ra & rb) / len(ra | rb) if (ra | rb) else 1.0
            else:
                vals["raw_top10_changed"] = None
                vals["raw_top10_jaccard"] = None
            per.append(vals)
        lam_fixed = float(np.median([r["lambda_eff100"] for r in per if r["lambda_eff100"]]))
        raw_fixed30, raw_fixed100 = [], []
        frozen30_30, frozen30_100 = [], []
        for r, vals in zip(rows.values(), per):
            docs = [str(x) for x in r["docs"][:100]]
            src = np.asarray(r["dense"][:100], dtype=float)
            bge = np.asarray(r["bge"][:100], dtype=float)
            raw_fixed30.append(ndcg_at_10(fused_rank_raw(docs[:30], src[:30], bge[:30], lam_fixed), qrels.get(vals["qid"], {})))
            raw_fixed100.append(ndcg_at_10(fused_rank_raw(docs, src, bge, lam_fixed), qrels.get(vals["qid"], {})))
            frozen30_30.append(ndcg_at_10(fused_rank_raw(docs[:30], src[:30], bge[:30], vals["lambda_eff30"]), qrels.get(vals["qid"], {})))
            frozen30_100.append(ndcg_at_10(fused_rank_raw(docs, src, bge, vals["lambda_eff30"]), qrels.get(vals["qid"], {})))
        v = np.asarray(raw_fixed100) - np.asarray(raw_fixed30)
        vf = np.asarray(frozen30_100) - np.asarray(frozen30_30)
        result["datasets"][name] = {
            "queries": len(per),
            "median_lambda_eff30": float(np.nanmedian([r["lambda_eff30"] for r in per])),
            "median_lambda_eff100": float(np.nanmedian([r["lambda_eff100"] for r in per])),
            "iqr_lambda_eff30": [float(np.nanpercentile([r["lambda_eff30"] for r in per], 25)), float(np.nanpercentile([r["lambda_eff30"] for r in per], 75))],
            "iqr_lambda_eff100": [float(np.nanpercentile([r["lambda_eff100"] for r in per], 25)), float(np.nanpercentile([r["lambda_eff100"] for r in per], 75))],
            "median_lambda_eff_change": float(np.nanmedian([r["lambda_eff_change"] for r in per])),
            "mean_lambda_eff_change": float(np.nanmean([r["lambda_eff_change"] for r in per])),
            "mean_z_top10_changed": float(np.nanmean([r["z_top10_changed"] for r in per])),
            "mean_z_top10_jaccard": float(np.nanmean([r["z_top10_jaccard"] for r in per])),
            "mean_raw_top10_changed": float(np.nanmean([r["raw_top10_changed"] for r in per])),
            "mean_raw_top10_jaccard": float(np.nanmean([r["raw_top10_jaccard"] for r in per])),
            "equalz30": float(np.mean([r["equalz30"] for r in per])),
            "equalz100": float(np.mean([r["equalz100"] for r in per])),
            "raw_fixed_lambda": lam_fixed,
            "raw_fixed30": float(np.mean(raw_fixed30)),
            "raw_fixed100": float(np.mean(raw_fixed100)),
            "raw_fixed_depth_gain": float(v.mean()),
            "raw_fixed_depth_gain_ci": boot(v),
            "frozen30_30": float(np.mean(frozen30_30)),
            "frozen30_100": float(np.mean(frozen30_100)),
            "frozen30_depth_gain": float(vf.mean()),
            "frozen30_depth_gain_ci": boot(vf),
            "per_query": per,
        }
        print(name, json.dumps({k: x for k, x in result["datasets"][name].items() if k != "per_query"}, indent=2))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
