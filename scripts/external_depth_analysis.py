"""Official-metric analysis of BEIR candidate-depth experiments.

Reads a public-BGE report and an optional tuned-BGE score cache for the same
frozen top-100 pool, then computes depth curves and the 2x2 availability /
normalisation decomposition with query-paired bootstrap intervals.

A = 30 candidates, statistics from 30
B = 30 candidates, statistics from 100
C = 100 candidates, statistics from 30
D = 100 candidates, statistics from 100
"""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from beir_metrics import ndcg_at_10

KS = [30, 50, 60, 75, 100]
RETECO_LAMBDA = {30: 1.45, 50: 1.70, 60: 1.65, 75: 1.65, 100: 1.80}
GRID = np.arange(0.0, 3.0001, 0.05)


def load(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def z(values, reference=None):
    values = np.asarray(values, dtype=float)
    ref = values if reference is None else np.asarray(reference, dtype=float)
    std = ref.std(ddof=0)
    return (values - ref.mean()) / (std if std > 0 else 1.0)


def rank(scores):
    return np.argsort(-np.asarray(scores, dtype=float), kind="stable")


def curve(row, score, k, ref=None):
    dense = np.asarray(row["dense"], dtype=float)
    ce = np.asarray(score, dtype=float)
    pool = min(k, len(dense))
    if ref is None:
        ref = pool
    combined = z(dense[:pool], dense[:ref]) + z(ce[:pool], ce[:ref])
    ranking = [row["docs"][i] for i in rank(combined)]
    return ndcg_at_10(ranking, row["rel"])


def bge_curve(row, score, k, ref=None):
    pool = min(k, len(row["dense"]))
    ref = pool if ref is None else ref
    values = z(np.asarray(score, dtype=float)[:pool], np.asarray(score, dtype=float)[:ref])
    ranking = [row["docs"][i] for i in rank(values)]
    return ndcg_at_10(ranking, row["rel"])


def fusion_lambda(row, score, k, lam):
    dense = np.asarray(row["dense"], dtype=float)
    ce = np.asarray(score, dtype=float)
    pool = min(k, len(dense))
    combined = z(dense[:pool]) + float(lam) * z(ce[:pool])
    return ndcg_at_10([row["docs"][i] for i in rank(combined)], row["rel"])


def fusion_abcd(row, score):
    dense = np.asarray(row["dense"], dtype=float)
    ce = np.asarray(score, dtype=float)
    out = {}
    for name, pool, stats in (("A", 30, 30), ("B", 30, 100), ("C", 100, 30), ("D", 100, 100)):
        combined = z(dense[:pool], dense[:stats]) + z(ce[:pool], ce[:stats])
        ranking = [row["docs"][i] for i in rank(combined)]
        out[name] = ndcg_at_10(ranking, row["rel"])
    return out


def mean(values):
    return float(np.mean(values)) if values else None


def bootstrap(values, draws=4000, seed=17):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) < 2:
        return None
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(draws, len(values)))
    means = values[idx].mean(axis=1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def summarize(rows, score_name):
    result = {"queries": len(rows), "curves": {}}
    per_k = {k: [] for k in KS}
    per_bge = {k: [] for k in KS}
    per_fixed = {k: [] for k in KS}
    per_transfer = {k: [] for k in KS}
    abcd = {name: [] for name in "ABCD"}
    for row in rows:
        score = row[score_name]
        for k in KS:
            per_k[k].append(curve(row, score, k))
            per_bge[k].append(bge_curve(row, score, k))
            per_fixed[k].append(curve(row, score, k, ref=100))
            per_transfer[k].append(fusion_lambda(row, score, k, RETECO_LAMBDA[k]))
        for name, value in fusion_abcd(row, score).items():
            abcd[name].append(value)
    for k in KS:
        result["curves"][str(k)] = {
            "fusion_equal": mean(per_k[k]),
            "fusion_fixed_ref100": mean(per_fixed[k]),
            "reteco_lambda_transfer": mean(per_transfer[k]),
            "bge": mean(per_bge[k]),
            "bge_tokens": None,
        }
    result["abcd"] = {name: mean(values) for name, values in abcd.items()}
    result["abcd_effects"] = {
        "scale": mean([(abcd["B"][i] - abcd["A"][i] + abcd["D"][i] - abcd["C"][i]) / 2 for i in range(len(rows))]),
        "candidates": mean([(abcd["C"][i] - abcd["A"][i] + abcd["D"][i] - abcd["B"][i]) / 2 for i in range(len(rows))]),
        "net": mean([abcd["D"][i] - abcd["A"][i] for i in range(len(rows))]),
    }
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--public", type=Path, required=True)
    ap.add_argument("--tuned", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.out.exists():
        raise SystemExit("Use a fresh output")

    public = load(args.public)
    rows = public["rows"]
    result = {
        "dataset": public["dataset"],
        "metric": "trec_eval ndcg_cut_10 with linear qrels grades",
        "queries": len(rows),
        "public": summarize(rows, "bge"),
        "pool_source": public.get("pool_source"),
        "cost": public.get("cost"),
    }

    if args.tuned:
        tuned = load(args.tuned)
        trows = tuned["rows"]
        if len(trows) != len(rows):
            raise SystemExit("tuned/public query count mismatch")
        by_qid = {str(r["qid"]): r for r in trows}
        aligned = []
        for row in rows:
            other = by_qid.get(str(row["qid"]))
            if other is None or other["docs"] != row["docs"]:
                raise SystemExit(f"candidate mismatch for {row['qid']}")
            aligned.append({**row, "bge": other["bge"]})
        result["tuned"] = summarize(aligned, "bge")
        result["tuned"]["snapshot"] = tuned.get("snapshot")
        result["tuned"]["snapshot_sha256"] = tuned.get("snapshot_sha256")
        result["tuned"]["cost"] = tuned.get("cost")

        # Paired public vs tuned at each K, and paired A/B/C/D effects.
        deltas = {}
        for k in KS:
            diffs = []
            for row, trow in zip(rows, aligned):
                diffs.append(curve(trow, trow["bge"], k) - curve(row, row["bge"], k))
            deltas[str(k)] = {"mean": mean(diffs), "ci": bootstrap(diffs)}
        result["tuned_minus_public"] = deltas

        # paired decomposition effects
        effects = {}
        for name in ("scale", "candidates", "net"):
            vals = []
            for row, trow in zip(rows, aligned):
                a = fusion_abcd(row, row["bge"])
                b = fusion_abcd(trow, trow["bge"])
                if name == "scale":
                    vals.append((b["B"] - b["A"] + b["D"] - b["C"]) / 2 - (a["B"] - a["A"] + a["D"] - a["C"]) / 2)
                elif name == "candidates":
                    vals.append((b["C"] - b["A"] + b["D"] - b["B"]) / 2 - (a["C"] - a["A"] + a["D"] - a["B"]) / 2)
                else:
                    vals.append((b["D"] - b["A"]) - (a["D"] - a["A"]))
            effects[name] = {"mean": mean(vals), "ci": bootstrap(vals)}
        result["tuned_minus_public_decomposition"] = effects

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.out, "wt", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, separators=(",", ":"))
    print(json.dumps({k: v for k, v in result.items() if k not in ("public", "tuned")}, indent=2))
    for name in ("public", "tuned"):
        if name in result:
            print(name, json.dumps({k: v for k, v in result[name].items() if k != "curves"}, indent=2))
            print(name, "curves", json.dumps(result[name]["curves"], indent=2))


if __name__ == "__main__":
    main()
