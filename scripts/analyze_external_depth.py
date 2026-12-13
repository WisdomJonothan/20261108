"""Analyze external depth-calibration replays with paired query bootstrap.

Inputs are the gzip JSON files written by external_depth_calibration.py.
All reported means are query-macro means over the dataset's judged queries.
"""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np


def load(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)


def paired_ci(a, b, n_boot=4000, seed=13):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    d = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    means = d[idx].mean(axis=1)
    return {
        "delta": float(d.mean()),
        "ci95": [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))],
        "positive_queries": int((d > 0).sum()),
        "negative_queries": int((d < 0).sum()),
        "n": int(len(d)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", action="append", required=True,
                    help="name=path, repeatable")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    out = {"datasets": {}}
    for item in args.input:
        name, path = item.split("=", 1)
        rep = load(path)
        curves = rep["curves"]
        widths = sorted(int(k) for k in curves)
        pq = rep["per_query"]
        base_k = 30
        base = np.asarray(pq[str(base_k)]["equal_z"], dtype=float)
        rows = {}
        for k in widths:
            c = curves[str(k)]
            eq = np.asarray(pq[str(k)]["equal_z"], dtype=float)
            row = {
                "n": int(rep["queries"]),
                "dense_only": c["dense_only"],
                "bge_only": c["bge_only"],
                "equal_z": c["equal_z"],
                "oracle_lambda": c["oracle_lambda"],
                "oracle_ndcg": c["oracle_ndcg"],
                "global_cv": c["global_cv"],
                "retreco_lambda": c.get("retreco_lambda"),
                "retreco_transfer": c.get("retreco_transfer"),
                "fixed_ref_30": c.get("fixed_ref_30"),
            }
            row["cv_vs_equal"] = paired_ci(np.asarray(pq[str(k)]["global_cv"], dtype=float), eq)
            row["transfer_vs_equal"] = (
                paired_ci(np.asarray(pq[str(k)]["retreco_transfer"], dtype=float), eq)
                if c.get("retreco_transfer") is not None else None
            )
            row["oracle_vs_equal"] = (
                paired_ci(np.asarray(pq[str(k)]["equal_z"], dtype=float), eq) if False else None
            )
            if c.get("fixed_ref_30") is not None:
                row["fixed_ref_vs_equal"] = paired_ci(
                    np.asarray(pq[str(k)]["fixed_ref_30"], dtype=float), eq)
            if k != base_k:
                row["depth_vs_30_equal"] = paired_ci(eq, base)
            rows[str(k)] = row
        # normalization decomposition at fixed 30-candidate ranking
        k30 = rows[str(base_k)]
        total = k30["equal_z"] - k30["dense_only"]
        scale = k30["fixed_ref_30"] - k30["equal_z"] if k30["fixed_ref_30"] is not None else None
        out["datasets"][name] = {
            "queries": int(rep["queries"]),
            "corpus": rep.get("corpus"),
            "device": rep.get("device"),
            "ce_seconds_top100": rep.get("ce_seconds_top100"),
            "ce_input_tokens_top100": rep.get("ce_input_tokens_top100"),
            "ce_peak_mib": rep.get("ce_peak_mib"),
            "widths": widths,
            "curves": rows,
            "decomposition_k30_fixed": {
                "dense_to_equal_total": total,
                "fixed_ref_gain": scale,
                "scale_share": (scale / total) if (scale is not None and total) else None,
            },
            "depth_30_to_100_equal": (
                rows["100"]["equal_z"] - rows["30"]["equal_z"]),
            "bge_30_to_100": (
                rows["100"]["bge_only"] - rows["30"]["bge_only"]),
        }
        print(f"[{name}] n={rep['queries']} K30 {rows['30']['equal_z']:.6f} "
              f"K100 {rows['100']['equal_z']:.6f} "
              f"depth {out['datasets'][name]['depth_30_to_100_equal']:+.6f}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
