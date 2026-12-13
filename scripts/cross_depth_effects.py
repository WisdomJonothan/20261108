"""Depth-gain decomposition for the candidate-source x score 2x2.

The main cross experiment stores A/B/C/D at K30 and K100 for each query.
This script turns those cells into depth gains

    G_X = nDCG_X(K100) - nDCG_X(K30)

and reports the candidate-source and fusion-score effects on the *depth gain*:

    candidate = ((G_C - G_A) + (G_D - G_B)) / 2
    score     = ((G_B - G_A) + (G_D - G_C)) / 2
    total     = G_D - G_A

Intervals are paired query bootstrap.  Use `--standard-dense` and
`--standard-bm25` to assert that the diagonal cells reproduce the standalone
runs.
"""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import numpy as np


def load(path: Path) -> dict:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def bootstrap(values, draws: int, seed: int) -> dict:
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(draws, len(values)))
    return {
        "mean": float(values.mean()),
        "ci95": np.percentile(values[idx].mean(axis=1), [2.5, 97.5]).tolist(),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cross", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--standard-dense", type=Path)
    ap.add_argument("--standard-bm25", type=Path)
    ap.add_argument("--draws", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=17)
    args = ap.parse_args()

    cross = load(args.cross)
    rows = cross["per_query"]
    qids = [str(r["qid"]) for r in rows]
    vals = {
        f"{g}{k}": np.asarray([r[f"{g}{k}"] for r in rows], dtype=float)
        for g in "ABCD"
        for k in (30, 100)
    }
    gains = {g: vals[f"{g}100"] - vals[f"{g}30"] for g in "ABCD"}
    candidate = ((gains["C"] - gains["A"]) + (gains["D"] - gains["B"])) / 2.0
    score = ((gains["B"] - gains["A"]) + (gains["D"] - gains["C"])) / 2.0
    total = gains["D"] - gains["A"]

    out = {
        "dataset": cross.get("dataset"),
        "queries": len(rows),
        "metric": "linear-gain nDCG@10",
        "cell_means": {
            "A30": float(vals["A30"].mean()),
            "A100": float(vals["A100"].mean()),
            "B30": float(vals["B30"].mean()),
            "B100": float(vals["B100"].mean()),
            "C30": float(vals["C30"].mean()),
            "C100": float(vals["C100"].mean()),
            "D30": float(vals["D30"].mean()),
            "D100": float(vals["D100"].mean()),
        },
        "depth_gain": {
            g: bootstrap(gains[g], args.draws, args.seed) for g in "ABCD"
        },
        "depth_effects": {
            "candidate": bootstrap(candidate, args.draws, args.seed),
            "score": bootstrap(score, args.draws, args.seed),
            "total": bootstrap(total, args.draws, args.seed),
        },
        "per_query": [
            {
                "qid": q,
                **{f"G{g}": float(gains[g][i]) for g in "ABCD"},
                "candidate": float(candidate[i]),
                "score": float(score[i]),
                "total": float(total[i]),
            }
            for i, q in enumerate(qids)
        ],
    }

    checks = {}
    # A30 is the standard dense A (K30 candidates, K30 stats); A100 is the
    # standard dense D (K100 candidates, K100 stats).  The standalone BM25 D
    # is the BM25 diagonal at K100.
    for label, path, cell, key in (
        ("dense", args.standard_dense, "A30", "A_rank30_stats30"),
        ("dense", args.standard_dense, "A100", "D_rank100_stats100"),
        ("bm25", args.standard_bm25, "D30", "A"),
        ("bm25", args.standard_bm25, "D100", "D"),
    ):
        if path is None:
            continue
        standard = load(path)
        if "cross" in standard:
            cross_block = standard["cross"]
            if key not in cross_block:
                aliases = {
                    "A_rank30_stats30": "A",
                    "D_rank100_stats100": "D",
                }
                key = aliases.get(key, key)
            expected = float(cross_block[key])
        elif "means" in standard:
            # The FiQA dense cache stores the official full-qrels curve rather
            # than a cross block; A30/A100 are its curve30/curve100 entries.
            curve_key = "curve30" if cell == "A30" else "curve100"
            expected = float(standard["means"][curve_key])
        else:
            raise KeyError(f"no diagonal-check field in {path}")
        observed = float(vals[cell].mean())
        checks[f"{label}_{cell}_vs_{key}"] = {
            "cross": observed,
            "standard": expected,
            "diff": observed - expected,
        }
    if checks:
        out["diagonal_checks"] = checks

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(
        json.dumps(
            {
                "dataset": out["dataset"],
                "queries": out["queries"],
                "cell_means": out["cell_means"],
                "depth_gain": out["depth_gain"],
                "depth_effects": out["depth_effects"],
                "diagonal_checks": out.get("diagonal_checks"),
            },
            indent=1,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
