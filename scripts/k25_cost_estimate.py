#!/usr/bin/env python3
"""Offline estimate of reranking cost at K25/K40 versus observed K100.

The cross-encoder timings here are measured K100 runs from the existing Qwen
reports.  K25/K40 numbers are proportional replay estimates, not new GPU
measurements: pairs, seconds and tokens scale with the number of reranked
candidates, while model load/peak memory does not.  Selection cost is the
local CPU latency of the standard three-way RRF selector on one query.
"""
from __future__ import annotations

import argparse
import gzip
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from selection_common import global_selection  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def load_json(path: Path):
    return json.load(gzip.open(path, "rt", encoding="utf-8") if path.suffix == ".gz" else open(path, encoding="utf-8"))


def measured_ce(path: Path):
    """Read CE metadata from a raw or analysis Qwen report."""
    data = load_json(path)
    if "ce" in data and isinstance(data["ce"], dict):
        return data["ce"], data.get("queries")
    # Analysis reports store qwen_ce and queries.
    if "qwen_ce" in data:
        return data["qwen_ce"], data.get("queries")
    raise ValueError(f"no CE metadata in {path}")


def selection_latency_ms(repeats=2000):
    """Measure standard three-way RRF selection on a synthetic 100-document pool."""
    docs = [f"d{i}" for i in range(100)]
    e5rank = {d: r for r, d in enumerate(docs[20:] + docs[:20])}
    bmrank = {d: r for r, d in enumerate(docs[60:] + docs[:60])}
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter_ns()
        global_selection(docs, e5rank, bmrank, 25)
        times.append((time.perf_counter_ns() - t0) / 1e6)
    times.sort()
    return {
        "repeats": repeats,
        "mean_ms": statistics.fmean(times),
        "median_ms": statistics.median(times),
        "p95_ms": times[int(0.95 * (len(times) - 1))],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/analysis/k25_cost_estimate_20261214.json")
    args = ap.parse_args()
    datasets = {
        "fiqa": ROOT / "results/analysis/qwen_fiqa_20261213.json.gz",
        "nfcorpus": ROOT / "results/analysis/qwen_nfcorpus_20261213.json.gz",
        "scifact": ROOT / "results/analysis/qwen_scifact_20261213.json.gz",
    }
    out = {
        "protocol": "proportional replay estimate from measured K100 Qwen CE metadata; selection latency measured locally",
        "datasets": {},
        "caveats": [
            "Selection latency covers only CPU RRF over cached ranked lists, not GPU encoding, index lookup, disk I/O, or network.",
            "K25/K40 timings assume constant per-pair cost for the same cross-encoder and query lengths; no new GPU run was performed.",
            "Peak memory is the measured K100 model peak and is not expected to fall with candidate count.",
        ],
    }
    for name, path in datasets.items():
        if not path.exists():
            continue
        ce, queries = measured_ce(path)
        pairs = int(ce["pairs"])
        seconds = float(ce["seconds"])
        tokens = int(ce.get("tokens", 0))
        entry = {
            "queries": int(queries),
            "measured_k100": {
                "pairs": pairs,
                "seconds": seconds,
                "tokens": tokens,
                "peak_mib": ce.get("peak_mib"),
            },
            "estimates": {},
        }
        for budget in (25, 40):
            scale = budget / 100.0
            entry["estimates"][str(budget)] = {
                "pairs": round(pairs * scale),
                "seconds": round(seconds * scale, 2),
                "tokens": round(tokens * scale),
                "pairs_saved_vs_k100": round(pairs * (1 - scale)),
                "fraction_of_k100": scale,
            }
        # Selection latency is a local CPU microbenchmark on one synthetic pool.
        entry["selector_latency"] = selection_latency_ms()
        out["datasets"][name] = entry
    outpath = ROOT / args.out
    outpath.parent.mkdir(parents=True, exist_ok=True)
    outpath.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
