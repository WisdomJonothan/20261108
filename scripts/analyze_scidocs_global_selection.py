#!/usr/bin/env python3
"""Add local paired bootstrap summaries to a SciDocs selection artifact."""
from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from selection_common import bootstrap  # noqa: E402

COMPARISONS = {
    "rrf_k25_vs_sequential_k25": ("rrf_k25", "sequential_k25"),
    "rrf_k25_vs_k100_e5": ("rrf_k25", "k100_e5"),
    "rrf_k25_vs_k100_support20": ("rrf_k25", "k100_support20"),
    "rrf_k25_vs_k100_support10": ("rrf_k25", "k100_support10"),
    "rrf_k25_vs_k100": ("rrf_k25", "k100"),
    "rrf_k25_vs_k100_rrf_only": ("rrf_k25", "k100_rrf_only"),
    "rrf_k40_vs_k100_e5": ("rrf_k40", "k100_e5"),
    "k100_support20_vs_k100_e5": ("k100_support20", "k100_e5"),
    "k100_support10_vs_k100_e5": ("k100_support10", "k100_e5"),
    "k100_e5_vs_k100": ("k100_e5", "k100"),
}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--out-rows", type=Path, required=True)
    args = ap.parse_args()
    with open(args.input, encoding="utf-8") as handle:
        payload = json.load(handle)
    rows = payload["per_query"]
    summary = dict(payload["summary"])
    summary["comparisons"] = {
        label: bootstrap([row[a] - row[b] for row in rows])
        for label, (a, b) in COMPARISONS.items()
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    with gzip.open(args.out_rows, "wt", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False)
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
