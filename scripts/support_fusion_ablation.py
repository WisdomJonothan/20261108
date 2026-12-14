#!/usr/bin/env python3
"""Separate candidate-selection and support-fusion gains in K40 expansion.

Reads the per-query replay produced by ``selective_expansion.py`` and reports
the 2x2 ablation:

    sequential K40, reranker only          k40_seq
    sequential K40 + E5 fusion             k40_seq_e5
    selected K40, reranker only            k40_select
    selected K40 + E5 fusion               k40_e5

``selection = k40_select - k40_seq``, ``fusion = k40_seq_e5 - k40_seq`` and
``interaction = (k40_e5 - k40_seq) - selection - fusion``.
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--inputs", nargs="*", default=None)
    ap.add_argument("--out", type=Path, default=ROOT / "results/analysis/support_fusion_ablation_20261214.json")
    args = ap.parse_args()
    paths = args.inputs or sorted(glob.glob(str(ROOT / "results/analysis/selective_expansion_*_20261214.json")))
    rows = []
    for path in paths:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        for reranker, s in payload.get("summaries", {}).items():
            selection = s["k40_select"] - s["k40_seq"]
            fusion = s["k40_seq_e5"] - s["k40_seq"]
            combined = s["k40_e5"] - s["k40_seq"]
            rows.append({
                "dataset": payload["dataset"],
                "reranker": reranker,
                "queries": payload["queries"],
                "k30": s["k30"],
                "k40_seq": s["k40_seq"],
                "k40_select": s["k40_select"],
                "k40_seq_e5": s["k40_seq_e5"],
                "k40_e5": s["k40_e5"],
                "k100": s["k100"],
                "k100_e5": s["k100_e5"],
                "selection_gain": selection,
                "fusion_gain": fusion,
                "combined_gain": combined,
                "interaction": combined - selection - fusion,
                "k40_vs_k100": s["k40_vs_k100"],
                "selection_vs_seq": s["selection_vs_seq"],
            })
    result = {
        "protocol": "K40 = 30 mxbai head + 10 selected/sequential tail docs; z-fusion of mxbai and reranker within the evaluated pool; E5 rank term 20/(19+r); full qrels",
        "rows": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
