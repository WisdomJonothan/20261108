"""Multiplicity-adjusted tests for the common-query separability effects.

The common-query artifact already stores paired bootstrap CIs.  This script
recomputes the paired p-values from the stored per-query vectors and applies
Holm and Benjamini-Hochberg corrections within two families:

  * positive-effect and competitor-effect tests (FiQA/NFCorpus, BGE/Qwen),
  * Qwen-minus-BGE differences on the shared common-query sets.

SciFact has only one common query and is reported descriptively, not tested.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from depth_analysis_common import bh, bootstrap_p, holm, mean_ci


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--common", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    data = json.load(open(args.common, encoding="utf-8"))

    tests: dict[str, dict] = {}
    for dataset, payload in data["datasets"].items():
        if payload.get("n_common_both_rerankers", 0) < 2:
            continue
        for model in ("bge", "qwen"):
            per = payload["models"][model]["per_query"]
            qids = sorted(per)
            for effect in ("positive_effect", "competitor_effect"):
                values = np.asarray([per[q][effect] for q in qids], dtype=float)
                name = f"{dataset}:{model}:{effect}"
                tests[name] = {
                    "dataset": dataset,
                    "model": model,
                    "effect": effect,
                    "queries": len(values),
                    "mean": float(values.mean()),
                    "ci95": mean_ci(values)["ci95"],
                    "p_bootstrap": bootstrap_p(values),
                }

    pvals = {k: v["p_bootstrap"] for k, v in tests.items()}
    for k, p in holm(pvals).items():
        tests[k]["p_holm"] = p
    for k, p in bh(pvals).items():
        tests[k]["p_bh"] = p

    qwen_diffs: dict[str, dict] = {}
    for dataset, payload in data["datasets"].items():
        if payload.get("n_common_both_rerankers", 0) < 2:
            continue
        b = payload["models"]["bge"]["per_query"]
        q = payload["models"]["qwen"]["per_query"]
        shared = sorted(set(b) & set(q))
        for effect in ("positive_effect", "competitor_effect"):
            values = np.asarray([q[k][effect] - b[k][effect] for k in shared], dtype=float)
            qwen_diffs[f"{dataset}:{effect}"] = {
                "dataset": dataset,
                "effect": f"qwen_minus_bge_{effect}",
                "queries": len(values),
                "mean": float(values.mean()),
                "ci95": mean_ci(values)["ci95"],
                "p_bootstrap": bootstrap_p(values),
            }
    pvals = {k: v["p_bootstrap"] for k, v in qwen_diffs.items()}
    for k, p in holm(pvals).items():
        qwen_diffs[k]["p_holm"] = p
    for k, p in bh(pvals).items():
        qwen_diffs[k]["p_bh"] = p

    out = {
        "source": str(args.common),
        "method": "paired query percentile bootstrap; Holm and Benjamini-Hochberg within each family",
        "family_common_effects": tests,
        "family_qwen_minus_bge": qwen_diffs,
        "scifact_note": "SciFact has one common query; no interval or test is reported.",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as stream:
        json.dump(out, stream, indent=2)
    print(json.dumps({"common_effects": tests, "qwen_minus_bge": qwen_diffs}, indent=2))


if __name__ == "__main__":
    main()
