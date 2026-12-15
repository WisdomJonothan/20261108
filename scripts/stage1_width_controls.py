#!/usr/bin/env python3
"""P1 controls for multi-budget two-stage selection.

The earlier budget sweep set the first-stage width to max(25, K), which
makes K=25 and K=40 degenerate (the two-stage policy reranks every
stage-1 document and is identical to direct three-way RRF).  This script
repeats the five budgets with three first-stage widths:

* current: max(25, K)
* fixed50: 50 for every budget
* double : 2*K (clamped to 100)

It records paired query-level scores for the full-information three-way
RRF baseline and for each two-stage variant, plus dataset-equal stratified
bootstrap intervals for the stage-2 contribution.
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from selection_calibration import all_primary  # noqa: E402
from selection_common import stratified_bootstrap  # noqa: E402
from two_stage_selector import pool_ndcg_from_pool, stage1_indices, two_stage_indices  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ("fiqa", "nfcorpus", "scifact")
RERANKERS = ("bge", "qwen")
BUDGETS = (10, 15, 20, 25, 40)
SEED = 20261216


def widths(k):
    return {
        "current": min(100, max(25, k)),
        "fixed50": 50,
        "double": min(100, 2 * k),
    }


def paired_macro(diffs):
    return stratified_bootstrap(diffs, draws=10000, seed=SEED)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path,
                    default=ROOT / "results/analysis/stage1_width_controls_20261216.json.gz")
    args = ap.parse_args()
    primary = all_primary()
    budgets_out = {}
    for k in BUDGETS:
        widths_k = widths(k)
        per_cell = {}
        per_query = {}
        for ds in DATASETS:
            per_cell[ds] = {}
            for rr in RERANKERS:
                rows = primary[f"{ds}::{rr}"]["queries"]
                qids = sorted(rows)
                direct = []
                variants = {name: [] for name in widths_k}
                for q in qids:
                    row = rows[q]
                    base_pool = stage1_indices(row, k)
                    direct.append(float(pool_ndcg_from_pool(row, base_pool)))
                    for name, w in widths_k.items():
                        variants[name].append(
                            float(pool_ndcg_from_pool(row, two_stage_indices(row, w, k)))
                        )
                per_query.setdefault(ds, {})[rr] = {
                    "qids": qids,
                    "direct_three_way_k": direct,
                    **variants,
                }
                per_cell[ds][rr] = {
                    "direct_three_way_k": float(np.mean(direct)),
                    **{name: float(np.mean(vals)) for name, vals in variants.items()},
                }
        # reranker-average macro across datasets and paired stage-2 contrasts
        macro = {}
        for name in ["direct_three_way_k"] + list(widths_k):
            ds_vals = {}
            for ds in DATASETS:
                ds_vals[ds] = float(np.mean([per_cell[ds][rr][name] for rr in RERANKERS]))
            macro[name] = {"by_dataset": ds_vals,
                           "macro": float(np.mean(list(ds_vals.values())))}
        # per-reranker macro
        per_reranker = {}
        for name in ["direct_three_way_k"] + list(widths_k):
            per_reranker[name] = {}
            for rr in RERANKERS:
                vals = [per_cell[ds][rr][name] for ds in DATASETS]
                per_reranker[name][rr] = {"by_dataset": dict(zip(DATASETS, vals)),
                                          "macro": float(np.mean(vals))}
        boot = {}
        for name in widths_k:
            diffs = {}
            for ds in DATASETS:
                qids = per_query[ds][RERANKERS[0]]["qids"]
                assert qids == per_query[ds][RERANKERS[1]]["qids"]
                d = []
                for i in range(len(qids)):
                    avg = np.mean([
                        per_query[ds][rr][name][i] - per_query[ds][rr]["direct_three_way_k"][i]
                        for rr in RERANKERS
                    ])
                    d.append(float(avg))
                diffs[ds] = d
            boot[f"stage2_{name}_vs_direct_three_way"] = paired_macro(diffs)
            # per-reranker comparisons
            for rr in RERANKERS:
                dr = {ds: [per_query[ds][rr][name][i] - per_query[ds][rr]["direct_three_way_k"][i]
                           for i in range(len(per_query[ds][rr]["qids"]))]
                      for ds in DATASETS}
                boot[f"stage2_{name}_vs_direct_three_way__{rr}"] = paired_macro(dr)
        base_width = widths_k["current"]
        budgets_out[str(k)] = {
            "K": k,
            "first_stage_widths": widths_k,
            "stage1_k_current": base_width,
            "degenerate_current": base_width == k,
            "per_cell": per_cell,
            "metric_macro": macro,
            "per_reranker_macro": per_reranker,
            "bootstrap": boot,
            "per_query": per_query,
        }
        print(f"K={k} widths={widths_k} macro="
              f"{ {n: round(v['macro'], 6) for n, v in macro.items()} }", flush=True)

    out = {
        "protocol": {
            "seed": SEED,
            "datasets": list(DATASETS),
            "rerankers": list(RERANKERS),
            "budgets": list(BUDGETS),
            "widths": "current=max(25,K); fixed50=50; double=min(100,2K)",
            "metric": "nDCG@10 with complete official qrels; rerankers averaged per query",
            "bootstrap": "dataset-stratified paired bootstrap, 10000 draws, equal dataset weights",
            "note": "The direct baseline is three-way RRF top-K followed by the same final fusion; "
                    "it does not do a second selection over a wider stage-1 list.",
        },
        "by_budget": budgets_out,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.out, "wt", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
