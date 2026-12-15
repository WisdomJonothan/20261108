#!/usr/bin/env python3
"""Run the E7-E12 offline utility diagnostics at several budgets K.

This reuses the exact protocol implemented by `utility_hypotheses.py`: the
features, labels, LODO folds, LightGBM settings, and strong candidate-selection
baselines are unchanged; only the budget K (and its matching two-stage
stage-1 width max(25, K)) and the top-K extraction are varied.  Budget K=15 is
the original pre-registered budget and is copied from the committed artifact.

Parts are written incrementally under --parts-dir (default: RETECO_OFFLOAD_TMP or
ROOT/.cache) so that a shared machine interruption does not lose completed budgets.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import utility_hypotheses as uh  # noqa: E402
from selection_calibration import all_primary  # noqa: E402
from selection_common import stratified_bootstrap  # noqa: E402

TMP = Path(os.environ.get("RETECO_OFFLOAD_TMP", ROOT / ".cache"))
K15_ARTIFACT = ROOT / "results/analysis/utility_hypotheses_20261215.json.gz"
LABELS = {}


def compact_tables(tables):
    """Keep macro and per-dataset/reranker tables, plus key bootstraps."""
    return {
        "macro": tables["macro"],
        "by_dataset_reranker": tables["by_dataset_reranker"],
        "by_cell": tables["by_cell"],
        "bootstrap": tables.get("bootstrap", {}),
    }


PAIRS = [
    ("policy_two_stage_k15", "policy_two_way_rrf_k15"),
    ("policy_three_way_rrf_k15", "policy_two_way_rrf_k15"),
    ("C_decomposed", "policy_two_way_rrf_k15"),
    ("C_decomposed", "policy_two_stage_k15"),
    ("e11_per_doc_utility", "policy_two_stage_k15"),
    ("e11_whole_set_ridge_initial", "policy_two_way_rrf_k15"),
    ("e11_whole_set_ridge_partial", "e11_whole_set_ridge_initial"),
    ("e11_whole_set_oracle", "policy_two_stage_k15"),
    ("policy_full_mxbai100", "policy_two_stage_k15"),
    ("local_oracle_swap", "policy_two_way_rrf_k15"),
    ("local_rule_bm25_top", "policy_two_way_rrf_k15"),
    ("local_rule_bm25_top", "local_rule_dense_top"),
    ("local_rule_bm25_top", "local_rule_rrf3_top"),
    ("local_rule_bm25_top", "policy_two_stage_k15"),
    ("local_rule_bm25_top", "policy_full_mxbai100"),
]


def per_reranker(results, tables):
    """Independent BGE and Qwen summaries plus key paired bootstraps."""
    out = {"macro": {}, "bootstrap": {}}
    for rr, res in results.items():
        byc = tables["by_cell"]
        methods = sorted(byc[uh.DATASETS[0]][rr].keys())
        out["macro"][rr] = {
            m: float(np.mean([byc[ds][rr][m] for ds in uh.DATASETS]))
            for m in methods
        }
        out["bootstrap"][rr] = {}
        for a, b in PAIRS:
            if all(
                a in res["per_query_ndcg"][ds] and b in res["per_query_ndcg"][ds]
                for ds in uh.DATASETS
            ):
                diffs = {
                    ds: np.asarray(res["per_query_ndcg"][ds][a], float)
                    - np.asarray(res["per_query_ndcg"][ds][b], float)
                    for ds in uh.DATASETS
                }
                out["bootstrap"][rr][f"{a}_minus_{b}"] = stratified_bootstrap(
                    diffs, draws=10000, seed=uh.SEED
                )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budgets", default="10,20,25,40")
    ap.add_argument("--rerankers", default="bge,qwen")
    ap.add_argument("--parts-dir", type=Path, default=TMP / "budget_sweep_parts")
    ap.add_argument("--out", type=Path, default=TMP / "budget_sweep_20261215.json.gz")
    args = ap.parse_args()
    budgets = [int(x) for x in args.budgets.split(",") if x.strip()]
    rrs = tuple(x.strip() for x in args.rerankers.split(",") if x.strip())
    args.parts_dir.mkdir(parents=True, exist_ok=True)
    primary = all_primary()
    by_budget = {}

    # Reuse the already committed K=15 run (identical source code path at K=15).
    with gzip.open(K15_ARTIFACT, "rt", encoding="utf-8") as f:
        k15 = json.load(f)
    by_budget["15"] = {
        "K": 15,
        "stage1_k": 25,
        "aggregate": compact_tables(k15["macro"]),
        "per_reranker": per_reranker(k15["results"], k15["macro"]),
        "identity_max_abs_error": float(k15["identity"]["max_abs_error"]),
        "source": "results/analysis/utility_hypotheses_20261215.json.gz",
    }

    for k in budgets:
        part = args.parts_dir / f"budget_{k}.json.gz"
        if part.exists():
            with gzip.open(part, "rt", encoding="utf-8") as f:
                by_budget[str(k)] = json.load(f)
            print("reused", k, part, flush=True)
            continue
        uh.K = int(k)
        results, bundles = {}, {}
        for rr in rrs:
            bundle = uh.build_bundle(primary, rr, None)
            bundles[rr] = bundle
            results[rr] = uh.analyze_reranker(primary, rr, bundle)
            print("budget", k, rr, "analyzed rows",
                  sum(len(b["y_delta"]) for b in bundle["cells"].values()), flush=True)
        tables = uh.aggregate(results, bundles)
        ident = max(
            (r["identity"]["max_abs_error"] for r in results.values()), default=0.0
        )
        rec = {
            "K": int(k),
            "stage1_k": max(25, int(k)),
            "aggregate": compact_tables(tables),
            "per_reranker": per_reranker(results, tables),
            "identity_max_abs_error": float(ident),
            "cell_counts": {
                rr: {ds: int(len(results[rr]["query_ids"][ds])) for ds in uh.DATASETS}
                for rr in rrs
            },
        }
        tmp = part.with_suffix(part.suffix + ".tmp")
        with gzip.open(tmp, "wt", encoding="utf-8") as f:
            json.dump(uh.to_jsonable(rec), f, ensure_ascii=False)
        tmp.replace(part)
        by_budget[str(k)] = rec
        print("wrote", part, flush=True)

    out = {
        "protocol": {
            "datasets": list(uh.DATASETS),
            "rerankers": list(rrs),
            "budgets": sorted(set([15] + budgets)),
            "seeded_lodo": True,
            "note": (
                "E7-E12 diagnostics at multiple budgets; method keys retain the "
                "historical _k15 suffix, but each value is computed at the "
                "budget K indicated by by_budget. K=15 is the committed original "
                "artifact; K>25 uses stage-1 width K to make the two-stage "
                "selector well-defined."
            ),
        },
        "by_budget": by_budget,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(args.out.suffix + ".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False)
    tmp.replace(args.out)
    print("wrote", args.out, flush=True)


if __name__ == "__main__":
    main()
