"""Independent checks for the multi-budget E7-E12 utility sweep.

Run from the repository root:
    python scripts/test_budget_sweep.py
"""
from __future__ import annotations

import gzip
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from depth_analysis_common import ndcg10  # noqa: E402
from selection_calibration import all_primary  # noqa: E402
from two_stage_selector import baseline_indices, final_order, two_stage_indices  # noqa: E402

A = ROOT / "results/analysis"
DATASETS = ("fiqa", "nfcorpus", "scifact")
RERANKERS = ("bge", "qwen")
NQ = {"fiqa": 648, "nfcorpus": 323, "scifact": 300}
BUDGETS = ("10", "15", "20", "25", "40")


def load(name):
    with gzip.open(A / name, "rt", encoding="utf-8") as f:
        return json.load(f)


def main():
    checks = 0
    failures = []

    def ok(cond, name):
        nonlocal checks
        checks += 1
        if not cond:
            failures.append(name)

    sweep = load("budget_sweep_20261215.json.gz")
    util = load("utility_hypotheses_20261215.json.gz")
    primary = all_primary()

    ok(sweep["protocol"]["budgets"] == sorted(int(k) for k in BUDGETS),
       "all five budgets present")
    ok(set(sweep["by_budget"]) == set(BUDGETS), "by_budget has K=10/15/20/25/40")
    ok(sweep["by_budget"]["15"]["source"] ==
       "results/analysis/utility_hypotheses_20261215.json.gz",
       "K=15 reuses committed artifact")

    # Every budget must contain complete cell coverage and finite method tables.
    for k in BUDGETS:
        rec = sweep["by_budget"][k]
        ok(rec["K"] == int(k), f"K={k} metadata")
        ok(rec["stage1_k"] == max(25, int(k)), f"K={k} stage-1 width")
        ok(rec["identity_max_abs_error"] < 1e-12, f"K={k} identity")
        for rr in RERANKERS:
            for ds in DATASETS:
                if k == "15":
                    n = len(util["results"][rr]["query_ids"][ds])
                else:
                    n = rec["cell_counts"][rr][ds]
                ok(n == NQ[ds], f"K={k} {rr}/{ds} coverage")
        agg = rec["aggregate"]
        ok(set(agg) == {"macro", "by_dataset_reranker", "by_cell", "bootstrap"},
           f"K={k} aggregate schema")
        for rr in RERANKERS:
            ok(rr in rec["per_reranker"]["macro"], f"K={k} per-reranker macro {rr}")
        methods = sorted(agg["macro"])
        ok("policy_two_way_rrf_k15" in methods and "policy_two_stage_k15" in methods,
           f"K={k} strong baselines present")
        for m in methods:
            vals = [agg["by_cell"][ds][rr][m]
                    for ds in DATASETS for rr in RERANKERS]
            ok(all(math.isfinite(v) for v in vals), f"K={k} finite {m}")
            # Independent cell-mean closure.
            ok(abs(agg["macro"][m] - sum(vals) / len(vals)) < 1e-12,
               f"K={k} macro closure {m}")
            for rr in RERANKERS:
                vals_r = [agg["by_cell"][ds][rr][m] for ds in DATASETS]
                ok(abs(rec["per_reranker"]["macro"][rr][m] -
                       sum(vals_r) / len(vals_r)) < 1e-12,
                   f"K={k} per-reranker closure {rr} {m}")
        for rr in RERANKERS:
            for pair in ("policy_two_stage_k15_minus_policy_two_way_rrf_k15",
                         "C_decomposed_minus_policy_two_stage_k15"):
                ok(pair in rec["per_reranker"]["bootstrap"][rr],
                   f"K={k} bootstrap {rr} {pair}")

    # K=15 must match exactly the committed single-budget artifact.
    k15 = sweep["by_budget"]["15"]
    ok(abs(k15["identity_max_abs_error"] -
           util["identity"]["max_abs_error"]) < 1e-15, "K=15 identity matches E7-E12")
    for rr in RERANKERS:
        for ds in DATASETS:
            cell_u = util["results"][rr]["cells"][ds]
            for key in ("e7_relevance_diagnostics", "component_diagnostics",
                        "A_direct", "C_decomposed"):
                ok(key in cell_u, f"K=15 {rr}/{ds} original diagnostic {key}")
    for m in util["macro"]["macro"]:
        for sub in ("macro",):
            ok(abs(k15["aggregate"][sub][m] - util["macro"]["macro"][m]) < 1e-12,
               f"K=15 macro matches original {m}")
    for rr in RERANKERS:
        for ds in DATASETS:
            for m in util["macro"]["by_cell"][ds][rr]:
                ok(abs(k15["aggregate"]["by_cell"][ds][rr][m] -
                       util["macro"]["by_cell"][ds][rr][m]) < 1e-12,
                   f"K=15 cell matches original {rr}/{ds}/{m}")

    # Recompute the two strong baselines from cached primary scores at each K.
    for k in BUDGETS:
        kk = int(k)
        stage1_k = max(25, kk)
        for rr in RERANKERS:
            for ds in DATASETS:
                rows = primary[f"{ds}::{rr}"]["queries"]
                two_way, two_stage = [], []
                for row in rows.values():
                    two_way.append(ndcg10(
                        final_order(row, baseline_indices(row, kk)), row["rel"]))
                    two_stage.append(ndcg10(
                        final_order(row, two_stage_indices(
                            row, stage1_k=stage1_k, k=kk)), row["rel"]))
                rec = sweep["by_budget"][k]["aggregate"]["by_cell"][ds][rr]
                ok(abs(sum(two_way) / len(two_way) -
                       rec["policy_two_way_rrf_k15"]) < 1e-9,
                   f"K={k} independent two-way {rr}/{ds}")
                ok(abs(sum(two_stage) / len(two_stage) -
                       rec["policy_two_stage_k15"]) < 1e-9,
                   f"K={k} independent two-stage {rr}/{ds}")

    # Full top-100 policy has a fixed width and therefore a fixed mean across K.
    for m in ("policy_full_mxbai100",):
        vals = [sweep["by_budget"][k]["aggregate"]["macro"][m]
                for k in BUDGETS]
        ok(max(vals) - min(vals) < 1e-12, f"{m} invariant to budget")

    # Each budget's baseline values should be within [0,1].
    for k in BUDGETS:
        for m, v in sweep["by_budget"][k]["aggregate"]["macro"].items():
            ok(-1e-12 <= v <= 1.0 + 1e-12, f"K={k} range {m}")

    print(f"checks={checks} failures={len(failures)}")
    for name in failures[:30]:
        print("FAIL", name)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
