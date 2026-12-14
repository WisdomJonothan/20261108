"""Independent checks for E7-E12 diagnostics and V1-V4 utility-aware method summaries.

Run from the repository root:
    python scripts/test_utility_analysis.py
"""
from __future__ import annotations

import gzip
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
A = ROOT / "results/analysis"
DATASETS = ("fiqa", "nfcorpus", "scifact")
RERANKERS = ("bge", "qwen")
NQ = {"fiqa": 648, "nfcorpus": 323, "scifact": 300}


def load(name):
    with gzip.open(A / name, "rt", encoding="utf-8") as f:
        return json.load(f)


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs)


def main():
    checks = 0
    failures = []

    def ok(cond, name):
        nonlocal checks
        checks += 1
        if not cond:
            failures.append(name)

    util = load("utility_hypotheses_20261215.json.gz")
    v3 = load("two_round_budget_20261215.json.gz")
    methods = load("utility_aware_methods_20261215.json.gz")
    e1 = load("two_stage_selection_20261215.json.gz")
    e1_macro = e1["reranker_average"]["macro"]

    ok(util["identity"]["max_abs_error"] < 1e-12, "E7-E12 label identity below 1e-12")
    ok(util["protocol"]["K"] == 15, "utility artifact uses K=15")
    for rr in RERANKERS:
        for ds in DATASETS:
            cell = util["results"][rr]["cells"][ds]
            ok(cell["label_identity"]["max_abs_error"] < 1e-12,
               f"{rr}/{ds} exchange decomposition identity")
            ok(len(util["results"][rr]["query_ids"][ds]) == NQ[ds],
               f"{rr}/{ds} complete query coverage")
            for key in ("e7_relevance_diagnostics", "component_diagnostics", "A_direct", "C_decomposed"):
                ok(key in cell, f"{rr}/{ds} has {key}")

    # Baselines in the utility artifact must agree with E1.
    for rr in RERANKERS:
        for ds in DATASETS:
            uq = util["results"][rr]["per_query_ndcg"][ds]
            b = mean(uq["policy_two_way_rrf_k15"])
            t = mean(uq["policy_two_stage_k15"])
            eb = e1["datasets"][ds][rr]["baseline"]["mean"]
            et = e1["datasets"][ds][rr]["two_stage"]["mean"]
            ok(abs(b - eb) < 1e-9, f"{rr}/{ds} utility baseline matches E1")
            ok(abs(t - et) < 1e-9, f"{rr}/{ds} utility two-stage matches E1")

    # E7 eta^2 diagnostics are in [0, 1], with joint >= single components.
    for rr in RERANKERS:
        for ds in DATASETS:
            e7 = util["results"][rr]["cells"][ds]["e7_relevance_diagnostics"]
            for key in ("eta2_incoming_relevance", "eta2_removed_relevance", "eta2_joint_relevance"):
                ok(0.0 <= e7[key] <= 1.0, f"{rr}/{ds} {key} in [0,1]")
            ok(e7["eta2_joint_relevance"] + 1e-12 >= e7["eta2_incoming_relevance"],
               f"{rr}/{ds} joint eta2 >= incoming")
            ok(e7["eta2_joint_relevance"] + 1e-12 >= e7["eta2_removed_relevance"],
               f"{rr}/{ds} joint eta2 >= removed")

    # E8 component diagnostics: expected signs and low linear predictability.
    for rr in RERANKERS:
        for ds in DATASETS:
            cd = util["results"][rr]["cells"][ds]["component_diagnostics"]
            ok(set(cd) == {"new", "removed", "shared"}, f"{rr}/{ds} E8 has three components")
            ok(cd["new"]["truth_mean"] >= -1e-12 and cd["removed"]["truth_mean"] <= 1e-12,
               f"{rr}/{ds} E8 component signs")
            ok(cd["new"]["spearman"] < 0.15, f"{rr}/{ds} E8 new weak linear signal")

    # E11: per-document utility selector is below whole-set oracle.
    for rr in RERANKERS:
        for ds in DATASETS:
            c = util["results"][rr]["cells"][ds]
            ok(c["e11_per_doc_utility"]["mean_selected_ndcg"] <
               c["e11_whole_set_oracle"]["mean_selected_ndcg"],
               f"{rr}/{ds} E11 per-doc below oracle")

    # V3: full coverage and preserved baselines.
    ok(v3["feature_names"] and len(v3["feature_names"]) == 66, "V3 has 66 features")
    for rr in RERANKERS:
        for ds in DATASETS:
            rec = v3["results"][rr]["datasets"][ds]
            ok(rec["n_queries"] == NQ[ds], f"{rr}/{ds} V3 full coverage")
            es = e1["datasets"][ds][rr]
            ok(abs(mean(rec["per_query"]["two_way"]) -
                   es["baseline"]["mean"]) < 1e-9, f"{rr}/{ds} V3 two-way matches E1")
            ok(abs(mean(rec["per_query"]["two_stage"]) - es["two_stage"]["mean"]) < 1e-9,
               f"{rr}/{ds} V3 two-stage matches E1")
            ok(max(rec["per_query"]["common_n"]) <= 15, f"{rr}/{ds} V3 common cap")
            ok(mean(rec["per_query"]["greedy_oracle"]) + 1e-12 >=
               mean(rec["per_query"]["with_ce"]), f"{rr}/{ds} V3 oracle >= learned")
    ok(abs(v3["reranker_average"]["macro"]["baseline_two_way"] -
           e1_macro["baseline_ndcg"]) < 1e-12, "V3 macro baseline matches E1")
    ok(abs(v3["reranker_average"]["macro"]["two_stage"] -
           e1_macro["two_stage_ndcg"]) < 1e-12, "V3 macro two-stage matches E1")

    # V1-V4 summary and target flags, honestly negative.
    ok(methods["protocol"]["K"] == 15, "summary K=15")
    ok(methods["v4_decision"]["status"] == "skipped", "V4 recorded as skipped")
    ok(methods["macro"]["v1_per_doc_utility"] < methods["macro"]["policy_two_stage_k15"],
       "V1 below two-stage")
    ok(methods["macro"]["v3_with_ce"] < methods["macro"]["policy_two_stage_k15"],
       "V3 below two-stage")
    ok(abs(methods["macro"]["v3_with_ce"] - methods["macro"]["v3_no_ce"]) < 1e-3,
       "V3 CE feature near-zero effect")
    t2 = methods["targets"]["v2_decomposed_local_exchange"]
    ok(abs(t2["diff_vs_two_stage"] - 0.0008455147379036188) < 1e-12,
       "V2 macro diff vs two-stage")
    ok(not t2["passes_min_same_budget"], "V2 misses +0.003 target")
    ok(t2["passes_k100_min"], "V2 within K100 tolerance")
    ok(t2["passes_reduction_75pct"], "V2 85% rerank reduction")
    ok(t2["severe_regression_relative_reduction"] >= 0.10,
       "V2 reduces severe regressions >=10%")
    ok(t2["passes_severe_reduction_10pct"], "V2 severe flag true")
    for m in ("v1_per_doc_utility", "v2_decomposed_local_exchange", "v3_with_ce"):
        ok(all(k in methods["targets"][m] for k in ("diff_vs_two_stage", "diff_vs_k100_full_rerank")),
           f"{m} has target diagnostics")

    print(f"checks={checks} failures={len(failures)}")
    for name in failures:
        print("FAIL", name)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
