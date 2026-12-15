"""Summarize V1--V4 utility-aware fixed-budget selectors and targets.

Reads the E7--E12 diagnostic artifact and the V3 two-round artifact.  V1 is the
per-document utility selector (trained on sampled exchange utility labels), V2
is the decomposed local-exchange selector (greedy selection of the best
one-swap change under separate new/removed/shared predictions), and V3 is the
two-round common-set first, learned fill policy.  V4 (set encoder) is only
trained when V1--V3 show a positive signal; the decision is recorded here.
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from selection_common import stratified_bootstrap  # noqa: E402

DATASETS = ("fiqa", "nfcorpus", "scifact")
RERANKERS = ("bge", "qwen")
K = 15
SEED = 20261215

V1 = "e11_per_doc_utility"
V2 = "C_decomposed"
V3 = "v3_with_ce"
V3_NO_CE = "v3_no_ce"

UTIL_METHODS = {
    "v1_per_doc_utility": V1,
    "v2_decomposed_local_exchange": V2,
    "e11_whole_set_ridge_initial": "e11_whole_set_ridge_initial",
    "e11_whole_set_ridge_partial": "e11_whole_set_ridge_partial",
    "e11_whole_set_oracle": "e11_whole_set_oracle",
    "policy_two_way_rrf_k15": "policy_two_way_rrf_k15",
    "policy_two_stage_k15": "policy_two_stage_k15",
    "policy_three_way_rrf_k15": "policy_three_way_rrf_k15",
    "policy_sequential_k15": "policy_sequential_k15",
    "policy_full_mxbai100": "policy_full_mxbai100",
    "policy_linear_fusion_lodo": "policy_linear_fusion_lodo",
    "policy_dense_top15": "policy_dense_top15",
    "policy_e5_top15": "policy_e5_top15",
    "policy_bm25_top15": "policy_bm25_top15",
    "local_oracle_swap": "local_oracle_swap",
    "local_rule_rrf2_top": "local_rule_rrf2_top",
    "local_rule_rrf3_top": "local_rule_rrf3_top",
    "local_rule_bm25_top": "local_rule_bm25_top",
    "local_rule_true_relevance_top": "local_rule_true_relevance_top",
    "A_direct": "A_direct",
    "B_direct": "B_direct",
    "C_direct": "C_direct",
    "C_decomposed": "C_decomposed",
}

BASELINES = (
    "policy_two_way_rrf_k15", "policy_two_stage_k15",
    "policy_three_way_rrf_k15", "policy_sequential_k15",
    "policy_linear_fusion_lodo",
)


def load_json_gz(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)


def _utility_vectors(util):
    """Return {rr: {ds: {method: {qid: value}}}}."""
    out = {}
    for rr in RERANKERS:
        out[rr] = {}
        for ds in DATASETS:
            qids = util["results"][rr]["query_ids"][ds]
            vecs = {}
            for name, src in UTIL_METHODS.items():
                vals = util["results"][rr]["per_query_ndcg"][ds][src]
                vecs[name] = {str(q): float(v) for q, v in zip(qids, vals)}
            out[rr][ds] = vecs
    return out


def _v3_vectors(v3):
    out = {}
    for rr in RERANKERS:
        out[rr] = {}
        for ds in DATASETS:
            pq = v3["results"][rr]["datasets"][ds]["per_query"]
            qids = [str(q) for q in pq["qid"]]
            vecs = {}
            for name, src in (("v3_with_ce", "with_ce"), ("v3_no_ce", "no_ce"),
                              ("v3_greedy_oracle", "greedy_oracle"),
                              ("_v3check_two_way", "two_way"),
                              ("_v3check_two_stage", "two_stage")):
                vecs[name] = {q: float(v) for q, v in zip(qids, pq[src])}
            out[rr][ds] = vecs
    return out


def _align_and_avg(vectors):
    """Average BGE and Qwen per query, then mean per dataset and macro."""
    methods = sorted(set().union(*[
        set(vectors[rr][ds].keys())
        for rr in RERANKERS for ds in DATASETS
    ]))
    per_query = {m: {} for m in methods}
    per_ds = {m: {} for m in methods}
    for ds in DATASETS:
        # all methods share query ids within a reranker/dataset
        all_qids = sorted(vectors[RERANKERS[0]][ds][next(iter(vectors[RERANKERS[0]][ds]))])
        for m in methods:
            vals = []
            for q in all_qids:
                vv = []
                for rr in RERANKERS:
                    if m in vectors[rr][ds] and q in vectors[rr][ds][m]:
                        vv.append(vectors[rr][ds][m][q])
                if len(vv) == len(RERANKERS):
                    vals.append(float(np.mean(vv)))
            per_query[m][ds] = {q: float(np.mean([
                vectors[rr][ds][m][q] for rr in RERANKERS
                if m in vectors[rr][ds] and q in vectors[rr][ds][m]
            ])) for q in all_qids}
            per_ds[m][ds] = float(np.mean(vals)) if vals else None
    macro = {m: float(np.mean([per_ds[m][d] for d in DATASETS]))
             for m in methods if all(per_ds[m][d] is not None for d in DATASETS)}
    return methods, per_query, per_ds, macro


def _diff(vectors, a, b):
    """Paired query difference; dataset-stratified, equal-dataset macro CI."""
    out = {"per_dataset": {}, "macro": {}, "bootstrap": {}}
    diffs = {}
    for ds in DATASETS:
        qids = sorted(set(vectors[a][ds]) & set(vectors[b][ds]))
        d = [vectors[a][ds][q] - vectors[b][ds][q] for q in qids]
        diffs[ds] = np.asarray(d, dtype=float)
        out["per_dataset"][ds] = float(np.mean(d)) if d else None
    out["macro"] = float(np.mean([float(diffs[ds].mean()) for ds in DATASETS]))
    out["bootstrap"] = stratified_bootstrap(diffs, draws=10000, seed=SEED)
    out["bootstrap"]["per_dataset_means"] = {
        ds: float(diffs[ds].mean()) for ds in DATASETS
    }
    return out


def _targets(per_query, macro, method):
    """Check the user's quantitative target criteria (honest flags)."""
    baseline = "policy_two_stage_k15"
    k100 = "policy_full_mxbai100"
    bdiff = float(macro[method] - macro[baseline])
    kdiff = float(macro[method] - macro[k100])
    # severe regression relative to full K100, threshold 0.10 nDCG points;
    # dataset-equal weighting, matching the macro estimand used elsewhere.
    rates_m, rates_b, rates_m5, rates_b5 = {}, {}, {}, {}
    for ds in DATASETS:
        qids = sorted(set(per_query[method][ds]) & set(per_query[k100][ds]))
        m = np.asarray([per_query[method][ds][q] - per_query[k100][ds][q] for q in qids], float)
        b = np.asarray([per_query["policy_two_way_rrf_k15"][ds][q] - per_query[k100][ds][q]
                        for q in qids], float)
        rates_m[ds] = float((m <= -0.10).mean())
        rates_b[ds] = float((b <= -0.10).mean())
        rates_m5[ds] = float((m <= -0.05).mean())
        rates_b5[ds] = float((b <= -0.05).mean())
    severe_m = float(np.mean([rates_m[ds] for ds in DATASETS]))
    severe_b = float(np.mean([rates_b[ds] for ds in DATASETS]))
    red10 = ((severe_b - severe_m) / severe_b) if severe_b > 0 else None
    severe_m5 = float(np.mean([rates_m5[ds] for ds in DATASETS]))
    severe_b5 = float(np.mean([rates_b5[ds] for ds in DATASETS]))
    red5 = ((severe_b5 - severe_m5) / severe_b5) if severe_b5 > 0 else None
    return {
        "baseline_for_targets": baseline,
        "diff_vs_bm25_single_swap": float(macro[method] - macro["local_rule_bm25_top"]),
        "strongest_observed_baseline_including_swap": max(macro[x] for x in (*BASELINES, "local_rule_bm25_top")),
        "strongest_prespecified_baseline": max(
            (macro[x] for x in BASELINES), default=None
        ),
        "diff_vs_two_stage": bdiff,
        "diff_vs_k100_full_rerank": kdiff,
        "target_min_same_budget": 0.003,
        "target_ideal_same_budget": 0.008,
        "passes_min_same_budget": bool(bdiff >= 0.003),
        "target_k100_min": -0.003,
        "passes_k100_min": bool(kdiff >= -0.003),
        "passes_k100_ideal": bool(kdiff >= 0.0),
        "rerank_docs_k15": K,
        "rerank_fraction_reduction_vs_k100": (100 - K) / 100.0,
        "passes_reduction_75pct": bool((100 - K) / 100.0 >= 0.75),
        "severe_regression_threshold": 0.10,
        "severe_regression_rate_method": severe_m,
        "severe_regression_rate_two_way_k15": severe_b,
        "severe_regression_rate_method_by_dataset": rates_m,
        "severe_regression_rate_two_way_k15_by_dataset": rates_b,
        "severe_regression_relative_reduction": red10,
        "passes_severe_reduction_10pct": (
            bool(red10 >= 0.10) if red10 is not None else False
        ),
        "severe_regression_threshold_05": 0.05,
        "severe_regression_rate_method_05": severe_m5,
        "severe_regression_rate_two_way_k15_05": severe_b5,
        "severe_regression_relative_reduction_05": red5,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--utility", type=Path, required=True)
    ap.add_argument("--v3", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    util = load_json_gz(args.utility)
    v3 = load_json_gz(args.v3)
    uvecs = _utility_vectors(util)
    vvecs = _v3_vectors(v3)
    vectors = {}
    for rr in RERANKERS:
        vectors[rr] = {}
        for ds in DATASETS:
            d = dict(uvecs[rr][ds])
            d.update(vvecs[rr][ds])
            vectors[rr][ds] = d
    for ds in DATASETS:
        ref = set(vectors["bge"][ds]["policy_two_way_rrf_k15"])
        for rr in RERANKERS:
            for name, values in vectors[rr][ds].items():
                if not ref or set(values) != ref or not np.isfinite(list(values.values())).all():
                    raise ValueError(f"{ds}/{rr}/{name}: invalid or unpaired query scores")
    methods, per_query, per_ds, macro = _align_and_avg(vectors)
    # comparisons for the three proposed variants against targets/baselines
    comp = {}
    for m in ("v1_per_doc_utility", "v2_decomposed_local_exchange",
              "v3_with_ce", "v3_no_ce", "v3_greedy_oracle"):
        for b in ("policy_two_stage_k15", "policy_two_way_rrf_k15",
                  "policy_full_mxbai100", "policy_three_way_rrf_k15",
                  "e11_whole_set_ridge_initial", "local_rule_bm25_top"):
            if m in macro and b in macro:
                comp[f"{m}_minus_{b}"] = _diff(per_query, m, b)
    targets = {m: _targets(per_query, macro, m)
               for m in ("v1_per_doc_utility", "v2_decomposed_local_exchange",
                         "v3_with_ce", "v3_no_ce")}
    v4_decision = {
        "method": "V4 set encoder",
        "status": "skipped",
        "reason": (
            "No V1/V2/V3 variant reaches a positive significant gain over the "
            "prespecified same-budget reference (two-stage K15) or the min +0.003 "
            "target; per the protocol V4 is only trained if an earlier signal exists."
        ),
    }
    payload = {
        "protocol": {
            "K": K, "datasets": list(DATASETS), "rerankers": list(RERANKERS),
            "v1": "per-document utility top-15 selector (sampled exchange labels)",
            "v2": "decomposed local-exchange selector (new/removed/shared models, one swap)",
            "v3": "two-round: common-set first-round rerank, learned fill of remaining slots",
            "v4": "set encoder (conditional; skipped because no earlier method showed signal)",
            "targets_note": "severe regression is defined per query vs full mxbai top-100 rerank; threshold 0.10 and 0.05 nDCG points.",
        },
        "per_dataset_reranker": {
            rr: {ds: {m: float(np.mean(list(vectors[rr][ds][m].values()))) for m in methods}
                 for ds in DATASETS}
            for rr in RERANKERS
        },
        "macro": {m: macro[m] for m in methods},
        "per_dataset_reranker_average": per_ds,
        "comparisons": comp,
        "targets": targets,
        "v4_decision": v4_decision,
        "per_query": {
            m: {ds: per_query[m][ds] for ds in DATASETS} for m in methods
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.out, "wt", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=True, sort_keys=True)
    print(json.dumps({
        "macro_proposed_and_baselines": {m: macro[m] for m in (
            "policy_two_way_rrf_k15", "policy_two_stage_k15",
            "policy_full_mxbai100", "v1_per_doc_utility",
            "v2_decomposed_local_exchange", "v3_with_ce", "v3_no_ce",
            "v3_greedy_oracle") if m in macro},
        "targets": targets,
        "v4": v4_decision,
    }, indent=2))


if __name__ == "__main__":
    main()
