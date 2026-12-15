"""E6 per-query / per-document oracle references for K15 selection.

All metrics use nDCG@10 with linear gains and the full official qrels ideal
DCG.  Candidate universe is the mxbai top-100 pooled report, evaluated
separately for BGE and Qwen rerankers.

References:
* fixed policies: two-way RRF K15 (baseline), exact two-stage K15, and full
  mxbai top-100 reranking under the final fusion (z over 100 + E5 support);
* ``fixed100_exact_K{k}``: exact dynamic-programming optimum for selecting k
  documents when final fusion uses z-scores and E5 support fitted on the full
  100 documents (a fixed-scale oracle).  The optimum can deliberately skip a
  high-scoring irrelevant document so a lower-scoring relevant document enters
  the top-10.  We report both the fixed-scale nDCG and the nDCG obtained after
  re-evaluating the oracle-chosen pool with the exact within-pool fusion;
* ``best_policy_oracle`` and ``best_budget_oracle``: per-query maxima over the
  listed policies/budgets (hindsight upper bounds, not deployable selectors);
* ``ideal_pool_ceiling``: maximum nDCG@10 achievable by *any* ranking of the
  mxbai top-100 candidate pool, using the qrel labels directly.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from depth_analysis_common import dcg, ndcg10  # noqa: E402
from selection_calibration import all_primary  # noqa: E402
from selection_common import bootstrap, e5_term  # noqa: E402
from two_stage_selector import (  # noqa: E402
    baseline_indices,
    final_order,
    stage1_indices,
    two_stage_indices,
)

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ("fiqa", "nfcorpus", "scifact")
RERANKERS = ("bge", "qwen")
BUDGETS = (10, 15, 25, 40, 100)


def zscore(values):
    values = np.asarray(values, dtype=float)
    sd = float(values.std(ddof=0))
    return (values - float(values.mean())) / (sd if sd else 1.0)


def fixed100_scores(row):
    docs = [str(d) for d in row["docs"]]
    dense = np.asarray(row["dense"], dtype=float)
    rerank = np.asarray(row["rerank"], dtype=float)
    return zscore(dense) + zscore(rerank) + e5_term(docs, row["e5rank"])


def exact_fixed_score_selection(scores, gains, k, topk=10):
    """Exact DP: choose k docs; rank by fixed score; maximize DCG@topk.

    Processing is in fixed-score order.  State is the number of documents
    selected so far.  Selecting a document at selected-position t contributes
    gain/log2(t+2) while t < topk.  Returns the selected indices in score
    order.  ``k == len(scores)`` selects everything.
    """
    n = len(scores)
    order = sorted(range(n), key=lambda i: (-float(scores[i]), i))
    neg = -1.0e100
    dp = np.full(k + 1, neg)
    dp[0] = 0.0
    parents = []
    for idx in order:
        ndp = np.full(k + 1, neg)
        par = [None] * (k + 1)
        gain = float(gains[idx])
        for t in range(0, k + 1):
            if dp[t] <= neg / 2:
                continue
            # Skip.
            if dp[t] > ndp[t]:
                ndp[t] = dp[t]
                par[t] = (t, False)
            # Select.
            if t < k:
                add = gain / math.log2(t + 2) if t < topk else 0.0
                value = dp[t] + add
                if value > ndp[t + 1]:
                    ndp[t + 1] = value
                    par[t + 1] = (t, True)
        dp = ndp
        parents.append(par)
    selected_positions = []
    t = k
    for step in range(len(order) - 1, -1, -1):
        prev, take = parents[step][t]
        if take:
            selected_positions.append(order[step])
        t = prev
    selected_positions.reverse()
    return selected_positions


def fixed_score_ndcg(scores, selected, docs, rel, topk=10):
    """nDCG@10 for selected docs ranked by fixed score; full-qrels ideal."""
    selected = sorted(selected, key=lambda i: (-float(scores[i]), i))[:topk]
    gains = [float(rel.get(docs[i], 0)) for i in selected]
    ideal = sorted((float(g) for g in rel.values()), reverse=True)[:topk]
    denom = dcg(ideal)
    return dcg(gains) / denom if denom else 0.0


def pool_ndcg(row, pool):
    return ndcg10(final_order(row, pool), row["rel"])


def ideal_pool_ceiling(row):
    docs = [str(d) for d in row["docs"]]
    rel = row["rel"]
    gains = sorted((float(rel.get(d, 0)) for d in docs), reverse=True)[:10]
    # ndcg10's denominator is the full-qrels ideal DCG.
    denom = dcg(sorted((float(g) for g in rel.values()), reverse=True)[:10])
    return dcg(gains) / denom if denom else 0.0


def evaluate_cell(rows, reranker):
    per_query = []
    for qid in sorted(rows):
        row = rows[qid]
        docs = [str(d) for d in row["docs"]]
        if len(docs) < 100:
            continue
        rel = {str(d): int(g) for d, g in row["rel"].items()}
        gains = [rel.get(d, 0) for d in docs]
        dense = np.asarray(row["dense"], dtype=float)
        rerank = np.asarray(row["rerank"], dtype=float)

        two_way = baseline_indices(row, 15)
        two_stage = two_stage_indices(row, 25, 15)
        stage1_25 = stage1_indices(row, 25)
        fixed = fixed100_scores(row)

        metrics = {
            "two_way_rrf_k15": pool_ndcg(row, two_way),
            "two_stage_k15": pool_ndcg(row, two_stage),
            "three_way_rrf_k25": pool_ndcg(row, stage1_25),
            "full_mxbai100": pool_ndcg(row, list(range(100))),
            "ideal_pool_ceiling": ideal_pool_ceiling(row),
        }
        selections = {
            "two_way_rrf_k15": two_way,
            "two_stage_k15": two_stage,
            "three_way_rrf_k25": stage1_25,
            "full_mxbai100": list(range(100)),
        }
        for k in BUDGETS:
            selected = exact_fixed_score_selection(fixed, gains, k)
            selections[f"fixed100_exact_K{k}"] = selected
            metrics[f"fixed100_exact_K{k}_fixed_nDCG"] = fixed_score_ndcg(
                fixed, selected, docs, rel
            )
            metrics[f"fixed100_exact_K{k}_subset_nDCG"] = pool_ndcg(row, selected)

        policy_keys = [
            "two_way_rrf_k15",
            "two_stage_k15",
            "three_way_rrf_k25",
            "full_mxbai100",
        ] + [f"fixed100_exact_K{k}_subset_nDCG" for k in BUDGETS]
        metrics["best_policy_oracle"] = max(metrics[key] for key in policy_keys)
        budget_keys = [
            f"fixed100_exact_K{k}_fixed_nDCG" for k in BUDGETS
        ]
        metrics["best_budget_fixed_oracle"] = max(metrics[key] for key in budget_keys)
        per_query.append(
            {
                "qid": qid,
                "metrics": metrics,
                "oracle_selections": {
                    f"K{k}": [docs[i] for i in selections[f"fixed100_exact_K{k}"]]
                    for k in BUDGETS
                },
                "two_stage_docs": [docs[i] for i in two_stage],
                "two_way_docs": [docs[i] for i in two_way],
                "headroom_ideal": metrics["ideal_pool_ceiling"] - metrics["two_stage_k15"],
                "headroom_oracle_K15": metrics["fixed100_exact_K15_subset_nDCG"]
                - metrics["two_stage_k15"],
                "headroom_full100": metrics["full_mxbai100"] - metrics["two_stage_k15"],
                "headroom_best_policy": metrics["best_policy_oracle"]
                - metrics["two_stage_k15"],
            }
        )

    summary = {"queries": len(per_query), "reranker": reranker}
    keys = [
        "two_way_rrf_k15",
        "two_stage_k15",
        "three_way_rrf_k25",
        "full_mxbai100",
        "ideal_pool_ceiling",
        "fixed100_exact_K10_fixed_nDCG",
        "fixed100_exact_K15_fixed_nDCG",
        "fixed100_exact_K25_fixed_nDCG",
        "fixed100_exact_K40_fixed_nDCG",
        "fixed100_exact_K100_fixed_nDCG",
        "fixed100_exact_K10_subset_nDCG",
        "fixed100_exact_K15_subset_nDCG",
        "fixed100_exact_K25_subset_nDCG",
        "fixed100_exact_K40_subset_nDCG",
        "fixed100_exact_K100_subset_nDCG",
        "best_policy_oracle",
        "best_budget_fixed_oracle",
    ]
    for key in keys:
        summary[key] = float(np.mean([q["metrics"][key] for q in per_query]))
    for key in (
        "headroom_ideal",
        "headroom_oracle_K15",
        "headroom_full100",
        "headroom_best_policy",
    ):
        vals = [q[key] for q in per_query]
        summary[key] = float(np.mean(vals))
        summary[key + "_queries_positive"] = int(sum(v > 1e-12 for v in vals))
    # Paired bootstrap for the two most important gaps.
    for label, key in (
        ("oracle_K15_minus_two_stage", "headroom_oracle_K15"),
        ("full100_minus_two_stage", "headroom_full100"),
    ):
        summary[label] = bootstrap(
            [q[key] for q in per_query], draws=2000, seed=20261215
        )
    return {"summary": summary, "per_query": per_query}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--out", type=Path, default=ROOT / "results/analysis/oracle_reference_20261215.json.gz"
    )
    args = ap.parse_args()
    primary = all_primary()
    result = {
        "protocol": {
            "candidate_universe": "mxbai top-100",
            "metric": "nDCG@10, linear gains, full qrels ideal DCG",
            "final_fusion": "Z_pool(mxbai dense)+Z_pool(reranker)+P(r_E5), no BM25",
            "fixed100_oracle": (
                "DP chooses exactly K documents under z-scores and E5 support "
                "computed over all 100; ranking is by that fixed score. "
                "subset_nDCG re-evaluates the chosen pool with exact within-pool z fusion."
            ),
            "fixed100_K100": "all 100 selected; identical to full_mxbai100",
            "ideal_pool_ceiling": "any ranking of the mxbai top-100 pool, using qrel labels directly",
            "oracle_warning": "best_policy/best_budget oracle values use per-query hindsight and are not deployable",
        },
        "datasets": {},
        "reranker_average": {},
    }
    for ds in DATASETS:
        result["datasets"][ds] = {}
        for rr in RERANKERS:
            cell_key = f"{ds}::{rr}"
            rows = primary[cell_key]["queries"]
            cell = evaluate_cell(rows, rr)
            result["datasets"][ds][rr] = cell
            print(ds, rr, json.dumps(cell["summary"]["two_stage_k15"]))
    # Average the scalar summaries over rerankers.
    macro_keys = list(result["datasets"][DATASETS[0]][RERANKERS[0]]["summary"])
    overall = {}
    for ds in DATASETS:
        avg = {}
        for key in macro_keys:
            if key in ("queries", "reranker"):
                continue
            value = result["datasets"][ds]["bge"]["summary"].get(key)
            if isinstance(value, dict):
                continue
            vals = [
                result["datasets"][ds][rr]["summary"].get(key)
                for rr in RERANKERS
                if isinstance(result["datasets"][ds][rr]["summary"].get(key), (int, float))
            ]
            if len(vals) == 2:
                avg[key] = float(np.mean(vals))
        for label, short, headroom_key in (
            ("oracle_K15_minus_two_stage", "oracle_K15_minus_two_stage", "headroom_oracle_K15"),
            ("full100_minus_two_stage", "full100_minus_two_stage", "headroom_full100"),
        ):
            # Pair the two rerankers per query before bootstrapping; averaging
            # CI endpoints is not a valid reranker-average interval.
            maps = {}
            for rr in RERANKERS:
                maps[rr] = {
                    str(q["qid"]): float(q[headroom_key])
                    for q in result["datasets"][ds][rr]["per_query"]
                }
            common = sorted(set(maps[RERANKERS[0]]) & set(maps[RERANKERS[1]]))
            paired = np.asarray([
                (maps[RERANKERS[0]][q] + maps[RERANKERS[1]][q]) / 2.0
                for q in common
            ], dtype=float)
            avg[short] = bootstrap(paired.tolist(), draws=10000, seed=20261215)
        result["reranker_average"][ds] = avg

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.out, "wt", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, separators=(",", ":"))
    compact = {
        ds: {
            rr: {
                k: result["datasets"][ds][rr]["summary"][k]
                for k in (
                    "two_stage_k15",
                    "fixed100_exact_K15_subset_nDCG",
                    "full_mxbai100",
                    "ideal_pool_ceiling",
                    "best_policy_oracle",
                    "headroom_oracle_K15",
                    "gap_to_ideal",
                )
                if k in result["datasets"][ds][rr]["summary"]
            }
            for rr in RERANKERS
        }
        for ds in DATASETS
    }
    print(json.dumps(compact, indent=2))


if __name__ == "__main__":
    main()
