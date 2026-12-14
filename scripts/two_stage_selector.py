"""Fixed-budget two-stage candidate selection (2026-12-15 protocol).

Protocol
--------
Candidate universe: the first-stage mxbai top-100 documents.  E5 and BM25
provide extra rankings on a truncated top-100 basis (a missing rank contributes
zero to reciprocal-rank fusion).

1. Stage 1: standard three-way RRF over mxbai, E5 and BM25; keep only the
   top 25 documents.
2. Stage 2: on those 25 documents compute

       S2(d) = Z_25(s_M(d)) + P(r_E(d)) + P(r_B(d))
       P(r)  = 20 / (19 + r)   for r <= 100, else 0

   and keep the top 15.  The mxbai z-score is fitted *on the 25 documents*.
3. Only those 15 documents are scored by the reranker (BGE or Qwen).  The
   final ranking uses

       S_final(d) = Z_15(s_M(d)) + Z_15(s_CE(d)) + P(r_E(d))

   with both z-scores fitted on the final 15.  BM25 support is *not* included
   in the final fusion.  nDCG@10 is computed with the full official qrels.

The baseline is the standard two-way (mxbai+E5) RRF top-15 selection under
the same final fusion.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from depth_analysis_common import dcg, ndcg10
from selection_calibration import all_primary
from selection_common import bootstrap, e5_term, top_indices_by_score, triple_rrf_scores, two_way_rrf_scores

STAGE1_K = 25
FINAL_K = 15
RRF_K = 60
DATASETS = ("fiqa", "nfcorpus", "scifact")
RERANKERS = ("bge", "qwen")

# Values in the 2026-12-15 user table.  They are reproduced by averaging the
# BGE and Qwen per-query results; BGE-only / Qwen-only numbers are also saved.
USER_TARGETS = {
    "baseline_ndcg": {"fiqa": 0.48785, "nfcorpus": 0.40626, "scifact": 0.77269},
    "two_stage_ndcg": {"fiqa": 0.49297, "nfcorpus": 0.40576, "scifact": 0.77521},
    "relevant_counts": {"fiqa": 956, "nfcorpus": 1225, "scifact": 313},
    "gained_relevant": {"fiqa": 61, "nfcorpus": 109, "scifact": 7},
    "lost_relevant": {"fiqa": 63, "nfcorpus": 112, "scifact": 2},
}


def support(rank: int) -> float:
    """P(r) = 20/(19+r) for r <= 100; missing/deeper ranks contribute zero."""
    return 20.0 / (19.0 + rank) if 0 < rank <= 100 else 0.0


def _support_vector(docs, ranks):
    return np.asarray([support(int(ranks[d])) if d in ranks else 0.0 for d in docs], dtype=float)


def stage1_indices(row: dict, k: int = STAGE1_K) -> list[int]:
    docs = [str(d) for d in row["docs"]]
    e5rank = {str(d): int(r) for d, r in row["e5rank"].items()}
    bmrank = {str(d): int(r) for d, r in row["bmrank"].items()}
    scores = triple_rrf_scores(docs, e5rank, bmrank)
    return top_indices_by_score(scores, k, list(range(min(100, len(docs)))))


def two_stage_indices(row: dict, stage1_k: int = STAGE1_K, k: int = FINAL_K) -> list[int]:
    """Return indices into row['docs'] selected by the exact two-stage rule."""
    docs = [str(d) for d in row["docs"]]
    dense = np.asarray(row["dense"], dtype=float)
    e5rank = {str(d): int(r) for d, r in row["e5rank"].items()}
    bmrank = {str(d): int(r) for d, r in row["bmrank"].items()}
    s1 = stage1_indices(row, stage1_k)
    md = dense[s1]
    sd = float(md.std(ddof=0))
    z = (md - float(md.mean())) / (sd if sd else 1.0)
    s2 = (
        z
        + _support_vector([docs[i] for i in s1], e5rank)
        + _support_vector([docs[i] for i in s1], bmrank)
    )
    order = sorted(range(len(s1)), key=lambda j: (-float(s2[j]), j))[:k]
    return [s1[j] for j in order]


def baseline_indices(row: dict, k: int = FINAL_K) -> list[int]:
    """Standard two-way mxbai+E5 RRF top-k over mxbai top-100."""
    docs = [str(d) for d in row["docs"]]
    e5rank = {str(d): int(r) for d, r in row["e5rank"].items()}
    scores = two_way_rrf_scores(docs, e5rank)
    return top_indices_by_score(scores, k, list(range(min(100, len(docs)))))


def final_order(row: dict, pool: list[int]) -> list[str]:
    """Full final ranking for a selected pool (z fitted inside the pool)."""
    docs = [str(d) for d in row["docs"]]
    dense = np.asarray(row["dense"], dtype=float)
    rerank = np.asarray(row["rerank"], dtype=float)
    e5rank = {str(d): int(r) for d, r in row["e5rank"].items()}
    pool = list(pool)
    md = dense[pool]
    mr = rerank[pool]
    sd_d = float(md.std(ddof=0))
    sd_r = float(mr.std(ddof=0))
    fused = (md - float(md.mean())) / (sd_d if sd_d else 1.0)
    fused = fused + (mr - float(mr.mean())) / (sd_r if sd_r else 1.0)
    fused = fused + e5_term([docs[i] for i in pool], e5rank)
    order = np.argsort(-fused, kind="stable")
    return [docs[pool[j]] for j in order]


def pool_ndcg_from_pool(row: dict, pool: list[int]) -> float:
    return ndcg10(final_order(row, pool), row["rel"])


def _ranks_for_relevant(order: list[str], rel: dict[str, int]) -> dict:
    rank = {d: i + 1 for i, d in enumerate(order)}
    return {d: int(rank.get(d, 0)) for d, g in rel.items() if int(g) > 0}


def selection_metrics(primary: dict, draws: int = 4000) -> dict:
    """Evaluate the baseline and two-stage selections for all primary cells."""
    result = {
        "protocol": {
            "candidate_universe": "mxbai top-100",
            "stage1": "three-way RRF top-25 (missing E5/BM25 ranks contribute 0)",
            "stage2": "Z_25(mxbai dense) + P(E5 rank) + P(BM25 rank) top-15; P(r)=20/(19+r), r<=100",
            "rerank_budget": FINAL_K,
            "final_fusion": "Z_15(mxbai dense) + Z_15(reranker) + P(E5 rank), no BM25 term",
            "metric": "nDCG@10 with full official qrels, linear gain",
            "macro_aggregation": "unweighted mean of the three dataset means",
            "metric_identity": (
                "The 2026-12-15 user table is reproduced to 5 decimals only after "
                "averaging the BGE and Qwen per-query results (the table itself "
                "says the two rerankers are averaged). BGE-only and Qwen-only "
                "numbers are listed separately in this artifact."
            ),
        },
        "constants": {"stage1_k": STAGE1_K, "k": FINAL_K, "rrf_k": RRF_K},
        "datasets": {},
        "examples": {},
        "user_target_check": {"targets": USER_TARGETS, "checks": {}},
    }
    avg_query_values = {}
    for rr in RERANKERS:
        for ds in DATASETS:
            rows = primary[f"{ds}::{rr}"]["queries"]
            per_query = {}
            deltas = []
            base_vals = []
            ts_vals = []
            total_counts = {"baseline_relevant": 0, "two_stage_relevant": 0, "gained": 0, "lost": 0}
            for qid in sorted(rows):
                row = rows[qid]
                base_pool = baseline_indices(row)
                ts_pool = two_stage_indices(row)
                base_order = final_order(row, base_pool)
                ts_order = final_order(row, ts_pool)
                b = ndcg10(base_order, row["rel"])
                t = ndcg10(ts_order, row["rel"])
                delta = t - b
                rel = row["rel"]
                base_set = {str(row["docs"][i]) for i in base_pool}
                ts_set = {str(row["docs"][i]) for i in ts_pool}
                base_rel = {d for d in base_set if rel.get(d, 0) > 0}
                ts_rel = {d for d in ts_set if rel.get(d, 0) > 0}
                gained = len(ts_rel - base_rel)
                lost = len(base_rel - ts_rel)
                total_counts["baseline_relevant"] += len(base_rel)
                total_counts["two_stage_relevant"] += len(ts_rel)
                total_counts["gained"] += gained
                total_counts["lost"] += lost
                per_query[qid] = {
                    "baseline_ndcg@10": float(b),
                    "two_stage_ndcg@10": float(t),
                    "delta": float(delta),
                    "baseline_relevant_count": len(base_rel),
                    "two_stage_relevant_count": len(ts_rel),
                    "gained_relevant": gained,
                    "lost_relevant": lost,
                    "shared_relevant": len(base_rel & ts_rel),
                    "same_relevant_set": base_rel == ts_rel,
                    "baseline_pool": [str(row["docs"][i]) for i in base_pool],
                    "two_stage_pool": [str(row["docs"][i]) for i in ts_pool],
                }
                base_vals.append(b)
                ts_vals.append(t)
                deltas.append(delta)
                avg_query_values.setdefault(ds, {}).setdefault(qid, []).append(delta)
                if ds == "fiqa" and qid in ("9556", "4188"):
                    rel_docs = [d for d, g in rel.items() if int(g) > 0]
                    result["examples"].setdefault(qid, {}).setdefault(rr, {})[ "relevant_docs"] = rel_docs
                    result["examples"][qid][rr]["baseline_ranks"] = {
                        d: (_ranks_for_relevant(base_order, rel).get(d, 0)) for d in rel_docs
                    }
                    result["examples"][qid][rr]["two_stage_ranks"] = {
                        d: (_ranks_for_relevant(ts_order, rel).get(d, 0)) for d in rel_docs
                    }
            bstat = bootstrap(base_vals)
            tstat = bootstrap(ts_vals)
            dstat = bootstrap(deltas, draws=draws)
            cell = {
                "queries": len(rows),
                "baseline": {**bstat, "ndcg@10": bstat["mean"]},
                "two_stage": {**tstat, "ndcg@10": tstat["mean"]},
                "delta": dstat,
                "counts": total_counts,
                "per_query": per_query,
            }
            result["datasets"].setdefault(ds, {})[rr] = cell
    # Macro averages per reranker and the two-reranker average used by the user table.
    combined = {}
    for ds in DATASETS:
        # Means under the two rerankers are averaged cell-wise; identical to averaging query-level values.
        base_mean = float(np.mean([result["datasets"][ds][rr]["baseline"]["mean"] for rr in RERANKERS]))
        ts_mean = float(np.mean([result["datasets"][ds][rr]["two_stage"]["mean"] for rr in RERANKERS]))
        bge_cell = result["datasets"][ds]["bge"]
        qwen_cell = result["datasets"][ds]["qwen"]
        combined[ds] = {
            "baseline_ndcg": base_mean,
            "two_stage_ndcg": ts_mean,
            "delta_ndcg": ts_mean - base_mean,
            "counts": bge_cell["counts"],
            "bge_baseline_ndcg": bge_cell["baseline"]["mean"],
            "bge_two_stage_ndcg": bge_cell["two_stage"]["mean"],
            "bge_delta": bge_cell["delta"]["mean"],
            "qwen_baseline_ndcg": qwen_cell["baseline"]["mean"],
            "qwen_two_stage_ndcg": qwen_cell["two_stage"]["mean"],
            "qwen_delta": qwen_cell["delta"]["mean"],
        }
    combined_macro = {
        "baseline_ndcg": float(np.mean([combined[ds]["baseline_ndcg"] for ds in DATASETS])),
        "two_stage_ndcg": float(np.mean([combined[ds]["two_stage_ndcg"] for ds in DATASETS])),
    }
    combined_macro["delta_ndcg"] = combined_macro["two_stage_ndcg"] - combined_macro["baseline_ndcg"]
    result["reranker_average"] = {"datasets": combined, "macro": combined_macro}

    # Query-level outcomes using the two-reranker average nDCG delta.
    improved = degraded = unchanged = same_count = 0
    same_contrib_macro = 0.0
    per_dataset_outcomes = {}
    for ds in DATASETS:
        imp_d = deg_d = eq_d = same_d = 0
        n = len(primary[f"{ds}::bge"]["queries"])
        for qid, deltas in avg_query_values[ds].items():
            mean_delta = float(np.mean(deltas))
            if mean_delta > 0:
                improved += 1
                imp_d += 1
            elif mean_delta < 0:
                degraded += 1
                deg_d += 1
            else:
                unchanged += 1
                eq_d += 1
            q_per_query = result["datasets"][ds]["bge"]["per_query"][qid]
            if q_per_query["same_relevant_set"]:
                same_count += 1
                same_d += 1
                same_contrib_macro += mean_delta / (3.0 * n)
        per_dataset_outcomes[ds] = {
            "queries": n,
            "improved": imp_d,
            "degraded": deg_d,
            "unchanged": eq_d,
            "same_relevant_set_queries": same_d,
        }
    result["query_outcomes_two_reranker_average"] = {
        "improved": improved,
        "degraded": degraded,
        "unchanged": unchanged,
        "same_relevant_set_queries": same_count,
        "same_relevant_set_contribution_to_macro": same_contrib_macro,
        "per_dataset": per_dataset_outcomes,
    }

    # Reproduce the user's published table to rounding precision.  Fail loudly
    # rather than silently emitting a protocol mismatch.
    for ds in DATASETS:
        c = combined[ds]
        cell_checks = {
            "baseline_ndcg": [c["baseline_ndcg"], USER_TARGETS["baseline_ndcg"][ds]],
            "two_stage_ndcg": [c["two_stage_ndcg"], USER_TARGETS["two_stage_ndcg"][ds]],
            "relevant_count": [c["counts"]["two_stage_relevant"], USER_TARGETS["relevant_counts"][ds]],
            "gained": [c["counts"]["gained"], USER_TARGETS["gained_relevant"][ds]],
            "lost": [c["counts"]["lost"], USER_TARGETS["lost_relevant"][ds]],
        }
        ok = True
        for name, (got, want) in cell_checks.items():
            if name.endswith("ndcg"):
                good = abs(float(got) - float(want)) <= 6e-5
            else:
                good = int(got) == int(want)
            ok = ok and good
            result["user_target_check"]["checks"][f"{ds}.{name}"] = {
                "got": got, "target": want, "ok": bool(good)
            }
        if not ok:
            raise AssertionError(f"two-stage target mismatch for {ds}: {result['user_target_check']['checks']}")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="results/analysis/two_stage_selection_20261215.json")
    parser.add_argument("--draws", type=int, default=4000)
    args = parser.parse_args()
    primary = all_primary()
    result = selection_metrics(primary, draws=args.draws)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")
    print("wrote", out, "bytes", out.stat().st_size)
    for ds in DATASETS:
        c = result["reranker_average"]["datasets"][ds]
        print(ds, "baseline", round(c["baseline_ndcg"], 6), "two_stage", round(c["two_stage_ndcg"], 6),
              "count", c["counts"]["two_stage_relevant"], "gained", c["counts"]["gained"],
              "lost", c["counts"]["lost"])
    m = result["reranker_average"]["macro"]
    print("macro", {k: round(v, 6) for k, v in m.items()})
    print("outcomes", result["query_outcomes_two_reranker_average"])


if __name__ == "__main__":
    main()
