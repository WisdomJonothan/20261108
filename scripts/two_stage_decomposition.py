"""Per-document nDCG@10 decomposition for two-stage candidate selection.

For each query compare the standard two-way RRF top-15 (baseline) and the
two-stage top-15 selection under the exact final fusion protocol.  For every
relevant document (qrels grade > 0), its contribution to nDCG@10 is

    gain(d) * discount(final_rank(d)) / IDCG(q)

with discount zero outside the final top-10.  Contributions are partitioned
into:
  * new       : relevant d in the two-stage candidate set but not baseline
  * removed   : relevant d in the baseline candidate set but not two-stage
  * shared    : relevant d in both candidate sets (rank change only)

By linearity, new + removed + shared == nDCG_two_stage - nDCG_baseline for
every query; the script asserts this identity to 1e-12.  Reported headline
numbers average BGE and Qwen per-query results (matching the user table),
while BGE-only and Qwen-only decompositions are saved separately.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from depth_analysis_common import dcg, ndcg10
from selection_calibration import all_primary
from two_stage_selector import (
    DATASETS,
    RERANKERS,
    baseline_indices,
    final_order,
    two_stage_indices,
)

USER_DECOMPOSITION = {
    "new": 0.01017,
    "removed": -0.00396,
    "shared": -0.00383,
    "total": 0.00238,
    "shared_by_dataset": {"fiqa": -0.00473, "nfcorpus": -0.00442, "scifact": -0.00233},
    "improved": 150,
    "degraded": 212,
    "unchanged": 909,
    "same_relevant_set_queries": 1032,
    "same_relevant_set_contribution_to_macro": -0.00212,
}


def _discount(rank: int) -> float:
    return 1.0 / float(np.log2(rank + 1)) if 0 < rank <= 10 else 0.0


def _summary(values) -> dict:
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return {"n": 0}
    q = np.percentile(arr, [0, 10, 25, 50, 75, 90, 100])
    return {
        "n": int(arr.size),
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=0)),
        "min": float(q[0]),
        "p10": float(q[1]),
        "p25": float(q[2]),
        "median": float(q[3]),
        "p75": float(q[4]),
        "p90": float(q[5]),
        "max": float(q[6]),
        "nonzero": int(np.count_nonzero(arr)),
    }


def decompose(row: dict) -> dict:
    """Exact per-query decomposition using final rankings of each pool."""
    base_pool = baseline_indices(row)
    ts_pool = two_stage_indices(row)
    base_order = final_order(row, base_pool)
    ts_order = final_order(row, ts_pool)
    rel = {str(d): int(g) for d, g in row["rel"].items()}
    ideal = sorted(rel.values(), reverse=True)[:10]
    idcg = dcg(ideal)
    if idcg == 0:
        return {
            "base_ndcg": 0.0, "two_stage_ndcg": 0.0, "delta": 0.0,
            "new": 0.0, "removed": 0.0, "shared": 0.0, "total": 0.0,
            "base_relevant_set": [], "two_stage_relevant_set": [],
            "new_relevant": [], "removed_relevant": [], "shared_relevant": [],
            "identity_error": 0.0,
        }
    base_rank = {d: i + 1 for i, d in enumerate(base_order)}
    ts_rank = {d: i + 1 for i, d in enumerate(ts_order)}
    base_set = {str(row["docs"][i]) for i in base_pool}
    ts_set = {str(row["docs"][i]) for i in ts_pool}
    base_rel = {d for d in base_set if rel.get(d, 0) > 0}
    ts_rel = {d for d in ts_set if rel.get(d, 0) > 0}
    new_rel = sorted(ts_rel - base_rel)
    removed_rel = sorted(base_rel - ts_rel)
    shared_rel = sorted(base_rel & ts_rel)
    contrib = {"new": 0.0, "removed": 0.0, "shared": 0.0}
    for d in new_rel:
        contrib["new"] += rel[d] * _discount(ts_rank.get(d, 0)) / idcg
    for d in removed_rel:
        contrib["removed"] -= rel[d] * _discount(base_rank.get(d, 0)) / idcg
    for d in shared_rel:
        a = rel[d] * _discount(base_rank.get(d, 0)) / idcg
        b = rel[d] * _discount(ts_rank.get(d, 0)) / idcg
        contrib["shared"] += b - a
    total = contrib["new"] + contrib["removed"] + contrib["shared"]
    b = ndcg10(base_order, rel)
    t = ndcg10(ts_order, rel)
    identity_error = abs(total - (t - b))
    return {
        "base_ndcg": float(b),
        "two_stage_ndcg": float(t),
        "delta": float(t - b),
        "new": float(contrib["new"]),
        "removed": float(contrib["removed"]),
        "shared": float(contrib["shared"]),
        "total": float(total),
        "identity_error": float(identity_error),
        "base_relevant_set": sorted(base_rel),
        "two_stage_relevant_set": sorted(ts_rel),
        "new_relevant": new_rel,
        "removed_relevant": removed_rel,
        "shared_relevant": shared_rel,
        "same_relevant_set": bool(base_rel == ts_rel),
        "base_relevant_count": len(base_rel),
        "two_stage_relevant_count": len(ts_rel),
        "gained_relevant_count": len(new_rel),
        "lost_relevant_count": len(removed_rel),
        "shared_relevant_count": len(shared_rel),
    }


def decomposition_metrics(primary: dict) -> dict:
    result = {
        "protocol": {
            "baseline": "two-way mxbai+E5 RRF top-15",
            "two_stage": "three-way RRF top-25 -> Z_25(mxbai)+P(E5)+P(BM25) top-15",
            "final_fusion": "Z_15(mxbai)+Z_15(reranker)+P(E5), no BM25",
            "metric": "nDCG@10 with full official qrels; linear gain",
            "contributions": "new (relevant entering two-stage pool), removed (relevant leaving baseline pool), shared (relevant in both; rank change)",
            "headline": "mean of BGE and Qwen per-query results; both rerankers are saved separately",
            "identity_required": "new+removed+shared == two_stage_ndcg-baseline_ndcg per query",
        },
        "per_dataset": {},
        "reranker_average": {},
        "query_outcomes": {},
        "same_relevant_set": {},
        "examples": {},
        "identity": {"max_abs_error": 0.0, "checked_queries": 0, "failures": 0},
        "user_table_check": {"targets": USER_DECOMPOSITION, "checks": {}},
    }
    all_q = {}
    max_err = 0.0
    n_checked = 0
    failures = 0
    for ds in DATASETS:
        result["per_dataset"][ds] = {}
        for rr in RERANKERS:
            rows = primary[f"{ds}::{rr}"]["queries"]
            per_query = {}
            arrays = {k: [] for k in ("new", "removed", "shared", "total", "delta", "base_ndcg", "two_stage_ndcg")}
            for qid in sorted(rows):
                row = rows[qid]
                d = decompose(row)
                d["qid"] = str(qid)
                per_query[str(qid)] = d
                for k in arrays:
                    arrays[k].append(d[k])
                err = abs(d["identity_error"])
                max_err = max(max_err, err)
                n_checked += 1
                if err > 1e-12:
                    failures += 1
                all_q.setdefault(ds, {}).setdefault(str(qid), {})[rr] = d
            result["per_dataset"][ds][rr] = {
                "queries": len(rows),
                "means": {k: float(np.mean(v)) for k, v in arrays.items()},
                "distributions": {k: _summary(v) for k, v in arrays.items()},
                "counts": {
                    "base_relevant_total": int(sum(d["base_relevant_count"] for d in per_query.values())),
                    "two_stage_relevant_total": int(sum(d["two_stage_relevant_count"] for d in per_query.values())),
                    "gained_total": int(sum(d["gained_relevant_count"] for d in per_query.values())),
                    "lost_total": int(sum(d["lost_relevant_count"] for d in per_query.values())),
                },
                "per_query": per_query,
            }
    # Per-reranker macro means across datasets.
    macro = {}
    for rr in RERANKERS:
        macro[rr] = {
            k: float(np.mean([result["per_dataset"][ds][rr]["means"][k] for ds in DATASETS]))
            for k in ("new", "removed", "shared", "total", "delta", "base_ndcg", "two_stage_ndcg")
        }
    # Reranker average of cell-level means.
    for ds in DATASETS:
        result["reranker_average"][ds] = {
            k: float(np.mean([result["per_dataset"][ds][rr]["means"][k] for rr in RERANKERS]))
            for k in ("new", "removed", "shared", "total", "delta", "base_ndcg", "two_stage_ndcg")
        }
    result["reranker_average"]["macro"] = {
        k: float(np.mean([macro[rr][k] for rr in RERANKERS]))
        for k in ("new", "removed", "shared", "total", "delta", "base_ndcg", "two_stage_ndcg")
    }

    # Query outcomes and same-relevant-set subset using the two-reranker average.
    improved = degraded = unchanged = same_n = 0
    same_contrib = 0.0
    per_ds_outcomes = {}
    for ds in DATASETS:
        imp = deg = eq = same_d = 0
        n = len(all_q[ds])
        for qid, cells in all_q[ds].items():
            mean_delta = float(np.mean([cells[rr]["delta"] for rr in RERANKERS]))
            if mean_delta > 0:
                imp += 1
                improved += 1
            elif mean_delta < 0:
                deg += 1
                degraded += 1
            else:
                eq += 1
                unchanged += 1
            if all(cells[rr]["same_relevant_set"] for rr in RERANKERS):
                same_n += 1
                same_d += 1
                same_contrib += mean_delta / (3.0 * n)
        per_ds_outcomes[ds] = {"queries": n, "improved": imp, "degraded": deg, "unchanged": eq, "same_relevant_set": same_d}
    result["query_outcomes"] = {
        "improved": improved,
        "degraded": degraded,
        "unchanged": unchanged,
        "per_dataset": per_ds_outcomes,
    }
    result["same_relevant_set"] = {
        "queries": same_n,
        "contribution_to_macro_average": float(same_contrib),
        "description": "BGE and Qwen candidate pools contain exactly the same marked-relevant document set; contribution sums mean delta/(3*n_dataset) over these queries.",
    }

    # Examples requested by the 2026-12-15 user analysis.
    for ds in DATASETS:
        if ds != "fiqa":
            continue
        for qid in ("9556", "4188"):
            if qid not in all_q[ds]:
                continue
            result["examples"][qid] = {}
            for rr in RERANKERS:
                d = all_q[ds][qid][rr]
                row = primary[f"{ds}::{rr}"]["queries"][qid]
                bp = baseline_indices(row)
                tp = two_stage_indices(row)
                border = final_order(row, bp)
                torder = final_order(row, tp)
                rel = row["rel"]
                result["examples"][qid][rr] = {
                    "relevant_docs": [str(x) for x, g in rel.items() if int(g) > 0],
                    "baseline_final_ranks": {str(x): (border.index(x) + 1 if x in border else None)
                                             for x, g in rel.items() if int(g) > 0},
                    "two_stage_final_ranks": {str(x): (torder.index(x) + 1 if x in torder else None)
                                             for x, g in rel.items() if int(g) > 0},
                    "decomposition": {k: d[k] for k in ("new", "removed", "shared", "total", "delta")},
                }

    result["identity"]["max_abs_error"] = float(max_err)
    result["identity"]["checked_queries"] = int(n_checked)
    result["identity"]["failures"] = int(failures)
    if failures:
        raise AssertionError(f"{failures}/{n_checked} queries failed additive identity (max error {max_err})")

    # Verify the published decomposition table (5-decimal rounding).
    m = result["reranker_average"]["macro"]
    avg_shared = {ds: result["reranker_average"][ds]["shared"] for ds in DATASETS}
    checks = {
        "new": (m["new"], USER_DECOMPOSITION["new"]),
        "removed": (m["removed"], USER_DECOMPOSITION["removed"]),
        "shared": (m["shared"], USER_DECOMPOSITION["shared"]),
        "total": (m["total"], USER_DECOMPOSITION["total"]),
    }
    for ds in DATASETS:
        checks[f"shared.{ds}"] = (avg_shared[ds], USER_DECOMPOSITION["shared_by_dataset"][ds])
    checks["improved"] = (improved, USER_DECOMPOSITION["improved"])
    checks["degraded"] = (degraded, USER_DECOMPOSITION["degraded"])
    checks["unchanged"] = (unchanged, USER_DECOMPOSITION["unchanged"])
    checks["same_relevant_set_queries"] = (same_n, USER_DECOMPOSITION["same_relevant_set_queries"])
    checks["same_relevant_set_contribution"] = (float(same_contrib), USER_DECOMPOSITION["same_relevant_set_contribution_to_macro"])
    for name, (got, want) in checks.items():
        if name in ("improved", "degraded", "unchanged", "same_relevant_set_queries"):
            ok = int(got) == int(want)
        elif name.startswith("same_relevant"):
            ok = abs(float(got) - float(want)) <= 6e-5
        else:
            ok = abs(float(got) - float(want)) <= 6e-5
        result["user_table_check"]["checks"][name] = {
            "got": float(got) if isinstance(got, (float, np.floating)) else got,
            "target": want,
            "ok": bool(ok),
        }
        if not ok:
            raise AssertionError(f"decomposition target mismatch {name}: got {got}, want {want}")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="results/analysis/two_stage_decomposition_20261215.json")
    args = parser.parse_args()
    primary = all_primary()
    result = decomposition_metrics(primary)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")
    print("wrote", out, "bytes", out.stat().st_size)
    print("macro", {k: round(v, 6) for k, v in result["reranker_average"]["macro"].items()})
    print("identity", result["identity"])
    print("outcomes", result["query_outcomes"])
    print("same_set", result["same_relevant_set"])
    print("checks", {k: v["ok"] for k, v in result["user_table_check"]["checks"].items()})


if __name__ == "__main__":
    main()
