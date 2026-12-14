"""Separate candidate-set and normalization effects for the exact two-stage protocol.

E2 holds the final document scores fixed (z-scores estimated on the full
mxbai top-100) and changes only the candidate set (two-way RRF top-15 vs the
two-stage top-15).  E3 holds the candidate set fixed and changes only the
normalization of mxbai-dense and reranker scores (pool, top-100, stage-1
top-25, min-max, centered, rank-percentile and raw).

All numbers use the full official qrels.  Headline tables average the BGE and
Qwen per-query values, exactly like the E1 artifact; per-reranker tables are
also saved.

Run:
    python scripts/two_stage_axes.py
"""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from depth_analysis_common import ndcg10
from selection_calibration import all_primary
from selection_common import bootstrap, e5_term
from two_stage_selector import (
    DATASETS,
    RERANKERS,
    FINAL_K,
    STAGE1_K,
    baseline_indices,
    stage1_indices,
    support,
    two_stage_indices,
)

VARIANTS = (
    "pool_z",
    "fixed100_z",
    "fixed25_z",
    "minmax_pool",
    "center_pool",
    "rank_pool",
    "raw",
)


def _stats(values):
    values = np.asarray(values, dtype=float)
    return float(values.mean()), float(values.std(ddof=0))


def _z(values, mean=None, sd=None):
    values = np.asarray(values, dtype=float)
    if mean is None:
        mean, sd = _stats(values)
    return (values - mean) / (sd if sd else 1.0)


def score_variant(row, pool, variant, stats_indices=None, e5rank=None):
    """Return final fused scores for ``pool`` under one normalization variant."""
    docs = [str(d) for d in row["docs"]]
    dense = np.asarray(row["dense"], dtype=float)
    rerank = np.asarray(row["rerank"], dtype=float)
    e5rank = {str(d): int(r) for d, r in row["e5rank"].items()} if e5rank is None else e5rank
    if variant == "rank_pool":
        d = dense[pool]
        r = rerank[pool]
        n = max(len(pool) - 1, 1)
        fd = np.argsort(np.argsort(d, kind="mergesort"), kind="mergesort") / n
        fr = np.argsort(np.argsort(r, kind="mergesort"), kind="mergesort") / n
        fused = fd + fr
    elif variant == "raw":
        fused = dense[pool] + rerank[pool]
    elif variant in ("minmax_pool", "center_pool"):
        d = dense[pool]
        r = rerank[pool]
        if variant == "minmax_pool":
            span_d = float(d.max() - d.min())
            span_r = float(r.max() - r.min())
            fd = (d - d.min()) / (span_d if span_d else 1.0)
            fr = (r - r.min()) / (span_r if span_r else 1.0)
        else:
            fd = d - d.mean()
            fr = r - r.mean()
        fused = fd + fr
    else:
        if variant == "pool_z":
            si = list(pool)
        elif variant == "fixed100_z":
            si = list(range(min(100, len(docs))))
        elif variant == "fixed25_z":
            si = list(stage1_indices(row, STAGE1_K)) if stats_indices is None else list(stats_indices)
        else:
            raise ValueError(variant)
        d = dense[pool]
        r = rerank[pool]
        md, sd = _stats(dense[si])
        mr, sr = _stats(rerank[si])
        fused = _z(d, md, sd) + _z(r, mr, sr)
    fused = np.asarray(fused, dtype=float) + e5_term([docs[i] for i in pool], e5rank)
    return fused


def rank_variant(row, pool, variant, stats_indices=None):
    docs = [str(d) for d in row["docs"]]
    fused = score_variant(row, pool, variant, stats_indices=stats_indices)
    order = sorted(range(len(pool)), key=lambda j: (-float(fused[j]), j))
    return [docs[pool[j]] for j in order]


def ndcg_variant(row, pool, variant, stats_indices=None, topk=10):
    return float(ndcg10(rank_variant(row, pool, variant, stats_indices=stats_indices), row["rel"]))


def _mean_ci(values, draws=4000):
    return bootstrap(np.asarray(values, dtype=float), draws=draws)


def _cell(row, qid, base_pool, ts_pool):
    out = {}
    for variant in VARIANTS:
        out[variant] = {
            "baseline": ndcg_variant(row, base_pool, variant),
            "two_stage": ndcg_variant(row, ts_pool, variant),
        }
    return out


def compute(primary, draws=4000):
    result = {
        "protocol": {
            "candidate_universe": "mxbai top-100",
            "baseline_pool": "two-way mxbai+E5 RRF top-15",
            "two_stage_pool": "three-way RRF top-25 -> Z25(mxbai)+P(E5)+P(BM25) top-15",
            "budget": FINAL_K,
            "metric": "nDCG@10 with full official qrels; linear gain",
            "headline_aggregation": "unweighted mean over BGE and Qwen per-query values; macro is unweighted mean over the three dataset means",
            "axes": {
                "candidate_set": "E2: final scores fixed to fixed100_z (both dense and reranker z-scored on the mxbai top-100), change only the candidate pool",
                "normalization": "E3: candidate pool fixed, change only score normalization; variants are pool_z, fixed100_z, fixed25_z, minmax_pool, center_pool, rank_pool, raw",
                "fixed25_z": "dense and reranker z-scores use the 25 documents selected by stage-1 three-way RRF",
                "raw": "no normalization: raw dense + raw reranker + E5 support",
                "rank_pool": "within-pool percentile ranks of dense and reranker, divided by (n-1)",
            },
        },
        "datasets": {},
        "reranker_average": {},
        "axes": {},
        "crosscheck": {},
    }
    allv = {}
    for ds in DATASETS:
        result["datasets"][ds] = {}
        for rr in RERANKERS:
            rows = primary[f"{ds}::{rr}"]["queries"]
            per_query = {}
            arrays = {v: {"baseline": [], "two_stage": []} for v in VARIANTS}
            for qid in sorted(rows):
                row = rows[qid]
                bp = baseline_indices(row)
                tp = two_stage_indices(row)
                c = _cell(row, str(qid), bp, tp)
                per_query[str(qid)] = c
                for v in VARIANTS:
                    arrays[v]["baseline"].append(c[v]["baseline"])
                    arrays[v]["two_stage"].append(c[v]["two_stage"])
                allv.setdefault(ds, {}).setdefault(str(qid), {})[rr] = c
            result["datasets"][ds][rr] = {
                "queries": len(rows),
                "variants": {
                    v: {
                        "baseline": _mean_ci(arrays[v]["baseline"], draws),
                        "two_stage": _mean_ci(arrays[v]["two_stage"], draws),
                    }
                    for v in VARIANTS
                },
                "per_query": per_query,
            }
    # Reranker average and paired difference CIs per dataset/variant.
    for ds in DATASETS:
        result["reranker_average"][ds] = {}
        for v in VARIANTS:
            bvals, tvals = [], []
            for qid, cells in allv[ds].items():
                b = np.mean([cells[rr][v]["baseline"] for rr in RERANKERS])
                t = np.mean([cells[rr][v]["two_stage"] for rr in RERANKERS])
                bvals.append(b)
                tvals.append(t)
            bvals = np.asarray(bvals)
            tvals = np.asarray(tvals)
            result["reranker_average"][ds][v] = {
                "baseline": _mean_ci(bvals, draws),
                "two_stage": _mean_ci(tvals, draws),
                "delta_two_stage_minus_baseline": _mean_ci(tvals - bvals, draws),
            }
    # Global macro means across the three dataset means.
    for v in VARIANTS:
        b = np.mean([result["reranker_average"][ds][v]["baseline"]["mean"] for ds in DATASETS])
        t = np.mean([result["reranker_average"][ds][v]["two_stage"]["mean"] for ds in DATASETS])
        result.setdefault("macro", {}).setdefault(v, {})["baseline"] = float(b)
        result["macro"][v]["two_stage"] = float(t)
        result["macro"][v]["delta"] = float(t - b)

    # E2: fixed final scores, only candidate set changes.
    for ds in DATASETS:
        b = result["reranker_average"][ds]["fixed100_z"]["baseline"]
        t = result["reranker_average"][ds]["fixed100_z"]["two_stage"]
        vals_b = []
        vals_t = []
        for qid, cells in allv[ds].items():
            vals_b.append(np.mean([cells[rr]["fixed100_z"]["baseline"] for rr in RERANKERS]))
            vals_t.append(np.mean([cells[rr]["fixed100_z"]["two_stage"] for rr in RERANKERS]))
        result["axes"].setdefault("E2_candidate_set", {})[ds] = {
            "baseline_fixed100": b,
            "two_stage_fixed100": t,
            "candidate_effect_fixed100": _mean_ci(np.asarray(vals_t) - np.asarray(vals_b), draws),
        }
    # E3: fixed candidate set, only normalization changes.
    result["axes"]["E3_normalization"] = {}
    for ds in DATASETS:
        result["axes"]["E3_normalization"][ds] = {
            "baseline_pool": {
                v: {
                    "ndcg": result["reranker_average"][ds][v]["baseline"],
                    "delta_vs_pool_z": _mean_ci(
                        np.asarray([
                            np.mean([allv[ds][q][rr][v]["baseline"] for rr in RERANKERS])
                            - np.mean([allv[ds][q][rr]["pool_z"]["baseline"] for rr in RERANKERS])
                            for q in allv[ds]
                        ]),
                        draws,
                    ),
                }
                for v in VARIANTS
            },
            "two_stage_pool": {
                v: {
                    "ndcg": result["reranker_average"][ds][v]["two_stage"],
                    "delta_vs_pool_z": _mean_ci(
                        np.asarray([
                            np.mean([allv[ds][q][rr][v]["two_stage"] for rr in RERANKERS])
                            - np.mean([allv[ds][q][rr]["pool_z"]["two_stage"] for rr in RERANKERS])
                            for q in allv[ds]
                        ]),
                        draws,
                    ),
                }
                for v in VARIANTS
            },
        }

    # Exact two-by-two candidate x normalization decomposition using pool_z vs fixed100_z.
    result["axes"]["factorial"] = {"per_dataset": {}, "macro": {}}
    macro_parts = {"candidate_effect": [], "norm_at_baseline": [], "norm_at_two_stage": [], "interaction": [], "total": []}
    for ds in DATASETS:
        def qvals(pool, variant):
            return np.asarray([
                np.mean([allv[ds][q][rr][variant][pool] for rr in RERANKERS])
                for q in allv[ds]
            ])
        b_pool = qvals("baseline", "pool_z")
        t_pool = qvals("two_stage", "pool_z")
        b_fix = qvals("baseline", "fixed100_z")
        t_fix = qvals("two_stage", "fixed100_z")
        total = t_pool - b_pool
        cand = t_fix - b_fix
        norm_b = b_pool - b_fix
        norm_t = t_pool - t_fix
        interaction = norm_t - norm_b
        parts = {
            "candidate_effect": _mean_ci(cand, draws),
            "norm_at_baseline": _mean_ci(norm_b, draws),
            "norm_at_two_stage": _mean_ci(norm_t, draws),
            "interaction": _mean_ci(interaction, draws),
            "total_observed": _mean_ci(total, draws),
        }
        # Exact closure: total = candidate_fixed100 + norm_at_two_stage - norm_at_baseline.
        ident = float(np.max(np.abs(cand + norm_t - norm_b - total))) if len(total) else 0.0
        parts["identity"] = {
            "expression": "candidate_effect + norm_at_two_stage - norm_at_baseline",
            "max_abs_error": ident,
            "ok": bool(ident < 1e-12),
        }
        result["axes"]["factorial"]["per_dataset"][ds] = parts
        for k in macro_parts:
            src = {
                "candidate_effect": cand,
                "norm_at_baseline": norm_b,
                "norm_at_two_stage": norm_t,
                "interaction": interaction,
                "total": total,
            }[k]
            macro_parts[k].append(float(src.mean()))
    for k, vals in macro_parts.items():
        result["axes"]["factorial"]["macro"][k] = float(np.mean(vals))
    fm = result["axes"]["factorial"]["macro"]
    fm["identity"] = {
        "expression": "candidate_effect + norm_at_two_stage - norm_at_baseline",
        "residual": float(fm["candidate_effect"] + fm["norm_at_two_stage"] - fm["norm_at_baseline"] - fm["total"]),
    }

    # Cross-check: variant pool_z baseline/two_stage must reproduce E1 artifacts.
    from two_stage_selector import selection_metrics
    e1 = selection_metrics(primary, draws=100)
    result["crosscheck"] = {
        "e1_baseline_macro": e1["reranker_average"]["macro"]["baseline_ndcg"],
        "e1_two_stage_macro": e1["reranker_average"]["macro"]["two_stage_ndcg"],
        "axes_baseline_macro": result["macro"]["pool_z"]["baseline"],
        "axes_two_stage_macro": result["macro"]["pool_z"]["two_stage"],
        "ok": bool(
            abs(e1["reranker_average"]["macro"]["baseline_ndcg"] - result["macro"]["pool_z"]["baseline"]) < 1e-12
            and abs(e1["reranker_average"]["macro"]["two_stage_ndcg"] - result["macro"]["pool_z"]["two_stage"]) < 1e-12
        ),
    }
    if not result["crosscheck"]["ok"]:
        raise AssertionError("E2/E3 crosscheck against E1 failed")
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="results/analysis/two_stage_axes_20261215.json.gz")
    ap.add_argument("--draws", type=int, default=4000)
    args = ap.parse_args()
    primary = all_primary()
    result = compute(primary, draws=args.draws)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.suffix == ".gz":
        with gzip.open(out, "wt", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False)
    else:
        out.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    print("wrote", out, out.stat().st_size)
    for ds in DATASETS:
        print(ds, "E2 candidate effect fixed100",
              round(result["axes"]["E2_candidate_set"][ds]["candidate_effect_fixed100"]["mean"], 6),
              "total", round(result["reranker_average"][ds]["pool_z"]["delta_two_stage_minus_baseline"]["mean"], 6))
    fm = result["axes"]["factorial"]["macro"]
    print("factorial macro", {k: round(fm[k], 6) for k in ("candidate_effect", "norm_at_baseline", "norm_at_two_stage", "interaction", "total")}, fm.get("identity"))
    print("crosscheck", result["crosscheck"])


if __name__ == "__main__":
    main()
