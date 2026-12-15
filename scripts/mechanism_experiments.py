#!/usr/bin/env python3
"""Third-phase mechanism experiments M1, M3 and M4.

M1 varies the visible depths of the BM25 and E5 first-stage rank lists while
keeping the mxbai top-100 candidate universe fixed.  It compares standard,
boundary-corrected and weight-controlled RRF at each depth for direct K15 and
for the two-stage 25->15 selector.

M3 varies the number of single-document swaps (m=0..15) starting from the
two-way RRF K15 set, under six candidate-introduction strategies.

M4 collects document-level diagnostics for the BM25 single-swap baseline:
whether the incoming doc was missing from E5 top-100, its mxbai/BM25/E5 ranks,
whether it enters the final top-10, and whether the removed doc was relevant.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import random
import sys
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import truncation_mechanism as tm  # noqa: E402
from selection_calibration import all_primary  # noqa: E402
from selection_common import (  # noqa: E402
    stratified_bootstrap,
    triple_rrf_scores,
    two_way_rrf_scores,
)

DATASETS = tm.DATASETS
RERANKERS = tm.RERANKERS
K = tm.K
SEED = tm.SEED
VISIBLE_DEPTHS = (10, 20, 25, 30, 50, 75, 100)
SWAP_COUNTS = (0, 1, 2, 3, 5, 8, 10, 15)
RULES = ("bm25_top", "mxbai_top", "e5_top", "rrf3_top", "random", "boundary_rrf_top")


def _macro_from_cell(cell_means):
    """cell_means[rr][ds] -> reranker averaged dataset means and macro."""
    out = {}
    for ds in DATASETS:
        vals = []
        for rr in RERANKERS:
            vals.append(cell_means[rr][ds])
        out[ds] = float(np.mean(vals))
    out["macro"] = float(np.mean([out[ds] for ds in DATASETS]))
    return out


def evaluate_m1(primary):
    results = {axis: {} for axis in ("bm25", "e5", "both")}
    for axis in ("bm25", "e5", "both"):
        by_cell = {}
        for rr in RERANKERS:
            by_cell[rr] = {}
            for ds in DATASETS:
                rows = primary[f"{ds}::{rr}"]["queries"]
                qids = sorted(rows)
                rec = {(L, mode, pol): [] for L in VISIBLE_DEPTHS
                       for mode in ("standard", "boundary", "weight_control")
                       for pol in ("direct", "two_stage")}
                for q in qids:
                    row = rows[q]
                    for L in VISIBLE_DEPTHS:
                        vb = L if axis in ("bm25", "both") else 100
                        ve = L if axis in ("e5", "both") else 100
                        for mode in ("standard", "boundary", "weight_control"):
                            direct, ts = tm.direct_two_stage(
                                row, mode=mode, cutoff=vb, visible_bm25=vb, visible_e5=ve
                            )
                            rec[(L, mode, "direct")].append(
                                float(tm.pool_ndcg_from_pool(row, direct))
                            )
                            rec[(L, mode, "two_stage")].append(
                                float(tm.pool_ndcg_from_pool(row, ts))
                            )
                by_cell[rr][ds] = rec
        axes_out = {}
        for L in VISIBLE_DEPTHS:
            axes_out[str(L)] = {}
            for mode in ("standard", "boundary", "weight_control"):
                axes_out[str(L)][mode] = {"direct": {}, "two_stage": {}}
                for pol in ("direct", "two_stage"):
                    cm = {rr: {} for rr in RERANKERS}
                    for rr in RERANKERS:
                        for ds in DATASETS:
                            arr = by_cell[rr][ds][(L, mode, pol)]
                            cm[rr][ds] = float(np.mean(arr))
                    axes_out[str(L)][mode][pol] = {rr: dict(cm[rr]) for rr in RERANKERS}
                    axes_out[str(L)][mode][pol]["macro"] = _macro_from_cell(cm)["macro"]
                    axes_out[str(L)][mode][pol]["by_dataset_macro"] = _macro_from_cell(cm)
        results[axis] = axes_out
    return {
        "protocol": {
            "candidate_universe": "mxbai top-100",
            "K": 15, "stage1_k": 25,
            "visible_depths": list(VISIBLE_DEPTHS),
            "axes": {
                "bm25": "Vary BM25 visible depth L; E5 visible depth fixed at 100",
                "e5": "Vary E5 visible depth L; BM25 visible depth fixed at 100",
                "both": "Both BM25 and E5 visible depths set to L",
            },
            "scoring": "Mxbai term unchanged; rank terms beyond the visible depth or absent contribute 0",
            "modes": {
                "standard": "missing=0; raw=1/(60+r)",
                "boundary": "raw - 1/(60+visible_bm25+1) for visible rank; missing=0",
                "weight_control": "(1 - 61/(60+visible_bm25+1))*raw for visible rank; missing=0",
            },
            "stage2_note": "Stage-2 z(dense)+P(E5)+P(BM25) and final fusion use full stored ranks and are unchanged; visible depth only alters the first-stage term",
            "aggregation": "per-cell mean over queries; reranker average; equal dataset macro",
        },
        "by_dataset_reranker": results,
    }


def _swap_sequence(row, m, rule, rng):
    docs = [str(d) for d in row["docs"]]
    rel = {str(d): int(g) for d, g in row["rel"].items()}
    dense = np.asarray(row["dense"], float)
    e5rank = {str(d): int(r) for d, r in row["e5rank"].items()}
    bmrank = {str(d): int(r) for d, r in row["bmrank"].items()}
    rrf2 = two_way_rrf_scores(docs, e5rank)
    rrf3 = triple_rrf_scores(docs, e5rank, bmrank)
    # boundary-corrected three-way RRF candidate ranking
    boundary = []
    for i, d in enumerate(docs):
        s = 1.0 / (60.0 + i + 1)
        if d in e5rank:
            s += 1.0 / (60.0 + e5rank[d])
        if d in bmrank:
            s += 1.0 / (60.0 + bmrank[d]) - 1.0 / 161.0
        boundary.append(s)
    boundary = np.asarray(boundary, float)
    base = tm.baseline_indices(row, K)
    m = min(m, len(base))
    # Remove the m weakest documents from the ORIGINAL base set, and add m
    # distinct outsiders.  An iterative "remove current weakest" loop would
    # immediately discard the just-added outsider (it has rrf2=0), so m>1
    # would silently repeat the m=1 swap.
    removed = sorted(base, key=lambda i: (float(rrf2[i]), i))[:m]
    keep = [i for i in base if i not in set(removed)]
    outsiders = [i for i in range(100) if i not in set(base)]
    if rule == "bm25_top":
        added = sorted(outsiders, key=lambda i: (bmrank.get(docs[i], 10000), i))[:m]
    elif rule == "mxbai_top":
        added = sorted(outsiders, key=lambda i: i)[:m]
    elif rule == "e5_top":
        added = sorted(outsiders, key=lambda i: (e5rank.get(docs[i], 10000), i))[:m]
    elif rule == "rrf3_top":
        added = sorted(outsiders, key=lambda i: (-float(rrf3[i]), i))[:m]
    elif rule == "random":
        added = rng.sample(outsiders, m)
    elif rule == "boundary_rrf_top":
        added = sorted(outsiders, key=lambda i: (-float(boundary[i]), i))[:m]
    else:
        raise ValueError(rule)
    return keep + added


def evaluate_m3(primary):
    per_cell = {rr: {} for rr in RERANKERS}
    for rr in RERANKERS:
        for ds in DATASETS:
            rows = primary[f"{ds}::{rr}"]["queries"]
            qids = sorted(rows)
            rec = {(rule, m): [] for rule in RULES for m in SWAP_COUNTS}
            for qid in qids:
                row = rows[qid]
                for rule in RULES:
                    # deterministic per-query stream for random strategy
                    rng = random.Random(zlib.crc32(f"{qid}:{ds}:{rr}".encode()) ^ SEED)
                    # simulate in increasing order once per rule
                    for m in SWAP_COUNTS:
                        # Random removal/addition sequence: reseed per m so
                        # m=0 and nested behavior are deterministic; for
                        # non-random rules the pool is the same nested sequence.
                        rng_m = random.Random(zlib.crc32(f"{qid}:{ds}:{rr}".encode()) ^ SEED)
                        if rule == "random":
                            pool = _swap_sequence(row, m, rule, rng_m)
                        else:
                            pool = _swap_sequence(row, m, rule, rng_m)
                        rec[(rule, m)].append(float(tm.pool_ndcg_from_pool(row, pool)))
            per_cell[rr][ds] = rec
    out = {"by_cell": {}, "macro": {}, "bootstrap": {}}
    for rule in RULES:
        out["by_cell"][rule] = {}
        out["macro"][rule] = {}
        for m in SWAP_COUNTS:
            cm = {rr: {ds: float(np.mean(per_cell[rr][ds][(rule, m)])) for ds in DATASETS}
                  for rr in RERANKERS}
            out["by_cell"][rule][str(m)] = cm
            out["macro"][rule][str(m)] = _macro_from_cell(cm)
        # macro paired bootstrap vs base m=0, rerankers averaged per query
        base_arr = {}
        for ds in DATASETS:
            bv = np.asarray([(per_cell["bge"][ds][(rule, 0)][i] + per_cell["qwen"][ds][(rule, 0)][i]) / 2.0
                             for i in range(len(per_cell["bge"][ds][(rule, 0)]))], float)
            base_arr[ds] = bv
        for m in SWAP_COUNTS:
            if m == 0:
                continue
            arrs = {}
            for ds in DATASETS:
                sv = np.asarray([(per_cell["bge"][ds][(rule, m)][i] + per_cell["qwen"][ds][(rule, m)][i]) / 2.0
                                 for i in range(len(per_cell["bge"][ds][(rule, m)]))], float)
                arrs[ds] = sv - base_arr[ds]
            out["bootstrap"][f"{rule}_m{m}_vs_m0"] = stratified_bootstrap(arrs, draws=10000, seed=SEED)
    # flat per-macro table
    flat = {}
    for m in SWAP_COUNTS:
        flat[str(m)] = {rule: out["macro"][rule][str(m)]["macro"] for rule in RULES}
    return {
        "protocol": {
            "base": "two-way mxbai+E5 RRF top-15",
            "removal": "remove the m weakest docs from the original two-way RRF K15 set (lowest two-way RRF score); add m distinct outsiders ranked by the rule",
            "rules": {
                "bm25_top": "best BM25 rank among outsiders",
                "mxbai_top": "best mxbai rank (smallest index) among outsiders",
                "e5_top": "best E5 rank among outsiders",
                "rrf3_top": "highest standard three-way RRF score among outsiders",
                "random": "uniform random outsider, deterministic per-query seed",
                "boundary_rrf_top": "highest boundary-corrected three-way RRF score among outsiders",
            },
            "swap_counts": list(SWAP_COUNTS),
            "K": 15,
            "aggregation": "reranker average per query; dataset mean; equal dataset macro",
            "bootstrap": "paired macro difference vs m=0, stratified by dataset, 10000 draws",
        },
        "macro_table": flat,
        **out,
    }


def evaluate_m4(primary, f4_artifact=None):
    """Document-level composition of the BM25 single-swap baseline."""
    per_cell = {rr: {} for rr in RERANKERS}
    unique = {}
    for rr in RERANKERS:
        for ds in DATASETS:
            rows = primary[f"{ds}::{rr}"]["queries"]
            qids = sorted(rows)
            vals = [tm.eval_swap(rows[q], "bm25_top") for q in qids]
            rec = {
                "n_queries": len(vals),
                "j_e5_missing": int(sum(v["j_e5_missing"] for v in vals)),
                "j_relevant": int(sum(v["j_relevant"] for v in vals)),
                "j_enters_top10": int(sum(v["j_in_top10"] for v in vals)),
                "removed_doc_relevant": int(sum(v["e_relevant"] for v in vals)),
                "removed_doc_top10": int(sum(v["e_was_top10"] for v in vals)),
                "j_mxbai_rank_mean": float(np.mean([v["j_mxbai_rank"] for v in vals])),
                "j_mxbai_rank_median": float(np.median([v["j_mxbai_rank"] for v in vals])),
                "j_bm25_rank_mean": float(np.mean([v["j_bm25_rank"] for v in vals if v["j_bm25_rank"] is not None])) if any(v["j_bm25_rank"] is not None for v in vals) else None,
                "j_bm25_rank_median": float(np.median([v["j_bm25_rank"] for v in vals if v["j_bm25_rank"] is not None])) if any(v["j_bm25_rank"] is not None for v in vals) else None,
                "j_e5_rank_mean": float(np.mean([v["j_e5_rank"] for v in vals if v["j_e5_rank"] is not None])) if any(v["j_e5_rank"] is not None for v in vals) else None,
                "j_e5_rank_median": float(np.median([v["j_e5_rank"] for v in vals if v["j_e5_rank"] is not None])) if any(v["j_e5_rank"] is not None for v in vals) else None,
                "gains": float(np.mean([v["new"] for v in vals])),
                "losses": float(np.mean([v["removed"] for v in vals])),
                "shared": float(np.mean([v["shared"] for v in vals])),
                "identity_max_abs_error": float(max(v["identity_error"] for v in vals)),
            }
            per_cell[rr][ds] = rec
            if rr == RERANKERS[0]:
                # unique per query across rerankers (same selection; rerankers
                # change nDCG/final order but the chosen and removed docs do not)
                unique[ds] = {q: v for q, v in zip(qids, vals)}
    # aggregate unique query counts
    all_unique = {}
    for ds in DATASETS:
        vals = list(unique[ds].values())
        all_unique[ds] = {
            "n_queries": len(vals),
            "j_e5_missing": int(sum(v["j_e5_missing"] for v in vals)),
            "j_relevant": int(sum(v["j_relevant"] for v in vals)),
            "j_enters_top10": int(sum(v["j_in_top10"] for v in vals)),
            "removed_doc_relevant": int(sum(v["e_relevant"] for v in vals)),
            "removed_doc_top10": int(sum(v["e_was_top10"] for v in vals)),
            "j_mxbai_rank_mean": float(np.mean([v["j_mxbai_rank"] for v in vals])),
            "j_bm25_rank_mean": float(np.mean([v["j_bm25_rank"] for v in vals if v["j_bm25_rank"] is not None])),
        }
    total_unique = {
        "n_queries": int(sum(all_unique[ds]["n_queries"] for ds in DATASETS)),
        "j_e5_missing": int(sum(all_unique[ds]["j_e5_missing"] for ds in DATASETS)),
        "j_relevant": int(sum(all_unique[ds]["j_relevant"] for ds in DATASETS)),
        "j_enters_top10": int(sum(all_unique[ds]["j_enters_top10"] for ds in DATASETS)),
        "removed_doc_relevant": int(sum(all_unique[ds]["removed_doc_relevant"] for ds in DATASETS)),
        "removed_doc_top10": int(sum(all_unique[ds]["removed_doc_top10"] for ds in DATASETS)),
    }
    return {
        "protocol": {
            "method": "BM25 single swap (replace lowest two-way-RRF doc with highest-BM25 outsider)",
            "documents": "same selected/removed documents for both rerankers; nDCG and top-10 entry depend on reranker",
            "unique_counts": "primary query-level counts (deduplicated across the two rerankers)",
        },
        "per_cell": per_cell, "unique_by_dataset": all_unique, "unique_total": total_unique,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "results/analysis/mechanism_experiments_20261216.json.gz")
    ap.add_argument("--skip-m1", action="store_true")
    ap.add_argument("--skip-m3", action="store_true")
    args = ap.parse_args()
    primary = all_primary()
    out = {"protocol_meta": {"seed": SEED, "K": K, "datasets": list(DATASETS),
                             "rerankers": list(RERANKERS)}}
    if not args.skip_m1:
        print("M1...", flush=True)
        out["M1_visible_depth"] = evaluate_m1(primary)
    if not args.skip_m3:
        print("M3...", flush=True)
        out["M3_swap_counts"] = evaluate_m3(primary)
    print("M4...", flush=True)
    out["M4_bm25_swap_diagnostics"] = evaluate_m4(primary)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.out, "wt", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False)
    if "M1_visible_depth" in out:
        for axis in ("bm25", "e5"):
            print("M1", axis, "L=100 direct standard/boundary",
                  out["M1_visible_depth"]["by_dataset_reranker"][axis]["100"]["standard"]["direct"]["macro"],
                  out["M1_visible_depth"]["by_dataset_reranker"][axis]["100"]["boundary"]["direct"]["macro"])
    if "M3_swap_counts" in out:
        print("M3 macro table", json.dumps(out["M3_swap_counts"]["macro_table"], indent=None))
    print("M4 unique total", out["M4_bm25_swap_diagnostics"]["unique_total"])
    print("wrote", args.out)


if __name__ == "__main__":
    main()
