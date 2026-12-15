#!/usr/bin/env python3
"""Third-phase F4/F5/F6: truncation, single-swap and external three-way checks.

F4 formalizes the BM25 single-document replacement baseline (two-way RRF K15
S0, remove its weakest document e, add the highest-BM25 outsider j) and
reports its per-query gain/loss/shared decomposition, outcome counts and
document-level diagnostics.

F5 tests the truncated-RRF rank-boundary intervention. Only the first-stage
BM25 reciprocal-rank term is changed: standard (missing=0), boundary
(raw - 1/(60+cutoff+1)) or weight_control (weight scaling to the same maximum).
Stage-2 and final fusion are unchanged.

F6 evaluates the same-information three-way RRF K15 comparator on the four
restricted external artifacts (Quora, NQ, DBPedia-Entity, Climate-FEVER).
All macro intervals use paired query differences, rerankers averaged per
query, and dataset-stratified bootstrap with equal dataset weights.
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from depth_analysis_common import dcg, ndcg10  # noqa: E402
from selection_calibration import all_primary  # noqa: E402
from selection_common import (  # noqa: E402
    stratified_bootstrap,
    triple_rrf_scores,
    two_way_rrf_scores,
)
from two_stage_selector import (  # noqa: E402
    baseline_indices,
    final_order,
    pool_ndcg_from_pool,
    two_stage_indices,
)

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ("fiqa", "nfcorpus", "scifact")
RERANKERS = ("bge", "qwen")
K = 15
STAGE1_K = 25
SEED = 20261216
EXTERNAL = ("quora", "nq", "dbpedia", "climate")


def bm25_rrf_term(rank, cutoff=100, mode="standard"):
    """Reference intervention term from the third-phase review."""
    if rank is None or rank > cutoff:
        return 0.0
    raw = 1.0 / (60.0 + float(rank))
    if mode == "standard":
        return raw
    if mode == "boundary":
        return raw - 1.0 / (60.0 + float(cutoff) + 1.0)
    if mode == "weight_control":
        weight = 1.0 - 61.0 / (60.0 + float(cutoff) + 1.0)
        return weight * raw
    raise ValueError(mode)


def three_way_mode_scores(docs, e5rank, bmrank, mode="standard", cutoff=100,
                          visible_bm25=100, visible_e5=100):
    """First-stage RRF with independently controllable visible depths.

    `cutoff` is the rank-boundary constant used by boundary/weight_control.
    F5 keeps cutoff=visible_bm25=100 and only changes the boundary treatment.
    M1 varies visible_bm25 (or visible_e5) while keeping mxbai's full top-100
    list; missing ranks outside the visible list contribute zero.
    """
    scores = []
    for i, d in enumerate(docs):
        s = 1.0 / (60.0 + i + 1)
        if d in e5rank and int(e5rank[d]) <= visible_e5:
            s += 1.0 / (60.0 + float(e5rank[d]))
        if d in bmrank:
            r = int(bmrank[d])
            if r <= visible_bm25:
                s += bm25_rrf_term(r, cutoff=cutoff, mode=mode)
        scores.append(s)
    return np.asarray(scores, dtype=float)


def top_indices(scores, k, n):
    return sorted(range(min(n, len(scores))), key=lambda i: (-float(scores[i]), i))[:k]


def stage2_from_stage1(row, s1, k=K):
    docs = [str(d) for d in row["docs"]]
    dense = np.asarray(row["dense"], float)
    e5rank = {str(d): int(r) for d, r in row["e5rank"].items()}
    bmrank = {str(d): int(r) for d, r in row["bmrank"].items()}
    md = dense[s1]
    sd = float(md.std(ddof=0))
    z = (md - float(md.mean())) / (sd if sd else 1.0)
    s2 = (
        z
        + np.asarray([20.0 / (19.0 + e5rank[docs[i]]) if docs[i] in e5rank else 0.0 for i in s1])
        + np.asarray([20.0 / (19.0 + bmrank[docs[i]]) if docs[i] in bmrank else 0.0 for i in s1])
    )
    order = sorted(range(len(s1)), key=lambda j: (-float(s2[j]), j))[:k]
    return [s1[j] for j in order]


def direct_two_stage(row, mode="standard", cutoff=100, visible_bm25=100,
                     visible_e5=100, stage1_k=STAGE1_K, k=K):
    docs = [str(d) for d in row["docs"]]
    e5rank = {str(d): int(r) for d, r in row["e5rank"].items()}
    bmrank = {str(d): int(r) for d, r in row["bmrank"].items()}
    scores = three_way_mode_scores(
        docs, e5rank, bmrank, mode=mode, cutoff=cutoff,
        visible_bm25=visible_bm25, visible_e5=visible_e5,
    )
    direct = top_indices(scores, k, len(docs))
    s1 = top_indices(scores, stage1_k, len(docs))
    return direct, stage2_from_stage1(row, s1, k)


def contribution(row, pool, idcg, topk=10):
    order = final_order(row, pool)
    rank = {d: i + 1 for i, d in enumerate(order)}
    rel = row["rel"]
    cont = {}
    for i in pool:
        d = str(row["docs"][i])
        g = int(rel.get(d, 0))
        if g <= 0:
            continue
        r = rank.get(d, 0)
        disc = 1.0 / np.log2(r + 1) if 0 < r <= topk else 0.0
        cont[d] = float(g * disc / idcg) if idcg else 0.0
    return cont


def decompose(base_cont, new_cont, delta):
    base_set, new_set = set(base_cont), set(new_cont)
    gain = float(sum(new_cont[d] for d in new_set - base_set))
    loss = float(-sum(base_cont[d] for d in base_set - new_set))
    shared = float(sum(new_cont[d] - base_cont[d] for d in base_set & new_set))
    return gain, loss, shared, abs(gain + loss + shared - delta)


def idcg_for(rel):
    return dcg(sorted((float(g) for g in rel.values()), reverse=True)[:10])


def single_swap_pool(row, s0, rule):
    docs = [str(d) for d in row["docs"]]
    e5rank = {str(d): int(r) for d, r in row["e5rank"].items()}
    bmrank = {str(d): int(r) for d, r in row["bmrank"].items()}
    dense = np.asarray(row["dense"], float)
    rrf2 = two_way_rrf_scores(docs, e5rank)
    rrf3 = triple_rrf_scores(docs, e5rank, bmrank)
    e = min(s0, key=lambda i: (float(rrf2[i]), i))
    outsiders = [i for i in range(len(docs)) if i not in set(s0)]
    if not outsiders:
        return s0, e, None
    if rule == "bm25_top":
        j = min(outsiders, key=lambda i: (bmrank.get(docs[i], 10000), i))
    elif rule == "dense_top":
        j = max(outsiders, key=lambda i: (float(dense[i]), -i))
    elif rule == "e5_top":
        j = min(outsiders, key=lambda i: (e5rank.get(docs[i], 10000), i))
    elif rule == "rrf3_top":
        j = max(outsiders, key=lambda i: (float(rrf3[i]), -i))
    elif rule == "next_mxbai":
        j = min(outsiders)
    else:
        raise ValueError(rule)
    return [i for i in s0 if i != e] + [j], e, j


def eval_swap(row, rule):
    docs = [str(d) for d in row["docs"]]
    rel = {str(d): int(g) for d, g in row["rel"].items()}
    idcg = idcg_for(rel)
    s0 = baseline_indices(row, K)
    pool, e, j = single_swap_pool(row, s0, rule)
    base_ndcg = pool_ndcg_from_pool(row, s0)
    swap_ndcg = pool_ndcg_from_pool(row, pool)
    bc = contribution(row, s0, idcg)
    nc = contribution(row, pool, idcg)
    ng, nl, ns, err = decompose(bc, nc, swap_ndcg - base_ndcg)
    order = final_order(row, pool)
    jd = docs[j] if j is not None else None
    ed = docs[e]
    return {
        "base": float(base_ndcg),
        "swap": float(swap_ndcg),
        "delta": float(swap_ndcg - base_ndcg),
        "new": ng, "removed": nl, "shared": ns,
        "identity_error": float(err),
        "e_idx": int(e), "j_idx": int(j) if j is not None else None,
        "e_relevant": int(rel.get(ed, 0) > 0),
        "j_relevant": int(rel.get(jd, 0) > 0) if jd is not None else 0,
        "j_e5_missing": int(jd is not None and jd not in row["e5rank"]) if jd is not None else 0,
        "j_mxbai_rank": int(j + 1) if j is not None else None,
        "j_bm25_rank": int(row["bmrank"].get(jd)) if jd is not None and jd in row["bmrank"] else None,
        "j_e5_rank": int(row["e5rank"].get(jd)) if jd is not None and jd in row["e5rank"] else None,
        "j_in_top10": int(jd is not None and jd in order[:10]),
        "e_was_top10": int(ed in final_order(row, s0)[:10]),
    }


def evaluate_f4(primary):
    rules = ("bm25_top", "dense_top", "e5_top", "rrf3_top", "next_mxbai")
    per_cell = {rr: {} for rr in RERANKERS}
    raw = {rr: {} for rr in RERANKERS}
    for rr in RERANKERS:
        for ds in DATASETS:
            rows = primary[f"{ds}::{rr}"]["queries"]
            qids = sorted(rows)
            recs = {rule: [eval_swap(rows[q], rule) for q in qids] for rule in rules}
            base_vals, ts_vals, full_vals = [], [], []
            for q in qids:
                row = rows[q]
                base_vals.append(pool_ndcg_from_pool(row, baseline_indices(row, K)))
                ts_vals.append(pool_ndcg_from_pool(row, two_stage_indices(row, max(25, K), K)))
                full_vals.append(pool_ndcg_from_pool(row, list(range(min(100, len(row["docs"]))))))
            raw[rr][ds] = {"qids": qids, "rules": recs, "base": base_vals,
                           "two_stage": ts_vals, "full100": full_vals}
            out = {}
            for rule in rules:
                vals = recs[rule]
                base = np.asarray([x["base"] for x in vals], float)
                swap = np.asarray([x["swap"] for x in vals], float)
                delta = swap - base
                out[rule] = {
                    "n_queries": len(vals),
                    "base_ndcg": float(base.mean()),
                    "swap_ndcg": float(swap.mean()),
                    "delta": float(delta.mean()),
                    "delta_per_query": [float(x) for x in delta],
                    "new_mean": float(np.mean([x["new"] for x in vals])),
                    "removed_mean": float(np.mean([x["removed"] for x in vals])),
                    "shared_mean": float(np.mean([x["shared"] for x in vals])),
                    "identity_max_abs_error": float(max(x["identity_error"] for x in vals)),
                    "improved": int(sum(d > 1e-12 for d in delta)),
                    "degraded": int(sum(d < -1e-12 for d in delta)),
                    "unchanged": int(sum(abs(d) <= 1e-12 for d in delta)),
                    "severe_drop_0.10": int(sum(d <= -0.10 for d in delta)),
                    "severe_drop_0.05": int(sum(d <= -0.05 for d in delta)),
                    "j_e5_missing_count": int(sum(x["j_e5_missing"] for x in vals)),
                    "j_relevant_count": int(sum(x["j_relevant"] for x in vals)),
                    "j_enters_top10_count": int(sum(x["j_in_top10"] for x in vals)),
                    "removed_doc_relevant_count": int(sum(x["e_relevant"] for x in vals)),
                    "removed_doc_top10_count": int(sum(x["e_was_top10"] for x in vals)),
                }
            out["_base_mean"] = float(np.mean(base_vals))
            out["_two_stage_mean"] = float(np.mean(ts_vals))
            out["_full100_mean"] = float(np.mean(full_vals))
            per_cell[rr][ds] = out

    def swaps_avg(ds, rule, key="swap"):
        a = raw["bge"][ds]["rules"][rule]
        b = raw["qwen"][ds]["rules"][rule]
        return np.asarray([(x[key] + y[key]) / 2.0 for x, y in zip(a, b)], float)

    macro = {}
    for rule in rules:
        macro[rule] = {}
        for ds in DATASETS:
            macro[rule][ds] = float((swaps_avg(ds, rule) - swaps_avg(ds, rule, "base")).mean())
        macro[rule]["macro"] = float(np.mean([macro[rule][ds] for ds in DATASETS]))
        vals = [per_cell[rr][ds][rule] for rr in RERANKERS for ds in DATASETS]
        macro[rule]["components"] = {
            "new_mean": float(np.mean([v["new_mean"] for v in vals])),
            "removed_mean": float(np.mean([v["removed_mean"] for v in vals])),
            "shared_mean": float(np.mean([v["shared_mean"] for v in vals])),
            "identity_max_abs_error": float(max(v["identity_max_abs_error"] for v in vals)),
            "j_e5_missing_count": int(sum(v["j_e5_missing_count"] for v in vals)),
            "j_relevant_count": int(sum(v["j_relevant_count"] for v in vals)),
            "j_enters_top10_count": int(sum(v["j_enters_top10_count"] for v in vals)),
            "removed_doc_relevant_count": int(sum(v["removed_doc_relevant_count"] for v in vals)),
            "removed_doc_top10_count": int(sum(v["removed_doc_top10_count"] for v in vals)),
            "n_queries_total": int(sum(v["n_queries"] for v in vals)),
        }
    boot = {}
    for rule in rules:
        arrs = {ds: swaps_avg(ds, rule) - swaps_avg(ds, rule, "base") for ds in DATASETS}
        boot[f"{rule}_vs_two_way"] = stratified_bootstrap(arrs, draws=10000, seed=SEED)
    for a, b in (("bm25_top", "dense_top"), ("bm25_top", "rrf3_top"),
                 ("bm25_top", "e5_top"), ("bm25_top", "next_mxbai")):
        arrs = {ds: swaps_avg(ds, a) - swaps_avg(ds, b) for ds in DATASETS}
        boot[f"{a}_vs_{b}"] = stratified_bootstrap(arrs, draws=10000, seed=SEED)
    swap_bm = {ds: swaps_avg(ds, "bm25_top") for ds in DATASETS}
    for name, src in (("two_stage", "two_stage"), ("full100", "full100")):
        arrs = {}
        for ds in DATASETS:
            ref = np.asarray([
                (raw["bge"][ds][src][i] + raw["qwen"][ds][src][i]) / 2.0
                for i in range(len(raw["bge"][ds][src]))
            ], float)
            arrs[ds] = swap_bm[ds] - ref
        boot[f"bm25_top_vs_{name}"] = stratified_bootstrap(arrs, draws=10000, seed=SEED)
    outcomes_vs_full100 = {"improved": 0, "degraded": 0, "unchanged": 0, "severe_drop_0.10": 0}
    for ds in DATASETS:
        ref = np.asarray([
            (raw["bge"][ds]["full100"][i] + raw["qwen"][ds]["full100"][i]) / 2.0
            for i in range(len(raw["bge"][ds]["full100"]))
        ], float)
        d = swap_bm[ds] - ref
        outcomes_vs_full100["improved"] += int(sum(x > 1e-12 for x in d))
        outcomes_vs_full100["degraded"] += int(sum(x < -1e-12 for x in d))
        outcomes_vs_full100["unchanged"] += int(sum(abs(x) <= 1e-12 for x in d))
        outcomes_vs_full100["severe_drop_0.10"] += int(sum(x <= -0.10 for x in d))
    return {
        "protocol": {
            "K": K, "stage1_k": STAGE1_K, "datasets": list(DATASETS),
            "rerankers": list(RERANKERS),
            "base": "two-way mxbai+E5 RRF top-15",
            "removed_document": "lowest two-way RRF score in base (first-stage only)",
            "swap": "replace removed doc by highest-ranked outsider under rule; final fusion unchanged",
            "bootstrap": "paired query differences; rerankers averaged per query; resampled within dataset; equal dataset weights; 10000 draws",
            "note": "F4: BM25 single-swap formalized as strong baseline",
        },
        "per_cell": per_cell, "macro": macro, "bootstrap": boot,
        "outcomes_vs_full100": outcomes_vs_full100,
    }


def evaluate_f5(primary):
    modes = ("standard", "boundary", "weight_control")
    per_cell = {rr: {} for rr in RERANKERS}
    raw = {rr: {} for rr in RERANKERS}
    for rr in RERANKERS:
        for ds in DATASETS:
            rows = primary[f"{ds}::{rr}"]["queries"]
            qids = sorted(rows)
            rec = {m: {"direct": [], "two_stage": []} for m in modes}
            for q in qids:
                row = rows[q]
                for m in modes:
                    direct, ts = direct_two_stage(row, mode=m, cutoff=100)
                    rec[m]["direct"].append(pool_ndcg_from_pool(row, direct))
                    rec[m]["two_stage"].append(pool_ndcg_from_pool(row, ts))
            raw[rr][ds] = {"qids": qids, **rec}
            per_cell[rr][ds] = {}
            for m in modes:
                d = np.asarray(rec[m]["direct"], float)
                t = np.asarray(rec[m]["two_stage"], float)
                per_cell[rr][ds][m] = {
                    "direct_mean": float(d.mean()),
                    "two_stage_mean": float(t.mean()),
                    "stage2_contribution": float((t - d).mean()),
                    "direct_ndcg": [float(x) for x in d],
                    "two_stage_ndcg": [float(x) for x in t],
                }

    def avg_series(ds, mode, which):
        aa = raw["bge"][ds][mode][which]
        bb = raw["qwen"][ds][mode][which]
        return np.asarray([(x + y) / 2.0 for x, y in zip(aa, bb)], float)

    macro = {}
    for m in modes:
        macro[m] = {}
        for ds in DATASETS:
            d = avg_series(ds, m, "direct")
            t = avg_series(ds, m, "two_stage")
            macro[m][ds] = {
                "direct": float(d.mean()), "two_stage": float(t.mean()),
                "stage2_contribution": float((t - d).mean()),
            }
        macro[m]["macro"] = {
            "direct": float(np.mean([macro[m][ds]["direct"] for ds in DATASETS])),
            "two_stage": float(np.mean([macro[m][ds]["two_stage"] for ds in DATASETS])),
            "stage2_contribution": float(np.mean([macro[m][ds]["stage2_contribution"] for ds in DATASETS])),
        }
    boot = {}
    for label, a, b, which in (
        ("boundary_minus_standard_direct", "boundary", "standard", "direct"),
        ("boundary_minus_standard_two_stage", "boundary", "standard", "two_stage"),
        ("weight_control_minus_standard_direct", "weight_control", "standard", "direct"),
        ("boundary_minus_weight_control_direct", "boundary", "weight_control", "direct"),
        ("boundary_minus_weight_control_two_stage", "boundary", "weight_control", "two_stage"),
        ("standard_stage2_contribution", "standard", None, "stage2"),
        ("boundary_stage2_contribution", "boundary", None, "stage2"),
        ("weight_control_stage2_contribution", "weight_control", None, "stage2"),
    ):
        arrs = {}
        for ds in DATASETS:
            if which == "stage2":
                arrs[ds] = avg_series(ds, a, "two_stage") - avg_series(ds, a, "direct")
            else:
                arrs[ds] = avg_series(ds, a, which) - avg_series(ds, b, which)
        boot[label] = stratified_bootstrap(arrs, draws=10000, seed=SEED)
        boot[label]["per_dataset_means"] = {ds: float(arrs[ds].mean()) for ds in DATASETS}
    arrs = {}
    for ds in DATASETS:
        def s2(m):
            return avg_series(ds, m, "two_stage") - avg_series(ds, m, "direct")
        arrs[ds] = s2("boundary") - s2("standard")
    boot["interaction_boundary_vs_standard_stage2"] = stratified_bootstrap(arrs, draws=10000, seed=SEED)
    boot["interaction_boundary_vs_standard_stage2"]["per_dataset_means"] = {
        ds: float(arrs[ds].mean()) for ds in DATASETS
    }
    return {
        "protocol": {
            "K": K, "stage1_k": STAGE1_K, "datasets": list(DATASETS),
            "rerankers": list(RERANKERS),
            "intervention": "only the first-stage BM25 RRF term changes (cutoff=100); mxbai/E5/stage2/final fusion unchanged",
            "modes": {
                "standard": "missing rank=0; raw=1/(60+r)",
                "boundary": "raw - 1/161 for visible rank; missing=0",
                "weight_control": "(1-61/161)*raw for visible rank; missing=0",
            },
            "bootstrap": "paired query differences; rerankers averaged per query; resampled within dataset; equal dataset weights; 10000 draws",
        },
        "per_cell": per_cell, "macro": macro, "bootstrap": boot,
    }


def _pq_map(artifact, rr):
    pq = artifact["per_query"][rr]
    if isinstance(pq, dict):
        return {str(k): v for k, v in pq.items()}
    return {str(r["qid"]): r for r in pq}


def evaluate_f6():
    metrics = ("two_way_rrf_k15", "two_stage_k15", "rrf_k15", "rrf_k25",
               "sequential_k15", "rrf_k100", "k100_e5", "sequential_k25")
    artifacts = {}
    for name in EXTERNAL:
        path = ROOT / f"results/analysis/{name}_restricted_selection_20261215.json.gz"
        with gzip.open(path, "rt", encoding="utf-8") as f:
            artifacts[name] = json.load(f)
    per_ds = {name: {} for name in EXTERNAL}
    per_cell = {name: {rr: {} for rr in RERANKERS} for name in EXTERNAL}
    maps = {name: {rr: _pq_map(artifacts[name], rr) for rr in RERANKERS} for name in EXTERNAL}
    for name in EXTERNAL:
        for rr in RERANKERS:
            for m in metrics:
                per_cell[name][rr][m] = float(np.mean([float(r[m]) for r in maps[name][rr].values()]))
        for m in metrics:
            common = sorted(set(maps[name]["bge"]) & set(maps[name]["qwen"]))
            v = np.asarray([(float(maps[name]["bge"][q][m]) + float(maps[name]["qwen"][q][m])) / 2.0 for q in common], float)
            per_ds[name][m] = float(v.mean())
    macro = {m: float(np.mean([per_ds[name][m] for name in EXTERNAL])) for m in metrics}
    comparisons = {}
    base_key = "rrf_k15"
    for m in ("two_way_rrf_k15", "two_stage_k15", "rrf_k25", "sequential_k15", "rrf_k100", "k100_e5"):
        arrs = {}
        for name in EXTERNAL:
            common = sorted(set(maps[name]["bge"]) & set(maps[name]["qwen"]))
            arrs[name] = np.asarray([
                (float(maps[name]["bge"][q][m]) + float(maps[name]["qwen"][q][m])) / 2.0
                - (float(maps[name]["bge"][q][base_key]) + float(maps[name]["qwen"][q][base_key])) / 2.0
                for q in common
            ], float)
        comparisons[f"{m}_minus_{base_key}"] = stratified_bootstrap(arrs, draws=10000, seed=SEED)
        comparisons[f"{m}_minus_{base_key}"]["per_dataset_means"] = {
            ds: float(arrs[ds].mean()) for ds in EXTERNAL
        }
    arrs = {}
    for name in EXTERNAL:
        common = sorted(set(maps[name]["bge"]) & set(maps[name]["qwen"]))
        arrs[name] = np.asarray([
            (float(maps[name]["bge"][q]["two_stage_k15"]) + float(maps[name]["qwen"][q]["two_stage_k15"])) / 2.0
            - (float(maps[name]["bge"][q]["rrf_k15"]) + float(maps[name]["qwen"][q]["rrf_k15"])) / 2.0
            for q in common
        ], float)
    comparisons["two_stage_vs_three_way_same_information"] = stratified_bootstrap(arrs, draws=10000, seed=SEED)
    comparisons["two_stage_vs_three_way_same_information"]["per_dataset_means"] = {
        ds: float(arrs[ds].mean()) for ds in EXTERNAL
    }
    return {
        "protocol": {
            "external_datasets": list(EXTERNAL),
            "candidate_pool": "restricted BM25 top-100 pool (200 queries each); dense/reranker scores only within pool",
            "three_way_rrf_k15": "standard three-way RRF K15 under the restricted protocol; per_query['rrf_k15']",
            "two_stage_k15": "exact two-stage K15 using the pool's stored ranks",
            "macro": "mean of four dataset means after per-query reranker averaging",
            "bootstrap": "paired per-query differences; rerankers averaged per query; resampled within each dataset; four datasets equally weighted; 10000 draws",
        },
        "per_dataset": per_ds, "per_cell": per_cell, "macro": macro,
        "comparisons": comparisons,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "results/analysis/truncation_mechanism_20261216.json.gz")
    args = ap.parse_args()
    primary = all_primary()
    out = {
        "F4_bm25_single_swap": evaluate_f4(primary),
        "F5_missing_rank_intervention": evaluate_f5(primary),
        "F6_external_three_way_comparator": evaluate_f6(),
        "protocol_meta": {
            "seed": SEED,
            "datasets": list(DATASETS), "rerankers": list(RERANKERS),
            "K": K, "stage1_k": STAGE1_K,
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.out, "wt", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False)
    f4 = out["F4_bm25_single_swap"]
    print("F4 macro", {k: round(v, 6) for k, v in f4["macro"]["bm25_top"].items() if isinstance(v, (int, float))})
    f5 = out["F5_missing_rank_intervention"]
    print("F5 macro", {
        m: {k: round(v, 6) for k, v in f5["macro"][m]["macro"].items()}
        for m in ("standard", "boundary", "weight_control")
    })
    print("F5 interaction", {
        k: (round(v, 6) if isinstance(v, float) else v)
        for k, v in f5["bootstrap"]["interaction_boundary_vs_standard_stage2"].items()
        if k in ("mean", "ci95", "p_bootstrap", "per_dataset_means")
    })
    f6 = out["F6_external_three_way_comparator"]
    print("F6 macro", {k: round(v, 6) for k, v in f6["macro"].items()})
    print("F6 two_stage vs three_way", f6["comparisons"]["two_stage_vs_three_way_same_information"])
    print("wrote", args.out)


if __name__ == "__main__":
    main()
