#!/usr/bin/env python3
"""M2 same-dataset open-vs-restricted candidate protocol controls.

Protocols per query (all use the same 15/25/100 reranking budgets and final
fusion):

A  candidates = mxbai top-100; mxbai/E5/BM25 ranks are full-corpus top-100
B  candidates = mxbai top-100; E5/BM25 ranks are within that 100 (mxbai same as A)
C  candidates = BM25 top-100; mxbai/E5/BM25 ranks are full-corpus top-100
   (a candidate outside a retriever's top-100 has no rank/support)
D  candidates = BM25 top-100; all three ranks are within that 100

Raw restricted scores (mxbai/E5/BM25) are produced on the server by
m2_restricted_scores.py; this script only builds requests, derives ranks and
evaluates methods.  Nothing here reads qrels from the server.
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from depth_analysis_common import ndcg10  # noqa: E402
from selection_calibration import all_primary  # noqa: E402
from selection_common import stratified_bootstrap  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results/analysis"
DATASETS = ("scifact", "nfcorpus", "fiqa")
RERANKERS = ("bge", "qwen")
SEED = 20261216
RRF_K = 60
STAGE1_K = 25


def load_json(path):
    path = Path(path)
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as f:
            return json.load(f)
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def rows_of(payload):
    return payload["rows"] if isinstance(payload, dict) and "rows" in payload else payload


def report_paths(ds):
    if ds == "scifact":
        return {
            "dense": RESULTS / "scifact_official_depth_20261213.json.gz",
            "e5": RESULTS / "e5_raw/e5_scifact_20261214.json.gz",
            "bm25": RESULTS / "bm25_scifact_v2_20261213.json.gz",
            "qwen_bm25": RESULTS / "qwen_bm25_scifact_20261213.json.gz",
        }
    if ds == "nfcorpus":
        return {
            "dense": RESULTS / "nfcorpus_official_depth_20261213.json.gz",
            "e5": RESULTS / "e5_raw/e5_nfcorpus_20261214.json.gz",
            "bm25": RESULTS / "bm25_nfcorpus_v2_20261213.json.gz",
            "qwen_bm25": RESULTS / "qwen_bm25_nfcorpus_20261213.json.gz",
        }
    if ds == "fiqa":
        return {
            "dense": RESULTS / "fiqa_untouched_20261213.json.gz",
            "e5": RESULTS / "e5_raw/e5_fiqa_20261214.json.gz",
            "bm25": RESULTS / "bm25_fiqa_v2_20261213.json.gz",
            "qwen_bm25": RESULTS / "qwen_bm25_fiqa_20261213.json.gz",
        }
    raise ValueError(ds)


def by_qid(payload):
    rows = rows_of(payload)
    out = {str(r["qid"]): r for r in rows}
    if not out or len(out) != len(rows):
        raise ValueError("empty or duplicate query IDs")
    return out


def make_requests(datasets, out_dir):
    primary = all_primary()
    out_dir.mkdir(parents=True, exist_ok=True)
    for ds in datasets:
        paths = report_paths(ds)
        dense = by_qid(load_json(paths["dense"]))
        bm25 = by_qid(load_json(paths["bm25"]))
        qids = sorted(set(dense) & set(bm25))
        for rr in RERANKERS:
            if f"{ds}::{rr}" not in primary:
                raise SystemExit(f"missing primary {ds}::{rr}")
        rows = []
        for q in qids:
            md = [str(d) for d in dense[q]["docs"][:100]]
            bd = [str(d) for d in bm25[q]["docs"][:100]]
            if len(md) != 100 or len(bd) != 100:
                raise SystemExit(f"{ds} {q}: pool size")
            rows.append({"qid": q, "mxbai_pool_docs": md, "bm25_pool_docs": bd})
        payload = {
            "dataset": ds,
            "protocol": "M2 requests; 100 unique mxbai and BM25 pool docs per query",
            "rows": rows,
        }
        path = out_dir / f"m2_requests_{ds}.json.gz"
        with gzip.open(path, "wt", encoding="utf-8") as f:
            json.dump(payload, f)
        print("wrote", path, len(rows), flush=True)


def rank_dict(docs, scores):
    order = sorted(range(len(docs)), key=lambda i: (-float(scores[i]), str(docs[i])))
    return {str(docs[j]): i + 1 for i, j in enumerate(order)}


def support(rank):
    return 20.0 / (19.0 + rank) if rank is not None and 0 < rank <= 100 else 0.0


def rrf_term(rank):
    return 1.0 / (RRF_K + rank) if rank is not None and 0 < rank <= 100 else 0.0


def top_by_scores(scores, k, n):
    order = sorted(range(n), key=lambda i: (-float(scores[i]), i))
    return order[:k]


def ndcg_for(docs, order_idx, rel):
    return float(ndcg10([docs[i] for i in order_idx], rel))


def eval_pool(docs, mx_scores, rerank_scores, e5_rank, bm_rank, mx_rank, rel):
    """Evaluate methods on a candidate pool; ranks are 1-based or None."""
    docs = [str(d) for d in docs]
    n = len(docs)
    mx = np.asarray(mx_scores, dtype=float)
    ce = np.asarray(rerank_scores, dtype=float)
    two_way = np.asarray([rrf_term(mx_rank.get(d)) + rrf_term(e5_rank.get(d)) for d in docs])
    three = np.asarray([rrf_term(mx_rank.get(d)) + rrf_term(e5_rank.get(d)) + rrf_term(bm_rank.get(d))
                        for d in docs])

    def final(order_indices):
        md = mx[order_indices]
        mr = ce[order_indices]
        sd = float(md.std(ddof=0))
        sr = float(mr.std(ddof=0))
        fused = (md - float(md.mean())) / (sd if sd else 1.0)
        fused = fused + (mr - float(mr.mean())) / (sr if sr else 1.0)
        fused = fused + np.asarray([support(e5_rank.get(docs[i])) for i in order_indices])
        order = np.argsort(-fused, kind="stable")
        return [int(order_indices[j]) for j in order]

    def two_stage_indices():
        s1 = top_by_scores(three, STAGE1_K, n)
        md = mx[s1]
        sd = float(md.std(ddof=0))
        z = (md - float(md.mean())) / (sd if sd else 1.0)
        s2 = z + np.asarray([support(e5_rank.get(docs[i])) + support(bm_rank.get(docs[i]))
                             for i in s1])
        order = sorted(range(len(s1)), key=lambda j: (-float(s2[j]), j))[:15]
        return [s1[j] for j in order]

    methods = {
        "two_way_rrf_k15": final(top_by_scores(two_way, 15, n)),
        "three_way_rrf_k15": final(top_by_scores(three, 15, n)),
        "three_way_rrf_k25": final(top_by_scores(three, 25, n)),
        "two_stage_k15": final(two_stage_indices()),
        "full_k100": final(list(range(min(100, n)))),
    }
    return {name: float(ndcg10([docs[i] for i in order], rel))
            for name, order in methods.items()}


def evaluate(datasets, scores_dir, out_path):
    primary = all_primary()
    all_results = {}
    for ds in datasets:
        paths = report_paths(ds)
        dense = by_qid(load_json(paths["dense"]))
        e5_rows = by_qid(load_json(paths["e5"]))
        bm25 = by_qid(load_json(paths["bm25"]))
        qwen_bm25 = by_qid(load_json(paths["qwen_bm25"]))
        cache = load_json(scores_dir / f"m2_scores_{ds}.json.gz")
        if cache.get("dataset") != ds or cache["protocol"].get("bm25_alignment") != "doc-id-v2":
            raise ValueError(f"{ds}: check domain and repair legacy cache with repair_m2_scores.py")
        scores = by_qid(cache)
        qids = sorted(dense)
        for other in (e5_rows, bm25, qwen_bm25, scores,
                      *(primary[f"{ds}::{rr}"]["queries"] for rr in RERANKERS)):
            if set(dense) != set(other):
                raise ValueError(f"{ds}: query coverage mismatch")
        ds_out = {"qids": qids, "protocols": {p: {rr: {} for rr in RERANKERS}
                                             for p in ("A", "B", "C", "D")},
                  "per_query": {p: {rr: {} for rr in RERANKERS}
                                for p in ("A", "B", "C", "D")}}
        for q in qids:
            drow = dense[q]
            erow = e5_rows[q]
            brow = bm25[q]
            qbrow = qwen_bm25[q]
            srow = scores[q]
            # Full-corpus top-100 rank maps built from the primary reports.
            mx_full = {str(d): i + 1 for i, d in enumerate(drow["docs"][:100])}
            e5_full = {str(d): i + 1 for i, d in enumerate(erow["docs"][:100])}
            bm_full = {str(d): i + 1 for i, d in enumerate(brow["docs"][:100])}
            rel = drow["rel"]
            mx_pool = [str(d) for d in srow["mxbai_pool_docs"]]
            bm_pool = [str(d) for d in srow["bm25_pool_docs"]]

            for prefix, pool, orig in (("mxbai_pool", mx_pool, drow), ("bm25_pool", bm_pool, brow)):
                if len(pool) != 100 or len(set(pool)) != 100 or pool != list(map(str, orig["docs"][:100])):
                    raise ValueError(f"{ds}/{q}: {prefix} ID or order mismatch")
                for scorer in ("bm25", "e5", "mxbai"):
                    arr = np.asarray(srow[f"{prefix}_{scorer}_scores"], dtype=float)
                    if arr.shape != (100,) or not np.isfinite(arr).all():
                        raise ValueError(f"{ds}/{q}: invalid scores for {prefix}/{scorer}")
            # Cross-check against independently built primary float32 BM25 results by ID.
            ref_bm = dict(zip(bm_pool, brow["dense"], strict=True))
            for prefix, pool in (("mxbai_pool", mx_pool), ("bm25_pool", bm_pool)):
                for doc, val in zip(pool, srow[prefix + "_bm25_scores"]):
                    if doc in ref_bm and not np.isclose(val, ref_bm[doc], rtol=1e-5, atol=1e-5):
                        raise ValueError(f"{ds}/{q}/{doc}: BM25 score does not match primary cache")
            # mxbai-pool restricted scores/ranks
            mp_mx_scores = srow["mxbai_pool_mxbai_scores"]
            mp_e5_scores = srow["mxbai_pool_e5_scores"]
            mp_bm_scores = srow["mxbai_pool_bm25_scores"]
            mp_e5_rank = rank_dict(mx_pool, mp_e5_scores)
            mp_bm_rank = rank_dict(mx_pool, mp_bm_scores)
            mp_mx_rank = {d: i + 1 for i, d in enumerate(mx_pool)}
            # BM25-pool restricted scores/ranks
            bp_mx_scores = srow["bm25_pool_mxbai_scores"]
            bp_e5_scores = srow["bm25_pool_e5_scores"]
            bp_bm_scores = srow["bm25_pool_bm25_scores"]
            bp_mx_rank = rank_dict(bm_pool, bp_mx_scores)
            bp_e5_rank = rank_dict(bm_pool, bp_e5_scores)
            bp_bm_rank = rank_dict(bm_pool, bp_bm_scores)

            bge_bm = {str(d): float(v) for d, v in zip(brow["docs"], brow["bge"])}
            qwen_bm = {str(d): float(v) for d, v in zip(qbrow["docs"], qbrow["bge"])}
            if set(bge_bm) != set(bm_pool) or set(qwen_bm) != set(bm_pool):
                raise SystemExit(f"{ds} {q}: BM25 reranker pool mismatch")

            for rr in RERANKERS:
                prow = primary[f"{ds}::{rr}"]["queries"][q]
                if list(map(str, prow["docs"])) != mx_pool:
                    raise ValueError(f"{ds}/{q}: dense scores out of order")
                prow_rel = prow["rel"]
                bge_primary = {str(d): float(v) for d, v in zip(prow["docs"], prow["rerank"])}
                # A and B use the same mxbai candidate pool and primary dense/rerank.
                for proto in ("A", "B"):
                    if proto == "A":
                        e5r, bmr, mxr = e5_full, bm_full, mp_mx_rank
                    else:
                        e5r, bmr, mxr = mp_e5_rank, mp_bm_rank, mp_mx_rank
                    r = eval_pool(mx_pool, prow["dense"],
                                  [bge_primary[d] for d in mx_pool],
                                  e5r, bmr, mxr, prow_rel)
                    ds_out["protocols"][proto][rr][q] = r
                    ds_out["per_query"][proto][rr][q] = r
                # C and D use BM25 candidate pool.
                for proto in ("C", "D"):
                    if proto == "C":
                        e5r, bmr, mxr = e5_full, bm_full, mx_full
                    else:
                        e5r, bmr, mxr = bp_e5_rank, bp_bm_rank, bp_mx_rank
                    rerank = [bge_bm[d] if rr == "bge" else qwen_bm[d] for d in bm_pool]
                    r = eval_pool(bm_pool, bp_mx_scores, rerank, e5r, bmr, mxr, prow_rel)
                    ds_out["protocols"][proto][rr][q] = r
                    ds_out["per_query"][proto][rr][q] = r
        # aggregate
        agg = {}
        for proto in ("A", "B", "C", "D"):
            agg[proto] = {}
            methods = ["two_way_rrf_k15", "three_way_rrf_k15", "three_way_rrf_k25",
                       "two_stage_k15", "full_k100"]
            for m in methods:
                cells = {}
                for rr in RERANKERS:
                    cells[rr] = {}
                    for q in qids:
                        pass
                # dataset reranker means and per-query reranker averages
                per_rr = {}
                for rr in RERANKERS:
                    per_rr[rr] = float(np.mean([ds_out["protocols"][proto][rr][q][m]
                                                for q in qids]))
                per_q_avg = np.asarray([
                    np.mean([ds_out["protocols"][proto][rr][q][m] for rr in RERANKERS])
                    for q in qids
                ])
                agg[proto][m] = {"reranker_mean": float(per_q_avg.mean()),
                                  "by_reranker": per_rr,
                                  "qid_scores_reranker_avg": per_q_avg.tolist()}
        ds_out["qids"] = qids
        ds_out.pop("per_query", None)
        ds_out["aggregate"] = agg
        all_results[ds] = ds_out
        print("evaluated", ds, len(qids), flush=True)

    # Macro across datasets, binding rerankers per query, dataset-equal bootstrap.
    macro = {}
    for proto in ("A", "B", "C", "D"):
        macro[proto] = {}
        for m in ["two_way_rrf_k15", "three_way_rrf_k15", "three_way_rrf_k25",
                  "two_stage_k15", "full_k100"]:
            per_ds = {ds: all_results[ds]["aggregate"][proto][m]["qid_scores_reranker_avg"]
                      for ds in datasets}
            qs = {ds: all_results[ds]["qids"] for ds in datasets}
            ds_means = {ds: float(np.mean(per_ds[ds])) for ds in datasets}
            by_rr = {}
            for rr in RERANKERS:
                by_rr[rr] = {
                    ds: float(np.mean([all_results[ds]["protocols"][proto][rr][q][m]
                                       for q in qs[ds]])) for ds in datasets
                }
            macro[proto][m] = {"by_dataset": ds_means,
                               "macro": float(np.mean(list(ds_means.values()))),
                               "by_dataset_reranker": by_rr}
    # Comparisons with stratified bootstrap: protocol effects (P2-P1 per query)
    comp = {}
    for method in ["two_way_rrf_k15", "three_way_rrf_k15", "three_way_rrf_k25",
                   "two_stage_k15", "full_k100"]:
        for p1, p2 in (("A", "B"), ("A", "C"), ("A", "D"), ("B", "D"), ("C", "D"),
                       ("A", "A"), ("B", "B"), ("D", "D")):
            if p1 == p2:
                continue
            diffs = {}
            for ds in datasets:
                vals1 = {q: np.mean([all_results[ds]["protocols"][p1][rr][q][method]
                                     for rr in RERANKERS])
                         for q in all_results[ds]["qids"]}
                vals2 = {q: np.mean([all_results[ds]["protocols"][p2][rr][q][method]
                                     for rr in RERANKERS])
                         for q in all_results[ds]["qids"]}
                diffs[ds] = [float(vals2[q] - vals1[q]) for q in all_results[ds]["qids"]]
            comp[f"{method}::{p2}-{p1}"] = {
                "mean": float(np.mean([np.mean(diffs[ds]) for ds in datasets])),
                "bootstrap": stratified_bootstrap(diffs, draws=10000, seed=SEED),
                "by_dataset": {ds: float(np.mean(diffs[ds])) for ds in datasets},
            }
    out = {
        "protocol": {
            "bm25_alignment": "doc-id-v2",
            "datasets": list(datasets),
            "rerankers": list(RERANKERS),
            "budgets": {"rerank_k": 15, "stage1_k": 25, "full_k": 100},
            "definitions": {
                "A": "mxbai top100 candidates; full-corpus mxbai/E5/BM25 ranks within their top100",
                "B": "mxbai top100 candidates; E5/BM25 ranks recomputed inside that pool",
                "C": "BM25 top100 candidates; full-corpus ranks mapped (missing rank -> no support)",
                "D": "BM25 top100 candidates; all three ranks recomputed inside that pool",
            },
            "final_fusion": "Z(mxbai)+Z(reranker)+P(E5 rank); BM25 excluded",
            "metric": "nDCG@10 with full official qrels",
            "bootstrap": "dataset-stratified paired bootstrap, rerankers bound per query, 10000 draws",
        },
        "datasets": all_results,
        "macro": macro,
        "comparisons": comp,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(out_path, "xt", encoding="utf-8") as f:
        json.dump(out, f)
    print("wrote", out_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--make-requests", action="store_true")
    ap.add_argument("--evaluate", action="store_true")
    ap.add_argument("--datasets", default="scifact,nfcorpus,fiqa")
    ap.add_argument("--out-dir", type=Path)
    ap.add_argument("--scores-dir", type=Path)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    if args.make_requests:
        make_requests(datasets, args.out_dir)
    if args.evaluate:
        evaluate(datasets, args.scores_dir, args.out)


if __name__ == "__main__":
    main()
