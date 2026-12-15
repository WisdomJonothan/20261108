#!/usr/bin/env python3
"""Frozen K25 / K100 and exact K15 analysis for reports from new_dataset_pipeline.py.

Reports both the frozen three-way RRF budgets and the exact two-stage K15
protocol (and its two-way RRF K15 baseline).  If the dense candidate pool was
restricted externally (for example to the union of BM25 top-100 lists), pass
--protocol to label that deviation in the output.  The two-stage selector still
sees only the candidate universe present in the report; it does not recover a
missing open-corpus mxbai candidate.
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from depth_analysis_common import load_qrels, ndcg10  # noqa: E402
from selection_common import bootstrap, global_selection, pool_ndcg, rank_map, triple_rrf_scores, two_way_rrf_scores  # noqa: E402
from two_stage_selector import baseline_indices, pool_ndcg_from_pool, two_stage_indices  # noqa: E402

BUDGETS = (10, 15, 20, 25, 30, 40, 50, 100)


def load_gz(path):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as f:
        return json.load(f)


def support_term(ranks, docs, weight):
    return np.asarray([weight / (19.0 + ranks[d]) if d in ranks else 0.0 for d in docs], float)


def fused_ndcg(docs, dense, rerank, rel, e5rank, bmrank, pool, mode):
    pool = list(pool)
    dense = np.asarray(dense, float); rerank = np.asarray(rerank, float)
    md, sd = float(dense[pool].mean()), float(dense[pool].std())
    mr, sr = float(rerank[pool].mean()), float(rerank[pool].std())
    fused = (dense[pool] - md) / (sd or 1.0) + (rerank[pool] - mr) / (sr or 1.0)
    dp = [docs[i] for i in pool]
    if mode == "e5":
        fused = fused + support_term(e5rank, dp, 20.0)
    elif mode == "support20":
        fused = fused + support_term(e5rank, dp, 20.0) + support_term(bmrank, dp, 20.0)
    elif mode == "support10":
        fused = fused + support_term(e5rank, dp, 10.0) + support_term(bmrank, dp, 10.0)
    elif mode == "rrf_only":
        sc = triple_rrf_scores(dp, e5rank, bmrank)
        return ndcg10([dp[i] for i in np.argsort(-sc, kind="stable")[:10]], rel)
    elif mode != "none":
        raise ValueError(mode)
    return ndcg10([dp[i] for i in np.argsort(-fused, kind="stable")[:10]], rel)


def single_swap(docs, e5rank, bmrank, dual):
    """Keep 14 documents, replace weakest by best BM25 outsider, ties by dense order."""
    if len(set(dual)) != 15 or len(docs) != 100 or len(set(docs)) != 100:
        raise ValueError("single-swap requires a unique top-100 pool and 15 unique indices")
    scores = two_way_rrf_scores(docs, e5rank)
    drop = min(dual, key=lambda i: (scores[i], i))
    outside = [i for i in range(len(docs)) if i not in dual]
    add = min(outside, key=lambda i: (bmrank.get(docs[i], 1000), i))
    keep = [i for i in dual if i != drop]
    return keep + [add], keep + [outside[0]]


def evaluate(rows_path, e5_path, qrels_path, dataset, qwen_path=None, protocol="mxbai top-100"):
    mx = {str(r["qid"]): r for r in load_gz(rows_path)["rows"]}
    e5 = {str(r["qid"]): r for r in load_gz(e5_path)["rows"]}
    qw = {}
    if qwen_path:
        qw = {str(r["qid"]): r for r in load_gz(qwen_path)["rows"]}
    qrels = load_qrels(dataset, qrels_path)
    qids = sorted(set(mx) & set(e5) & set(qrels))
    out = {"summary": {"dataset": dataset, "queries": len(qids), "candidate_pool": protocol,
                       "selector": "frozen standard three-way RRF (mxbai/E5/BM25, missing rank=0)",
                       "qwen_available": bool(qw)}, "rerankers": {}, "per_query": {}}
    for rrname, score_key in (("bge", "mxbai_bge"), ("qwen", "bge")):
        if rrname == "qwen" and not qw:
            continue
        per = []
        for q in qids:
            row = mx[q]
            if rrname == "qwen":
                qrow = qw.get(q)
                if not qrow or [str(x) for x in qrow.get("docs", [])] != [str(x) for x in row["mxbai_docs"]]:
                    continue
                rerank = np.asarray(qrow["bge"], float)
            else:
                rerank = np.asarray(row[score_key], float)
            docs = [str(x) for x in row["mxbai_docs"]]
            dense = np.asarray(row["mxbai_dense"], float)
            e5rank = rank_map(e5[q])
            bmrank = rank_map({"docs": [str(x) for x in row.get("bm25_docs", [])]})
            rel = {str(d): int(g) for d, g in qrels[q].items()}
            rec = {"qid": q, "n_relevant_full": sum(g > 0 for g in rel.values())}
            exact_row = {
                "docs": docs, "dense": dense, "rerank": rerank,
                "e5rank": e5rank, "bmrank": bmrank, "rel": rel,
            }
            idx_two_way = baseline_indices(exact_row, 15)
            idx_two_stage = two_stage_indices(exact_row)
            rec["two_way_rrf_k15"] = float(pool_ndcg(docs, dense, rerank, idx_two_way, rel, e5rank=e5rank))
            rec["two_stage_k15"] = float(pool_ndcg_from_pool(exact_row, idx_two_stage))
            swap, dense_swap = single_swap(docs, e5rank, bmrank, idx_two_way)
            for key, pool in (("bm25_swap_k15", swap), ("dense_swap_k15", dense_swap)):
                rec[key] = float(pool_ndcg(docs, dense, rerank, pool, rel, e5rank=e5rank))
            idx25 = global_selection(docs, e5rank, bmrank, 25)
            rec.update({"rrf_top25_tail": int(sum(i >= 30 for i in idx25)),
                        "rrf_top25_head": int(sum(i < 30 for i in idx25))})
            for k in BUDGETS:
                idx = global_selection(docs, e5rank, bmrank, k)
                rec[f"rrf_k{k}"] = pool_ndcg(docs, dense, rerank, idx, rel, e5rank=e5rank)
                rec[f"sequential_k{k}"] = pool_ndcg(docs, dense, rerank, list(range(k)), rel, e5rank=e5rank)
            for mode in ("none", "e5", "support20", "support10", "rrf_only"):
                rec[f"k100_{mode}" if mode != "none" else "k100"] = fused_ndcg(
                    docs, dense, rerank, rel, e5rank, bmrank, list(range(len(docs))), mode)
            per.append(rec)
        if not per:
            continue
        summary = {k: float(np.mean([r[k] for r in per])) for k in per[0]
                   if k not in ("qid", "n_relevant_full", "rrf_top25_head", "rrf_top25_tail")}
        summary["mean_head"] = float(np.mean([r["rrf_top25_head"] for r in per]))
        summary["mean_tail"] = float(np.mean([r["rrf_top25_tail"] for r in per]))
        comparisons = {
            "two_stage_k15_vs_two_way_rrf_k15": ("two_stage_k15", "two_way_rrf_k15"),
            "two_stage_k15_vs_rrf_k25": ("two_stage_k15", "rrf_k25"),
            "two_stage_k15_vs_k100_e5": ("two_stage_k15", "k100_e5"),
            "two_way_rrf_k15_vs_sequential_k15": ("two_way_rrf_k15", "sequential_k15"),
            "rrf_k25_vs_sequential_k25": ("rrf_k25", "sequential_k25"),
            "rrf_k25_vs_k100_e5": ("rrf_k25", "k100_e5"),
            "rrf_k25_vs_k100_support20": ("rrf_k25", "k100_support20"),
            "rrf_k25_vs_k100_support10": ("rrf_k25", "k100_support10"),
            "rrf_k25_vs_k100": ("rrf_k25", "k100"),
            "rrf_k25_vs_k100_rrf_only": ("rrf_k25", "k100_rrf_only"),
            "rrf_k40_vs_k100_e5": ("rrf_k40", "k100_e5"),
            "k100_support20_vs_k100_e5": ("k100_support20", "k100_e5"),
            "k100_support10_vs_k100_e5": ("k100_support10", "k100_e5"),
            "k100_e5_vs_k100": ("k100_e5", "k100"),
        }
        summary["comparisons"] = {name: bootstrap([r[a] - r[b] for r in per]) for name, (a, b) in comparisons.items()}
        out["rerankers"][rrname] = summary
        out["per_query"][rrname] = per
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=Path, required=True)
    ap.add_argument("--e5", type=Path, required=True)
    ap.add_argument("--qwen", type=Path)
    ap.add_argument("--qrels", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--protocol", default="mxbai top-100")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    res = evaluate(args.rows, args.e5, args.qrels, args.dataset, args.qwen, args.protocol)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in res["rerankers"].items()}, ensure_ascii=False, indent=1)[:12000])


if __name__ == "__main__":
    main()
