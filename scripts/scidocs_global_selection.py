#!/usr/bin/env python3
"""Global fixed-budget selection on SciDocs using frozen three-way RRF.

The candidate pool is the mxbai top-100.  Standard truncated RRF selects K
documents using mxbai, E5 and BM25 ranks (a missing rank contributes zero).
The selected documents are reranked with the cached BGE-M3 scores and fused
with the existing equal-z mxbai/reranker/E5 formula.  Only 1,000 test queries
and 25,657 documents are used; no qrels enter selection or reranking.

Two three-way K100 strong baselines are reported as sensitivity checks:
  support20: z(mxbai) + z(BGE) + 20/(19+r_E5) + 20/(19+r_BM25)
  support10: z(mxbai) + z(BGE) + 10/(19+r_E5) + 10/(19+r_BM25)
The second keeps the total support-term weight equal to the existing K100+E5
baseline (20) while using both auxiliary retrievers.  A reranker-free RRF
baseline is also included for reference.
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
from selection_common import (  # noqa: E402
    bootstrap,
    global_selection,
    pool_ndcg,
    rank_map,
    triple_rrf_scores,
)

BUDGETS = (10, 15, 20, 25, 30, 40, 50, 100)


def load_rows(path):
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as handle:
        payload = json.load(handle)
    return {str(row["qid"]): row for row in payload["rows"]}


def support_term(ranks, docs, weight=20.0):
    return np.asarray(
        [weight / (19.0 + ranks[d]) if d in ranks else 0.0 for d in docs],
        dtype=float,
    )


def fused_ndcg(docs, dense, rerank, rel, e5rank, bmrank, pool, mode):
    pool = list(pool)
    md, sd = float(np.mean(dense[pool])), float(np.std(dense[pool]))
    mr, sr = float(np.mean(rerank[pool])), float(np.std(rerank[pool]))
    fused = (dense[pool] - md) / (sd if sd else 1.0) + (
        rerank[pool] - mr
    ) / (sr if sr else 1.0)
    if mode == "e5":
        fused = fused + support_term(e5rank, [docs[i] for i in pool], 20.0)
    elif mode == "support20":
        docs_pool = [docs[i] for i in pool]
        fused = (
            fused
            + support_term(e5rank, docs_pool, 20.0)
            + support_term(bmrank, docs_pool, 20.0)
        )
    elif mode == "support10":
        docs_pool = [docs[i] for i in pool]
        fused = (
            fused
            + support_term(e5rank, docs_pool, 10.0)
            + support_term(bmrank, docs_pool, 10.0)
        )
    elif mode == "rrf_only":
        scores = triple_rrf_scores(
            [docs[i] for i in pool], e5rank, bmrank
        )
        order = np.argsort(-scores, kind="stable")[:10]
        return ndcg10([docs[pool[i]] for i in order], rel)
    elif mode == "none":
        pass
    else:
        raise ValueError(f"unknown mode: {mode}")
    order = np.argsort(-fused, kind="stable")[:10]
    return ndcg10([docs[pool[i]] for i in order], rel)


def evaluate(mxbai_path, e5_path, qrels_spec, budgets=BUDGETS, do_bootstrap=True, dataset="scidocs"):
    mxbai = load_rows(mxbai_path)
    e5 = load_rows(e5_path)
    qrels = load_qrels(dataset, qrels_spec)
    qids = sorted(set(mxbai) & set(e5) & set(qrels))
    per_query = []
    for qid in qids:
        row = mxbai[qid]
        docs = [str(x) for x in row["mxbai_docs"]]
        if len(docs) < 100:
            continue
        dense = np.asarray(row["mxbai_dense"], dtype=float)
        rerank = np.asarray(row["mxbai_bge"], dtype=float)
        bmrank = rank_map({"docs": row["bm25_docs"]})
        e5rank = rank_map(e5[qid])
        rel = {str(d): int(g) for d, g in qrels[qid].items()}
        out = {
            "qid": qid,
            "n_relevant_full": sum(g > 0 for g in rel.values()),
            "rrf_top25_tail": int(
                sum(i >= 30 for i in global_selection(docs, e5rank, bmrank, 25))
            ),
            "rrf_top25_head": int(
                sum(i < 30 for i in global_selection(docs, e5rank, bmrank, 25))
            ),
        }
        for k in budgets:
            idx = global_selection(docs, e5rank, bmrank, k)
            out[f"rrf_k{k}"] = pool_ndcg(
                docs, dense, rerank, idx, rel, e5rank=e5rank
            )
            out[f"sequential_k{k}"] = pool_ndcg(
                docs, dense, rerank, list(range(k)), rel, e5rank=e5rank
            )
        all_idx = list(range(100))
        out["k100"] = fused_ndcg(
            docs, dense, rerank, rel, e5rank, bmrank, all_idx, "none"
        )
        for mode in ("e5", "support20", "support10", "rrf_only"):
            out[f"k100_{mode}"] = fused_ndcg(
                docs, dense, rerank, rel, e5rank, bmrank, all_idx, mode
            )
        per_query.append(out)

    summary = {
        "dataset": dataset,
        "queries": len(per_query),
        "candidate_pool": "mxbai top-100",
        "selector": "standard truncated three-way RRF over mxbai/E5/BM25; missing rank contributes zero",
        "budgets": list(budgets),
        "means": {},
        "selection": {
            "rrf_top25_mean_head": float(
                np.mean([r["rrf_top25_head"] for r in per_query])
            ),
            "rrf_top25_mean_tail": float(
                np.mean([r["rrf_top25_tail"] for r in per_query])
            ),
        },
    }
    names = []
    for k in budgets:
        names.extend((f"rrf_k{k}", f"sequential_k{k}"))
    names.extend(
        ("k100", "k100_e5", "k100_support20", "k100_support10", "k100_rrf_only")
    )
    for name in names:
        summary["means"][name] = float(np.mean([r[name] for r in per_query]))
    comparisons = {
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
    summary["comparisons"] = (
        {
            label: bootstrap([r[a] - r[b] for r in per_query])
            for label, (a, b) in comparisons.items()
        }
        if do_bootstrap
        else {}
    )
    return {"summary": summary, "per_query": per_query}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mxbai-report", type=Path, required=True)
    ap.add_argument("--e5-report", type=Path, required=True)
    ap.add_argument("--qrels", required=True, help="TSV or archive.zip::member")
    ap.add_argument("--dataset", default="scidocs")
    ap.add_argument("--budgets", default=",".join(map(str, BUDGETS)))
    ap.add_argument("--skip-bootstrap", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    budgets = tuple(int(x) for x in args.budgets.split(",") if x.strip())
    result = evaluate(
        args.mxbai_report, args.e5_report, args.qrels, budgets=budgets,
        do_bootstrap=not args.skip_bootstrap, dataset=args.dataset,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print(json.dumps(result["summary"], ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
