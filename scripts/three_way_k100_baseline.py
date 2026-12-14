#!/usr/bin/env python3
"""Three-way support fusion at K100 on the primary BEIR collections.

The candidate pool is the mxbai top-100 (already reranked by BGE and, where
available, Qwen).  The existing K100+E5 baseline is

    z(mxbai) + z(reranker) + 20 / (19 + r_E5).

Two same-pool K100 strong baselines add BM25 rank support:

    support20: + 20 / (19 + r_BM25)
    support10: use 10/(19+r_E5) + 10/(19+r_BM25), keeping support weight 20.

All z-statistics are computed on the 100 candidates.  A reranker-free
three-way RRF baseline and the E5/no-support baselines are also reported.
Evaluation uses linear-gain nDCG@10 on the full official qrels.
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
from selection_common import bootstrap, rank_map, triple_rrf_scores  # noqa: E402


def load_json(path):
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as handle:
        return json.load(handle)


def rows_by_qid(payload):
    rows = payload.get("rows", payload.get("per_query", []))
    return {str(row["qid"]): row for row in rows}


def score_map(row):
    return {str(d): float(s) for d, s in zip(row["docs"], row["bge"])}


def support(ranks, docs, weight):
    return np.asarray(
        [weight / (19.0 + ranks[d]) if d in ranks else 0.0 for d in docs],
        dtype=float,
    )


def eval_mode(docs, dense, rerank, rel, e5rank, bmrank, mode):
    md, sd = float(np.mean(dense)), float(np.std(dense))
    mr, sr = float(np.mean(rerank)), float(np.std(rerank))
    fused = (dense - md) / (sd if sd else 1.0) + (
        rerank - mr
    ) / (sr if sr else 1.0)
    if mode == "none":
        pass
    elif mode == "e5":
        fused = fused + support(e5rank, docs, 20.0)
    elif mode == "support20":
        fused = fused + support(e5rank, docs, 20.0) + support(bmrank, docs, 20.0)
    elif mode == "support10":
        fused = fused + support(e5rank, docs, 10.0) + support(bmrank, docs, 10.0)
    elif mode == "rrf_only":
        scores = triple_rrf_scores(docs, e5rank, bmrank)
        order = np.argsort(-scores, kind="stable")[:10]
        return ndcg10([docs[i] for i in order], rel)
    else:
        raise ValueError(mode)
    order = np.argsort(-fused, kind="stable")[:10]
    return ndcg10([docs[i] for i in order], rel)


def evaluate(dataset, dense_path, e5_path, bm25_path, qwen_path, qrels_path,
             k25_path=None):
    dense = rows_by_qid(load_json(dense_path))
    e5 = rows_by_qid(load_json(e5_path))
    bm25 = rows_by_qid(load_json(bm25_path))
    qwen = rows_by_qid(load_json(qwen_path)) if qwen_path else {}
    k25 = rows_by_qid(load_json(k25_path)) if k25_path else {}
    qrels = load_qrels(dataset, qrels_path)
    qids = sorted(set(dense) & set(e5) & set(bm25) & set(qrels))
    modes = ("none", "e5", "support20", "support10", "rrf_only")
    per_query = []
    for qid in qids:
        dr = dense[qid]
        docs = [str(d) for d in dr["docs"]]
        if len(docs) < 100:
            continue
        dense_scores = np.asarray(dr["dense"], dtype=float)
        bge_map = score_map(dr)
        bge = np.asarray([bge_map[d] for d in docs], dtype=float)
        e5rank = rank_map(e5[qid])
        bmrank = rank_map(bm25[qid])
        rel = {str(d): int(g) for d, g in qrels[qid].items()}
        row = {"qid": qid, "n_relevant_full": sum(g > 0 for g in rel.values())}
        for name, rerank in (("bge", bge), ("qwen", None)):
            if name == "qwen":
                if qid not in qwen:
                    continue
                qm_map = score_map(qwen[qid])
                if not all(d in qm_map for d in docs):
                    continue
                rerank = np.asarray([qm_map[d] for d in docs], dtype=float)
            values = {
                mode: float(eval_mode(
                    docs, dense_scores, rerank, rel, e5rank, bmrank, mode
                ))
                for mode in modes
            }
            values["k100"] = eval_mode(
                docs, dense_scores, rerank, rel, e5rank, bmrank, "none"
            )
            row[name] = values
        per_query.append(row)

    summary = {"dataset": dataset, "queries": len(per_query), "models": {}}
    for name in ("bge", "qwen"):
        rows = [r for r in per_query if name in r]
        if not rows:
            continue
        means = {
            mode: float(np.mean([r[name][mode] for r in rows]))
            for mode in modes
        }
        comparisons = {}
        for a, b in (
            ("support20", "e5"),
            ("support10", "e5"),
            ("e5", "none"),
            ("rrf_only", "e5"),
        ):
            comparisons[f"{a}_vs_{b}"] = bootstrap(
                [r[name][a] - r[name][b] for r in rows]
            )
        entry = {
            "queries": len(rows),
            "means": means,
            "comparisons": comparisons,
        }
        if k25:
            k25_pairs = [
                (
                    k25[r["qid"]][name]["rrf_k25"],
                    r[name]["support20"],
                    r[name]["e5"],
                )
                for r in rows
                if r["qid"] in k25 and name in k25[r["qid"]]
            ]
            if len(k25_pairs) == len(rows):
                entry["k25_mean"] = float(np.mean([x[0] for x in k25_pairs]))
                entry["k25_comparisons"] = {
                    "k25_vs_support20": bootstrap(
                        [x[0] - x[1] for x in k25_pairs]
                    ),
                    "k25_vs_e5": bootstrap(
                        [x[0] - x[2] for x in k25_pairs]
                    ),
                }
        summary["models"][name] = entry
    return {"summary": summary, "per_query": per_query}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--dense-report", type=Path, required=True)
    ap.add_argument("--e5-report", type=Path, required=True)
    ap.add_argument("--bm25-report", type=Path, required=True)
    ap.add_argument("--qwen-report", type=Path, default=None)
    ap.add_argument("--k25-report", type=Path, default=None)
    ap.add_argument("--qrels", default=None)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    result = evaluate(
        args.dataset, args.dense_report, args.e5_report, args.bm25_report,
        args.qwen_report, args.qrels, k25_path=args.k25_report,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(result, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )
    print(json.dumps(result["summary"], ensure_ascii=False, indent=1))
    return result


if __name__ == "__main__":
    main()
