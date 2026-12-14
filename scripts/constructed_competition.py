#!/usr/bin/env python3
"""Constructed competitor-source mixes for the K30 prefix.

K100 is held fixed per query as a round-robin union of the BM25 and dense
top-100 lists.  K30 is then built from a (n_bm25, n_mxbai) split, with the
remaining slots filled from the two source rankings.  The reranker scores and
the full qrels are unchanged.  This isolates how the *source composition* of
the shallow candidate set changes the benefit of reranking to 100.
"""
from __future__ import annotations

import argparse
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from depth_analysis_common import load_qrels, mean_ci, ndcg10

RATIOS = [(30, 0), (28, 2), (20, 10), (10, 20), (2, 28), (0, 30)]


def load_report(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def row_map(report):
    return {str(r["qid"]): r for r in report["rows"]}


def round_robin(a, b, limit=100):
    out, seen = [], set()
    for i in range(max(len(a), len(b))):
        for seq in (a, b):
            if i < len(seq):
                d = str(seq[i])
                if d not in seen:
                    seen.add(d)
                    out.append(d)
                    if len(out) == limit:
                        return out
    return out


def mix_prefix(bm25_docs, dense_docs, n_bm25, n_dense, limit=30):
    out, seen = [], set()

    def add(d):
        d = str(d)
        if d not in seen and len(out) < limit:
            seen.add(d)
            out.append(d)

    for d in bm25_docs[:n_bm25]:
        add(d)
    for d in dense_docs[:n_dense]:
        add(d)
    # Fill duplicates from the two full rankings, BM25 first.
    for d in bm25_docs:
        add(d)
    for d in dense_docs:
        add(d)
    if len(out) != limit:
        raise ValueError(f"could not construct {limit} candidates: {len(out)}")
    return out


def bge_for(doc, bm25_row, dense_row, bm25_map, dense_map):
    if doc in dense_map:
        return float(dense_map[doc])
    if doc in bm25_map:
        return float(bm25_map[doc])
    raise KeyError(f"missing BGE score for {doc}")


def rank_ndcg(docs, scores, rel):
    order = sorted(range(len(docs)), key=lambda i: (-scores[i], docs[i]))[:10]
    return ndcg10([docs[i] for i in order], rel)


def bootstrap(vals, B=2000, seed=20261214):
    vals = np.asarray(vals, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(vals), size=(B, len(vals)))
    means = vals[idx].mean(axis=1)
    return float(vals.mean()), [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--dense-report", type=Path, required=True)
    ap.add_argument("--bm25-report", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--qrels", default=None, help="TSV or archive.zip::member")
    args = ap.parse_args()

    qrels = load_qrels(args.dataset, args.qrels)
    dense = row_map(load_report(args.dense_report))
    bm25 = row_map(load_report(args.bm25_report))
    qids = sorted(set(dense) & set(bm25) & set(qrels))
    print(f"{args.dataset}: {len(qids)} queries", flush=True)

    per_query = []
    for qid in qids:
        dr, br = dense[qid], bm25[qid]
        dense_docs = [str(x) for x in dr["docs"]]
        bm25_docs = [str(x) for x in br["docs"]]
        dense_map = {str(d): float(s) for d, s in zip(dr["docs"], dr["bge"])}
        bm25_map = {str(d): float(s) for d, s in zip(br["docs"], br["bge"])}
        rel = {str(d): int(g) for d, g in qrels[qid].items()}
        gold = {d for d, g in rel.items() if g > 0}

        fixed100 = round_robin(bm25_docs, dense_docs, 100)
        k100_scores = [bge_for(d, br, dr, bm25_map, dense_map) for d in fixed100]
        ndcg100 = rank_ndcg(fixed100, k100_scores, rel)

        row = {"qid": qid, "n_relevant_full": len(gold), "ndcg100": ndcg100, "ratios": {}}
        for n_bm25, n_dense in RATIOS:
            docs = mix_prefix(bm25_docs, dense_docs, n_bm25, n_dense, 30)
            scores = [bge_for(d, br, dr, bm25_map, dense_map) for d in docs]
            ndcg30 = rank_ndcg(docs, scores, rel)
            rel_docs = [d for d in docs if d in gold]
            non_rel = [d for d in docs if d not in gold]
            # Pairwise BGE win rate: relevant above non-relevant within K30.
            wins = ties = pairs = 0
            for rd in rel_docs:
                sr = bge_for(rd, br, dr, bm25_map, dense_map)
                for nd in non_rel:
                    sn = bge_for(nd, br, dr, bm25_map, dense_map)
                    pairs += 1
                    if sr > sn:
                        wins += 1
                    elif sr == sn:
                        ties += 1
            row["ratios"][f"{n_bm25}+{n_dense}"] = {
                "ndcg30": ndcg30,
                "depth_gain": ndcg100 - ndcg30,
                "n_relevant30": len(rel_docs),
                "recall30": len(rel_docs) / max(1, len(gold)),
                "bge_win": (wins + 0.5 * ties) / pairs if pairs else None,
                "bge_pairs": pairs,
            }
        per_query.append(row)

    summary = {}
    for name in [f"{a}+{b}" for a, b in RATIOS]:
        g = np.asarray([r["ratios"][name]["depth_gain"] for r in per_query], dtype=float)
        n30 = float(np.mean([r["ratios"][name]["ndcg30"] for r in per_query]))
        n100 = float(np.mean([r["ndcg100"] for r in per_query]))
        mean, ci = bootstrap(g)
        wins = [r["ratios"][name]["bge_win"] for r in per_query if r["ratios"][name]["bge_win"] is not None]
        summary[name] = {
            "ndcg30": n30,
            "ndcg100": n100,
            "depth_gain": mean,
            "depth_gain_ci95": ci,
            "mean_relevant30": float(np.mean([r["ratios"][name]["n_relevant30"] for r in per_query])),
            "mean_recall30": float(np.mean([r["ratios"][name]["recall30"] for r in per_query])),
            "mean_bge_win": float(np.mean(wins)) if wins else None,
            "queries_with_bge_pairs": len(wins),
        }
    payload = {
        "dataset": args.dataset,
        "protocol": "K100 fixed round-robin union of BM25/dense top100; K30 prefix source mix; BGE reranker; official linear-gain nDCG@10 over full qrels",
        "n_queries": len(per_query),
        "ratios": summary,
        "per_query": per_query,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=1)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
