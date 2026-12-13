"""Trace deep relevant documents across the two first-stage retrievers.

For each dataset and reranker, this script starts from the documents that are
relevant and rank 31-100 in one retriever, then records where the *same*
documents occur in the other retriever (1-30, 31-100, or outside its top-100).
It also checks whether each document enters the equal-z fused top-10 at K=100
and computes its marginal nDCG@10 contribution (full top-10 minus top-10 with
that document removed).

The primary results are:

  * FiQA / BGE: 41 of 43 BM25-deep entrants are already mxbai top-30.
  * FiQA / Qwen: 34 of 38.
  * NFCorpus / BGE: 19 of 27.
  * NFCorpus / Qwen: 33 of 40.

Both directions are emitted, so the design is symmetric rather than only
asking what BM25 contributes to a dense pool.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from depth_analysis_common import (
    fused_ranking,
    load_json,
    load_qrels,
    ndcg10,
)

DEFAULTS = {
    "scifact": {
        "dense": "results/analysis/scifact_official_depth_20261213.json.gz",
        "bm25": "results/analysis/bm25_scifact_v2_20261213.json.gz",
        "qwen_dense": "results/analysis/qwen_scifact_20261213.json.gz",
        "qwen_bm25": "results/analysis/qwen_bm25_scifact_20261213.json.gz",
    },
    "nfcorpus": {
        "dense": "results/analysis/nfcorpus_official_depth_20261213.json.gz",
        "bm25": "results/analysis/bm25_nfcorpus_v2_20261213.json.gz",
        "qwen_dense": "results/analysis/qwen_nfcorpus_20261213.json.gz",
        "qwen_bm25": "results/analysis/qwen_bm25_nfcorpus_20261213.json.gz",
    },
    "fiqa": {
        "dense": "results/analysis/fiqa_untouched_20261213.json.gz",
        "bm25": "results/analysis/bm25_fiqa_v2_20261213.json.gz",
        "qwen_dense": "results/analysis/qwen_fiqa_20261213.json.gz",
        "qwen_bm25": "results/analysis/qwen_bm25_fiqa_20261213.json.gz",
    },
}


def rows_by_qid(report: dict) -> dict[str, dict]:
    return {str(r["qid"]): r for r in report["rows"]}


def rank_map(row: dict) -> dict[str, int]:
    return {str(doc): i + 1 for i, doc in enumerate(row["docs"])}


def trace(candidate: dict, other: dict, qrels: dict[str, dict[str, int]], direction: str, reranker: str) -> tuple[list[dict], dict]:
    """Trace candidate-deep relevant documents into the other retriever."""
    cq = rows_by_qid(candidate)
    oq = rows_by_qid(other)
    if set(cq) != set(oq):
        raise ValueError(f"query mismatch: {len(set(cq) - set(oq))} only candidate, {len(set(oq) - set(cq))} only other")

    per_doc: list[dict] = []
    summary = {
        "direction": direction,
        "reranker": reranker,
        "dataset": candidate.get("dataset"),
        "deep_relevant": 0,
        "entered_top10": 0,
        "bucket_1_30": 0,
        "bucket_31_100": 0,
        "bucket_outside_100": 0,
        "entered_bucket_1_30": 0,
        "entered_bucket_31_100": 0,
        "entered_bucket_outside_100": 0,
        "marginal_ndcg_sum": 0.0,
    }

    for qid in sorted(cq):
        c = cq[qid]
        o = oq[qid]
        rel = qrels.get(qid, {})
        oranks = rank_map(o)
        cranks = rank_map(c)
        top10 = fused_ranking(c)
        base = ndcg10(top10, rel)
        cdeep = [str(d) for d in c["docs"][30:100] if rel.get(str(d), 0) > 0]
        summary["deep_relevant"] += len(cdeep)
        for doc in cdeep:
            other_rank = oranks.get(doc, 101)
            entered = doc in top10
            marginal = 0.0
            if entered:
                without = [d for d in top10 if d != doc]
                # Keep ten positions by padding with candidates outside the
                # observed top-10; this is a leave-one-out nDCG diagnostic.
                used = set(without)
                for d in c["docs"]:
                    if len(without) >= 10:
                        break
                    if d not in used:
                        without.append(str(d))
                        used.add(d)
                marginal = base - ndcg10(without, rel)
                summary["entered_top10"] += 1
                summary["marginal_ndcg_sum"] += marginal
                bucket = "1_30" if other_rank <= 30 else "31_100" if other_rank <= 100 else "outside_100"
                summary[f"entered_bucket_{bucket}"] += 1
            bucket = "1_30" if other_rank <= 30 else "31_100" if other_rank <= 100 else "outside_100"
            summary[f"bucket_{bucket}"] += 1
            per_doc.append({
                "dataset": candidate.get("dataset"),
                "direction": direction,
                "reranker": reranker,
                "qid": qid,
                "docid": doc,
                "rank_candidate": cranks[doc],
                "rank_other": other_rank,
                "other_bucket": bucket,
                "rel": int(rel.get(doc, 0)),
                "candidate_reranker_score": float(c["bge"][cranks[doc] - 1]),
                "entered_top10": bool(entered),
                "marginal_ndcg10": float(marginal),
            })

    for k in ("deep_relevant", "entered_top10", "bucket_1_30", "bucket_31_100", "bucket_outside_100", "entered_bucket_1_30", "entered_bucket_31_100", "entered_bucket_outside_100"):
        summary[k] = int(summary[k])
    summary["marginal_ndcg_sum"] = float(summary["marginal_ndcg_sum"])
    summary["share_entrants_already_other_top30"] = (
        summary["entered_bucket_1_30"] / summary["entered_top10"] if summary["entered_top10"] else None
    )
    return per_doc, summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", choices=sorted(DEFAULTS), required=True)
    ap.add_argument("--dense-report", type=Path)
    ap.add_argument("--bm25-report", type=Path)
    ap.add_argument("--qwen-dense-report", type=Path)
    ap.add_argument("--qwen-bm25-report", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--csv", type=Path)
    args = ap.parse_args()

    defaults = DEFAULTS[args.dataset]
    paths = {
        "dense": args.dense_report or Path(defaults["dense"]),
        "bm25": args.bm25_report or Path(defaults["bm25"]),
        "qwen_dense": args.qwen_dense_report or Path(defaults["qwen_dense"]),
        "qwen_bm25": args.qwen_bm25_report or Path(defaults["qwen_bm25"]),
    }
    reports = {name: load_json(path) for name, path in paths.items()}
    qrels = load_qrels(args.dataset)

    all_docs: list[dict] = []
    summaries = []
    for reranker, cand_key, other_key in (
        ("BGE", "bm25", "dense"),
        ("Qwen", "qwen_bm25", "qwen_dense"),
    ):
        docs, summary = trace(reports[cand_key], reports[other_key], qrels, "candidate_bm25_to_dense", reranker)
        all_docs.extend(docs)
        summaries.append(summary)
    for reranker, cand_key, other_key in (
        ("BGE", "dense", "bm25"),
        ("Qwen", "qwen_dense", "qwen_bm25"),
    ):
        docs, summary = trace(reports[cand_key], reports[other_key], qrels, "candidate_dense_to_bm25", reranker)
        all_docs.extend(docs)
        summaries.append(summary)

    result = {
        "dataset": args.dataset,
        "qrels": "full test qrels; ideal DCG includes all judged relevant documents",
        "metric": "linear-gain nDCG@10",
        "reports": {name: str(path) for name, path in paths.items()},
        "summary": summaries,
        "documents": all_docs,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)

    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        fields = list(all_docs[0]) if all_docs else []
        with open(args.csv, "w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(all_docs)

    for s in summaries:
        print(json.dumps(s, ensure_ascii=False))


if __name__ == "__main__":
    main()
