"""FiQA untouched-test analysis under the official linear-gain nDCG.

Reads the full per-query cache written by ``fiqa_untouched_eval.py`` (each row
contains the dense top-100 candidates, dense scores, BGE scores, and the qrels
for those candidates) and adds:

* the 2x2 A/B/C/D decomposition and paired query-bootstrap intervals;
* the true depth oracle over the full qrels (relevant documents missing from
  the pool are penalised), candidate recall, and deep-relevant counts;
* the fusion capture fraction.

The FiQA qrels are read from the original BEIR file; no FiQA labels enter any
scoring, normalization, or depth choice.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
from pathlib import Path

import numpy as np

from beir_metrics import ndcg_at_10


def load_qrels(path: Path):
    qrels = {}
    with open(path, encoding="utf-8") as stream:
        next(stream, None)
        for line in stream:
            qid, docid, grade = line.rstrip("\n").split("\t")[:3]
            qrels.setdefault(str(qid), {})[str(docid)] = int(grade)
    return qrels


def ranking(values):
    return np.argsort(-np.asarray(values, dtype=float), kind="stable")


def fusion(dense, bge, k, stats_k):
    d = np.asarray(dense, dtype=float)
    b = np.asarray(bge, dtype=float)
    dz = (d - d[:stats_k].mean()) / (d[:stats_k].std(ddof=0) or 1.0)
    bz = (b - b[:stats_k].mean()) / (b[:stats_k].std(ddof=0) or 1.0)
    return ranking((dz + bz)[:k])


def interval(values, draws=4000, seed=17):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) < 2:
        return None
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(draws, len(values)))
    means = values[idx].mean(axis=1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def fusion_lambda(dense, bge, k, stats_k, lam):
    d = np.asarray(dense, dtype=float)
    b = np.asarray(bge, dtype=float)
    dz = (d - d[:stats_k].mean()) / (d[:stats_k].std(ddof=0) or 1.0)
    bz = (b - b[:stats_k].mean()) / (b[:stats_k].std(ddof=0) or 1.0)
    return ranking((dz + lam * bz)[:k])


def oracle_ndcg(docs, rel, k):
    pool = docs[:k]
    pos = [d for d in pool if rel.get(d, 0) > 0]
    rest = [d for d in pool if rel.get(d, 0) <= 0]
    return ndcg_at_10(pos + rest, rel)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--report", type=Path, default=Path("results/analysis/fiqa_untouched_20261213.json.gz"))
    ap.add_argument("--qrels", type=Path, default=Path("D:/RETECO/data/fiqa/qrels/test.tsv"))
    ap.add_argument("--out", type=Path, default=Path("results/analysis/fiqa_official_analysis_20261213.json"))
    args = ap.parse_args()

    with gzip.open(args.report, "rt", encoding="utf-8") as stream:
        report = json.load(stream)
    qrels = load_qrels(args.qrels)

    rows = report["rows"]
    per = {k: [] for k in ("A", "B", "C", "D", "dense30", "dense100", "bge30", "bge100", "oracle30", "oracle100", "recall30", "recall100", "deep", "deep_any", "fusion30", "fusion100", "curve30", "curve50", "curve60", "curve75", "curve100", "transfer30", "transfer100")}
    for row in rows:
        qid = str(row["qid"])
        rel = qrels[qid]
        docs = [str(d) for d in row["docs"]]
        d = np.asarray(row["dense"], dtype=float)
        b = np.asarray(row["bge"], dtype=float)

        def fused(k, stats_k):
            order = fusion(d, b, k, stats_k)
            return ndcg_at_10([docs[i] for i in order], rel)

        vals = {
            "A": fused(30, 30),
            "B": fused(30, 100),
            "C": fused(100, 30),
            "D": fused(100, 100),
            "dense30": ndcg_at_10([docs[i] for i in ranking(d[:30])], rel),
            "dense100": ndcg_at_10([docs[i] for i in ranking(d)], rel),
            "bge30": ndcg_at_10([docs[i] for i in ranking(b[:30])], rel),
            "bge100": ndcg_at_10([docs[i] for i in ranking(b)], rel),
            "oracle30": oracle_ndcg(docs, rel, 30),
            "oracle100": oracle_ndcg(docs, rel, 100),
            "fusion30": fused(30, 30),
            "fusion100": fused(100, 100),
            "curve30": fused(30, 30),
            "curve50": fused(50, 50),
            "curve60": fused(60, 60),
            "curve75": fused(75, 75),
            "curve100": fused(100, 100),
            "transfer30": ndcg_at_10([docs[i] for i in fusion_lambda(d, b, 30, 30, 1.45)], rel),
            "transfer100": ndcg_at_10([docs[i] for i in fusion_lambda(d, b, 100, 100, 1.8)], rel),
        }
        pos = [doc for doc, grade in rel.items() if grade > 0]
        shallow_docs = set(docs[:30])
        deep_docs = set(docs[30:100])
        vals["recall30"] = sum(1 for doc in pos if doc in shallow_docs) / len(pos) if pos else 0.0
        vals["recall100"] = sum(1 for doc in pos if doc in set(docs)) / len(pos) if pos else 0.0
        # Deep means retrieved at ranks 31-100 in this pool.  Relevant documents
        # absent from the top-100 are not "new candidates" and must not count.
        vals["deep"] = sum(1 for doc in pos if doc in deep_docs)
        vals["deep_any"] = 1.0 if vals["deep"] else 0.0
        for key, value in vals.items():
            per[key].append(value)

    means = {key: float(np.mean(values)) for key, values in per.items() if key != "deep_any"}
    A = np.asarray(per["A"], dtype=float)
    B = np.asarray(per["B"], dtype=float)
    C = np.asarray(per["C"], dtype=float)
    D = np.asarray(per["D"], dtype=float)
    scale_values = ((B - A) + (D - C)) / 2.0
    candidate_values = ((C - A) + (D - B)) / 2.0
    total_values = D - A
    scale = float(scale_values.mean())
    cand = float(candidate_values.mean())
    total = float(total_values.mean())
    headroom = float(np.mean(per["oracle100"]) - np.mean(per["oracle30"]))
    out = {
        "dataset": "FiQA test (untouched)",
        "queries": len(rows),
        "corpus": report.get("corpus"),
        "metric": "ndcg_cut_10, trec_eval linear gain",
        "means": means,
        "effects": {
            "scale": scale,
            "candidates": cand,
            "total": total,
            "scale_ci": interval(scale_values),
            "candidates_ci": interval(candidate_values),
            "total_ci": interval(total_values),
        },
        "depth_delta": total,
        "depth_delta_ci": interval(total_values),
        "headroom": {
            "oracle30": means["oracle30"],
            "oracle100": means["oracle100"],
            "delta": headroom,
            "oracle_delta_ci": interval(np.asarray(per["oracle100"]) - np.asarray(per["oracle30"])),
            "recall30": means["recall30"],
            "recall100": means["recall100"],
            "deep_relevant_share": None,
            "queries_with_deep_relevant": int(sum(per["deep_any"])),
            "mean_deep_relevant": means["deep"],
            "bge_gain": float(means["bge100"] - means["bge30"]),
            "fusion_gain": float(means["fusion100"] - means["fusion30"]),
            "capture": (total / headroom) if headroom > 0 else None,
        },
        "transfer": {
            "lambda30": 1.45,
            "lambda100": 1.8,
            "transfer30": means["transfer30"],
            "transfer100": means["transfer100"],
            "delta30": float(np.mean(per["transfer30"]) - np.mean(per["A"])),
            "delta30_ci": interval(np.asarray(per["transfer30"]) - np.asarray(per["A"])),
            "delta100": float(np.mean(per["transfer100"]) - np.mean(per["D"])),
            "delta100_ci": interval(np.asarray(per["transfer100"]) - np.asarray(per["D"])),
        },
        "cost": report.get("cost"),
        "qrels": str(args.qrels),
    }
    # Deep share is defined over all judged relevant documents; compute it from
    # the per-query counts, not from a synthetic denominator.
    total_pos = sum(sum(1 for grade in qrels[str(row["qid"])].values() if grade > 0) for row in rows)
    deep_pos = sum(per["deep"])
    out["headroom"]["deep_relevant_share"] = float(deep_pos / total_pos) if total_pos else None
    out["headroom"]["deep_relevant_documents"] = int(deep_pos)
    out["headroom"]["judged_relevant_documents"] = int(total_pos)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as stream:
        json.dump(out, stream, indent=2, ensure_ascii=False)
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
