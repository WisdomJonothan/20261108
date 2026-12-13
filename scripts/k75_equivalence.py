"""Paired K75-vs-K100 quality check for the external BEIR runs.

Reads the official per-query equal-z curves for SciFact/NFCorpus and the FiQA
full row cache, then reports the paired query-bootstrap difference
``nDCG@10(K75) - nDCG@10(K100)``. This is a quality-equivalence check for the
75-document budget; it is not a timing benchmark.

The artifact is intentionally small: dataset, query count, both means, the
paired delta, its 95% interval, and a descriptive verdict. It does not tune or
select anything.
"""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from beir_metrics import ndcg_at_10


def interval(values, draws=4000, seed=17):
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(draws, len(values)))
    means = values[idx].mean(axis=1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def load_qrels(path):
    qrels = {}
    with open(path, encoding="utf-8") as stream:
        next(stream, None)
        for line in stream:
            qid, docid, grade = line.rstrip("\n").split("\t")[:3]
            qrels.setdefault(str(qid), {})[str(docid)] = float(grade)
    return qrels


def ranking(values):
    return np.argsort(-np.asarray(values, dtype=float), kind="stable")


def fused_ranking(dense, bge, k):
    d = np.asarray(dense, dtype=float)
    b = np.asarray(bge, dtype=float)
    dz = (d - d[:k].mean()) / (d[:k].std(ddof=0) or 1.0)
    bz = (b - b[:k].mean()) / (b[:k].std(ddof=0) or 1.0)
    return ranking((dz + bz)[:k])


def summary(name, k75, k100):
    k75 = np.asarray(k75, dtype=float)
    k100 = np.asarray(k100, dtype=float)
    delta = k75 - k100
    ci = interval(delta)
    # This is descriptive, not a formal equivalence test: an interval that
    # includes zero is not proof of equivalence.
    if ci[0] > 0:
        verdict = "K75 significantly better"
    elif ci[1] < 0:
        verdict = "K100 significantly better"
    else:
        verdict = "not established as equivalent"
    return {
        "dataset": name,
        "queries": int(len(k75)),
        "k75": float(k75.mean()),
        "k100": float(k100.mean()),
        "delta_k75_minus_k100": float(delta.mean()),
        "ci95": ci,
        "verdict": verdict,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scifact", type=Path, default=Path("results/analysis/scifact_official_depth_20261213.json.gz"))
    ap.add_argument("--nfcorpus", type=Path, default=Path("results/analysis/nfcorpus_official_depth_20261213.json.gz"))
    ap.add_argument("--fiqa-report", type=Path, default=Path("results/analysis/fiqa_untouched_20261213.json.gz"))
    ap.add_argument("--fiqa-qrels", type=Path, default=Path("D:/RETECO/data/fiqa/qrels/test.tsv"))
    ap.add_argument("--out", type=Path, default=Path("results/analysis/k75_equivalence_20261213.json"))
    args = ap.parse_args()

    out = {"metric": "ndcg_cut_10, trec_eval linear gain", "comparison": "K75 vs K100 equal-z"}

    for key, path in (("scifact", args.scifact), ("nfcorpus", args.nfcorpus)):
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            report = json.load(stream)
        out[key] = summary(
            key,
            report["per_query"]["75"]["equal_z"],
            report["per_query"]["100"]["equal_z"],
        )

    with gzip.open(args.fiqa_report, "rt", encoding="utf-8") as stream:
        fiqa = json.load(stream)
    qrels = load_qrels(args.fiqa_qrels)
    k75, k100 = [], []
    for row in fiqa["rows"]:
        rel = qrels[str(row["qid"])]
        docs = [str(d) for d in row["docs"]]
        d, b = row["dense"], row["bge"]
        k75.append(ndcg_at_10([docs[i] for i in fused_ranking(d, b, 75)], rel))
        k100.append(ndcg_at_10([docs[i] for i in fused_ranking(d, b, 100)], rel))
    out["fiqa"] = summary("fiqa", k75, k100)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as stream:
        json.dump(out, stream, indent=2, ensure_ascii=False)
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
