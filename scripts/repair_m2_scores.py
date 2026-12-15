#!/usr/bin/env python3
"""Repair one M2 cache without loading any neural model. Output must be new."""
import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path

POOLS = ("mxbai_pool", "bm25_pool")


def by_id(rows):
    data = {str(r["_id"]): i for i, r in enumerate(rows)}
    if len(data) != len(rows):
        raise ValueError("duplicate ID")
    return data


def replace_scores(row, index, scores):
    if len(index) != len(scores):
        raise ValueError("score count mismatch")
    changed = {}
    for key in POOLS:
        ids = list(map(str, row[key + "_docs"]))
        if len(set(ids)) != len(ids) or not ids:
            raise ValueError("duplicate or empty document list")
        new = [float(scores[index[d]]) for d in ids]
        if not all(map(math.isfinite, new)):
            raise ValueError("non-finite score")
        old = row[key + "_bm25_scores"]
        if len(old) != len(new):
            raise ValueError("old score count mismatch")
        changed[key] = sum(not math.isclose(a, b, abs_tol=1e-8, rel_tol=1e-8)
                           for a, b in zip(old, new))
        row[key + "_bm25_scores"] = new
    return changed


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True, help="extracted BEIR domain directory")
    p.add_argument("--scores", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    from new_dataset_pipeline import BM25, read_jsonl
    corpus = read_jsonl(args.data / "corpus.jsonl")
    queries = read_jsonl(args.data / "queries.jsonl")
    index, qi = by_id(corpus), by_id(queries)
    with gzip.open(args.scores, "rt", encoding="utf-8") as f:
        cache = json.load(f)
    if len(corpus) != cache["corpus_docs"] or len(cache["rows"]) != cache["protocol"]["queries"]:
        raise ValueError("check domain and input sizes")
    # Match the historical primary caches used for the paired M2 controls.
    ds = cache["dataset"]
    if ds not in ("scifact", "nfcorpus", "fiqa"):
        raise ValueError("unsupported M2 dataset")
    body_only = ds in ("scifact", "nfcorpus")
    scorer = BM25([dict(r, title="") for r in corpus] if body_only else corpus)
    totals = {k: 0 for k in POOLS}
    altered = 0
    seen = set()
    for row in cache["rows"]:
        q = str(row["qid"])
        if q in seen:
            raise ValueError("duplicate query " + q)
        seen.add(q)
        for key in POOLS:
            if len(row[key + "_docs"]) != 100:
                raise ValueError("not a top-100 pool")
        diffs = replace_scores(row, index, scorer.scores(queries[qi[q]]["text"]))
        altered += int(any(diffs.values()))
        for key in POOLS:
            totals[key] += diffs[key]
    cache["protocol"]["bm25_alignment"] = "doc-id-v2"
    cache["repair"] = {
        "text_mode": "body_only" if body_only else "title_body",
        "source_sha256": hashlib.sha256(args.scores.read_bytes()).hexdigest(),
        "changed_entries": totals, "queries_changed": altered, "queries": len(seen),
        "timings": "original run only"
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.out, "xt", encoding="utf-8") as f:
        json.dump(cache, f, allow_nan=False)
    print(json.dumps(cache["repair"]))


if __name__ == "__main__":
    main()
