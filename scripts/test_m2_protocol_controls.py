#!/usr/bin/env python3
"""Test M2 invariants. A historical snapshot pass cannot certify BM25 alignment."""
import argparse
import gzip
import json
import math
import sys
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parent))
from repair_m2_scores import by_id, replace_scores, POOLS

ROOT = Path(__file__).resolve().parents[1]
LEGACY = ROOT / "results/analysis/m2_protocol_controls_20261216.json.gz"
SIZES = {"fiqa": 648, "nfcorpus": 323, "scifact": 300}
METHODS = ("two_way_rrf_k15", "three_way_rrf_k15", "three_way_rrf_k25",
           "two_stage_k15", "full_k100")
RR = ("bge", "qwen")
checks = 0


def check(ok, context):
    global checks
    if not ok:
        raise AssertionError(context)
    checks += 1


def eq(a, b, context):
    check(math.isclose(a, b, rel_tol=0, abs_tol=1e-10), (context, a, b))


def synthetic():
    for ids, scores in (([2, 10, 1], [.2, 1., .1]), ([1, 2, 10], [.1, .2, 1.])):
        idx = by_id([{"_id": d} for d in ids])
        row = {}
        for k in POOLS:
            row[k + "_docs"] = ["10", "1", "2"]
            row[k + "_bm25_scores"] = [0., 0., 0.]
        counts = replace_scores(row, idx, scores)
        for k in POOLS:
            check(row[k + "_bm25_scores"] == [1., .1, .2] and counts[k] == 3, k)
        check(sum(replace_scores(row, idx, scores).values()) == 0, "not idempotent")
    try:
        by_id([{"_id": 1}, {"_id": "1"}])
    except ValueError:
        pass
    else:
        raise AssertionError("ambiguous ID accepted")


def read(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact", type=Path, help="new evaluator output after ID repair")
    args = ap.parse_args()
    synthetic()
    orig = read(LEGACY)
    d = read(args.artifact) if args.artifact else orig
    if args.artifact:
        check(d["protocol"].get("bm25_alignment") == "doc-id-v2", "legacy cache")
    check(set(d["datasets"]) == set(SIZES), "datasets")
    check(set(d["macro"]) == set("ABCD"), "protocols")
    check(set(d["protocol"]["rerankers"]) == set(RR), "rerankers")
    for ds, n in SIZES.items():
        block = d["datasets"][ds]
        qids = block["qids"]
        check(len(qids) == len(set(qids)) == n, ds)
        check(set(qids) == set(orig["datasets"][ds]["qids"]), (ds, "ids"))
        for p in "ABCD":
            for rr in RR:
                cell = block["protocols"][p][rr]
                check(set(cell) == set(qids), (ds, p, rr))
                for q, row in cell.items():
                    check(set(row) == set(METHODS), (ds, p, rr, q))
                    for m, x in row.items():
                        context = (ds, p, rr, q, m)
                        check(0 <= x <= 1 + 1e-12, context)
                        if args.artifact and (p in "AC" or m in ("two_way_rrf_k15", "full_k100")):
                            eq(x, orig["datasets"][ds]["protocols"][p][rr][q][m], context)
                for m in METHODS:
                    eq(mean(v[m] for v in cell.values()),
                       d["macro"][p][m]["by_dataset_reranker"][rr][ds], (ds, p, rr, m))
            for m in METHODS:
                item = d["macro"][p][m]
                paired = block["aggregate"][p][m]["qid_scores_reranker_avg"]
                check(len(paired) == len(qids), (ds, p, m, "size"))
                for q, score in zip(qids, paired):
                    eq(score, mean(block["protocols"][p][r][q][m] for r in RR), (ds, p, m, q))
                eq(mean(paired), item["by_dataset"][ds], (ds, p, m, "query average"))
                eq(mean(item["by_dataset_reranker"][r][ds] for r in RR),
                   item["by_dataset"][ds], (ds, p, m))
    for p in "ABCD":
        for m in METHODS:
            item = d["macro"][p][m]
            eq(mean(item["by_dataset"][ds] for ds in SIZES), item["macro"], (p, m))
    for m in METHODS:
        for pair in ("B-A", "C-A", "D-A", "D-B", "D-C"):
            a, b = pair.split("-")
            result = d["comparisons"][m + "::" + pair]
            eq(result["mean"], d["macro"][a][m]["macro"] - d["macro"][b][m]["macro"], (pair, m))
            boot = result["bootstrap"]
            eq(boot["mean"], result["mean"], ("bootstrap", pair, m))
            check(boot["stratified_by_dataset"] and boot["equal_dataset_weights"]
                  and boot["queries"] == sum(SIZES.values()), (pair, m))
            lo, hi = boot["ci95"]
            check(-1 <= lo <= hi <= 1, (pair, m, "ci"))
    print(json.dumps({"scope": "doc-id-v2" if args.artifact else "historical_snapshot_alignment_unverified",
                      "checks": checks, "status": "passed"}))


if __name__ == "__main__":
    main()
