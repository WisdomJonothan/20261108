#!/usr/bin/env python3
"""Consistency tests for the corrected E5 depth evaluation.

Checks the exact bug fixed in review 3: K30 must rerank only the first 30
candidates, never sort all 100 and then discard documents by initial rank.
"""
from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np

from depth_analysis_common import ndcg10, zscore
from reanalyze_e5 import eval_at, fusion_at, oracle_at, recall_at

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ["scifact", "nfcorpus", "fiqa", "scidocs"]
OUT = ROOT / "results" / "analysis" / "test_e5_consistency_20261214.json"


def load(ds):
    p = ROOT / "results" / "analysis" / f"e5_{ds}_fixed_20261214.json.gz"
    with gzip.open(p, "rt", encoding="utf-8") as f:
        return json.load(f)["rows"]


def ranking(scores, docs, k):
    k = min(k, len(docs))
    order = np.argsort(-np.asarray(scores[:k], dtype=float), kind="mergesort")
    return [docs[i] for i in order[:10]]


def main():
    checks = []
    failures = []

    def check(name, ok, detail=""):
        checks.append({"name": name, "ok": bool(ok), "detail": detail})
        if not ok:
            failures.append({"name": name, "detail": detail})

    total_queries = 0
    for ds in DATASETS:
        rows = load(ds)
        total_queries += len(rows)
        check(f"{ds}: query count", len(rows) > 0, str(len(rows)))
        for r in rows:
            q = r["qid"]
            docs = r["docs"]
            check(f"{ds}/{q}: exactly 100 candidates", len(docs) == 100, str(len(docs)))
            check(f"{ds}/{q}: candidate ids unique", len(set(docs)) == len(docs))
            check(f"{ds}/{q}: finite dense", all(np.isfinite(r["dense"])))
            check(f"{ds}/{q}: finite bge", all(np.isfinite(r["bge"])))

            for k in (30, 100):
                top = ranking(r["bge"], docs, k)
                check(f"{ds}/{q}/bge{k}: ranking length", len(top) == min(10, k), str(len(top)))
                check(f"{ds}/{q}/bge{k}: cached equals recompute",
                      abs(r[f"bge_{k}"] - ndcg10(top, r["rel"])) < 1e-12)
                check(f"{ds}/{q}/e5{k}: cached equals recompute",
                      abs(r[f"e5_{k}"] - eval_at(r, "dense", k)) < 1e-12)
                check(f"{ds}/{q}/fusion{k}: cached equals recompute",
                      abs(r[f"fusion_{k}"] - fusion_at(r, k)) < 1e-12)
                check(f"{ds}/{q}/oracle{k}: cached equals recompute",
                      abs(r[f"oracle_{k}"] - oracle_at(r, k)) < 1e-12)
                check(f"{ds}/{q}/recall{k}: cached equals full-qrels recall",
                      abs(r[f"recall_{k}"] - recall_at(r, k)) < 1e-12)

            # The K30 score must be unchanged if scores after rank 30 are
            # replaced by arbitrary finite values.  This is the core prefix
            # invariance property that the old implementation violated.
            old = r["bge_30"]
            saved = list(r["bge"])
            r["bge"] = saved[:30] + [(-1) ** i * 1000.0 for i in range(70)]
            check(f"{ds}/{q}: K30 prefix invariance",
                  abs(old - eval_at(r, "bge", 30)) < 1e-12)
            r["bge"] = saved

    payload = {
        "status": "passed" if not failures else "failed",
        "n_checks": len(checks),
        "n_failures": len(failures),
        "n_queries": total_queries,
        "datasets": DATASETS,
        "checks": checks,
        "failures": failures,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(json.dumps({k: payload[k] for k in ("status", "n_checks", "n_failures", "n_queries")}, indent=2))
    if failures:
        print(json.dumps(failures[:10], indent=2))
        raise SystemExit(1)


if __name__ == "__main__":
    main()
