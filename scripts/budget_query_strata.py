#!/usr/bin/env python3
"""Query strata for fixed-budget K25 vs K100+E5 on primary collections."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ANALYSIS = ROOT / "results" / "analysis"


def bucket(n):
    if n <= 1:
        return "1"
    if n <= 3:
        return "2-3"
    return "4+"


def tail_bucket(n):
    if n == 0:
        return "0"
    if n <= 4:
        return "1-4"
    return "5+"


def summarize(rows, field):
    if not rows:
        return {"n": 0}
    d = np.asarray([r[field] for r in rows], float)
    return {
        "n": int(len(d)), "mean_diff": float(d.mean()), "median_diff": float(np.median(d)),
        "fraction_k25_ge_k100": float((d >= 0).mean()),
        "fraction_k25_gt_k100": float((d > 0).mean()),
    }


def main():
    out = {"protocol": "frozen RRF K25 minus K100+E5; strata are descriptive, no selection uses qrels", "datasets": {}}
    for ds in ("fiqa", "nfcorpus", "scifact"):
        d = json.loads((ANALYSIS / f"global_candidate_selection_{ds}_20261214.json").read_text())
        out["datasets"][ds] = {}
        for rr in ("bge", "qwen"):
            rows = []
            for r in d["per_query"]:
                x = r[rr]
                rows.append({
                    "qid": r["qid"], "n_relevant_full": int(r["n_relevant_full"]),
                    "tail_count": int(r["rrf_top25_tail_count"]), "head_count": int(r["rrf_top25_head_count"]),
                    "diff": float(x["rrf_k25"] - x["k100_e5"]),
                    "k25": float(x["rrf_k25"]), "k100_e5": float(x["k100_e5"]),
                })
            by_rel = {}; by_tail = {}
            for r in rows:
                by_rel.setdefault(bucket(r["n_relevant_full"]), []).append(r)
                by_tail.setdefault(tail_bucket(r["tail_count"]), []).append(r)
            out["datasets"][ds][rr] = {
                "overall": summarize(rows, "diff"),
                "by_n_relevant": {k: summarize(v, "diff") for k, v in sorted(by_rel.items())},
                "by_tail_selected": {k: summarize(v, "diff") for k, v in sorted(by_tail.items())},
            }
    outpath = ANALYSIS / "budget_query_strata_20261214.json"
    outpath.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1)[:12000])


if __name__ == "__main__":
    main()
