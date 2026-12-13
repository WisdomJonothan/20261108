#!/usr/bin/env python3
"""E5 provenance counters used in review 3.

Counts relevant documents that BGE promotes into its top-10 at K=100 when the
candidate pool is E5 top-100, and how many of those were already in mxbai's
top-30.  Also reports the equal-z E5+BGE entrants into the same target bucket.
"""
from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np

from depth_analysis_common import ndcg10, zscore

ROOT = Path(__file__).resolve().parents[1]
MXBAI = {
    "scifact": "results/analysis/scifact_official_depth_20261213.json.gz",
    "nfcorpus": "results/analysis/nfcorpus_official_depth_20261213.json.gz",
    "fiqa": "results/analysis/fiqa_untouched_20261213.json.gz",
}


def load(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)


def main():
    out = {}
    for ds in ("scifact", "nfcorpus", "fiqa"):
        e5 = load(ROOT / f"results/analysis/e5_{ds}_fixed_20261214.json.gz")
        mx = {str(r["qid"]): r for r in load(ROOT / MXBAI[ds])["rows"]}
        rows = e5["rows"]
        bge_deep = bge_to_mx30 = fusion_deep = fusion_to_mx30 = 0
        per_q = []
        for r in rows:
            q = str(r["qid"])
            if q not in mx:
                continue
            target_rank = {str(d): i + 1 for i, d in enumerate(mx[q]["docs"])}
            rel = r["rel"]
            order = np.argsort(-np.asarray(r["bge"], dtype=float), kind="mergesort")
            top10 = [r["docs"][i] for i in order[:10]]
            deep_pool = {d for d in r["docs"][30:100] if rel.get(d, 0) > 0}
            deep = [d for d in top10 if d in deep_pool]
            bge_deep += len(deep)
            bge_to_mx30 += sum(1 for d in deep if target_rank.get(d, 999) <= 30)
            fused = zscore(r["dense"]) + zscore(r["bge"])
            forder = np.argsort(-fused, kind="mergesort")
            ftop = [r["docs"][i] for i in forder[:10]]
            fdeep = [d for d in ftop if d in deep_pool]
            fusion_deep += len(fdeep)
            fusion_to_mx30 += sum(1 for d in fdeep if target_rank.get(d, 999) <= 30)
            per_q.append({"qid": q, "bge_top10_relevant": len(deep),
                          "bge_top10_relevant_in_mx30": sum(1 for d in deep if target_rank.get(d, 999) <= 30),
                          "fusion_top10_relevant": len(fdeep),
                          "fusion_top10_relevant_in_mx30": sum(1 for d in fdeep if target_rank.get(d, 999) <= 30)})
        out[ds] = {
            "n_queries": len(per_q),
            "bge_top10_relevant": bge_deep,
            "bge_top10_relevant_in_mxbai30": bge_to_mx30,
            "fusion_top10_relevant": fusion_deep,
            "fusion_top10_relevant_in_mxbai30": fusion_to_mx30,
            "per_query": per_q,
        }
    p = ROOT / "results/analysis/e5_provenance_stats_20261214.json"
    with open(p, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "per_query"} for k, v in out.items()}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
