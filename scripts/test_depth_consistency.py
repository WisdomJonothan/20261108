"""Fail-fast consistency tests for the depth experiments.

This is intentionally not a loose report generator: every check appends a
failure and the process exits non-zero if any invariant is broken.  It covers

  * identical query ids across retrievers/rerankers,
  * unique, length-100 candidate lists and finite scores,
  * no missing reranker scores in the cross cells,
  * per-query diagonal agreement A=standard dense, D=standard BM25,
  * stored diagonal checks / strata totals / interaction values,
  * the source-level guard that a missing BGE score raises instead of zero-fill.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from depth_analysis_common import load_json, load_qrels, ndcg10, order, zscore

DATASETS = {
    "scifact": {
        "dense": "results/analysis/scifact_official_depth_20261213.json.gz",
        "bm25": "results/analysis/bm25_scifact_v2_20261213.json.gz",
        "qwen_dense": "results/analysis/qwen_scifact_20261213.json.gz",
        "qwen_bm25": "results/analysis/qwen_bm25_scifact_20261213.json.gz",
        "cross": "results/analysis/cross_scifact_fixed_20261213.json.gz",
        "cross_depth": "results/analysis/cross_depth_scifact_20261214.json",
        "strata": "results/analysis/depth_query_strata_scifact_20261214.json",
        "interaction": "results/analysis/cross_depth_interaction_20261214.json",
        "provenance": "results/analysis/cross_retriever_provenance_scifact_20261214.json",
    },
    "nfcorpus": {
        "dense": "results/analysis/nfcorpus_official_depth_20261213.json.gz",
        "bm25": "results/analysis/bm25_nfcorpus_v2_20261213.json.gz",
        "qwen_dense": "results/analysis/qwen_nfcorpus_20261213.json.gz",
        "qwen_bm25": "results/analysis/qwen_bm25_nfcorpus_20261213.json.gz",
        "cross": "results/analysis/cross_nfcorpus_fixed_20261213.json.gz",
        "cross_depth": "results/analysis/cross_depth_nfcorpus_20261214.json",
        "strata": "results/analysis/depth_query_strata_nfcorpus_20261214.json",
        "interaction": "results/analysis/cross_depth_interaction_20261214.json",
        "provenance": "results/analysis/cross_retriever_provenance_nfcorpus_20261214.json",
    },
    "fiqa": {
        "dense": "results/analysis/fiqa_untouched_20261213.json.gz",
        "bm25": "results/analysis/bm25_fiqa_v2_20261213.json.gz",
        "qwen_dense": "results/analysis/qwen_fiqa_20261213.json.gz",
        "qwen_bm25": "results/analysis/qwen_bm25_fiqa_20261213.json.gz",
        "cross": "results/analysis/cross_fiqa_fixed_20261214.json.gz",
        "cross_depth": "results/analysis/cross_depth_fiqa_20261214.json",
        "strata": "results/analysis/depth_query_strata_fiqa_20261214.json",
        "interaction": "results/analysis/cross_depth_interaction_20261214.json",
        "provenance": "results/analysis/cross_retriever_provenance_fiqa_20261214.json",
    },
}


def fused_ndcg(row: dict, k: int, rel: dict[str, int]) -> float:
    scores = zscore(row["dense"][:k]) + zscore(row["bge"][:k])
    return ndcg10([row["docs"][i] for i in order(scores)], rel)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    failures: list[str] = []
    checks = 0

    def check(condition: bool, message: str) -> None:
        nonlocal checks
        checks += 1
        if not condition:
            failures.append(message)

    source = Path("scripts/cross_candidate_score.py").read_text(encoding="utf-8")
    check("raise ValueError(f\"Missing BGE score" in source, "cross_candidate_score.py still zero-fills missing BGE scores")
    check("bvals.append(0.0)" not in source, "cross_candidate_score.py contains a zero-fill branch")
    check("dense copy preferred" not in source, "cross metadata still claims dense overlap preference")

    per_dataset = {}
    for dataset, paths in DATASETS.items():
        reports = {name: load_json(path) for name, path in paths.items() if not name.startswith("cross") or name == "cross"}
        qrels = load_qrels(dataset)
        dense = {str(r["qid"]): r for r in reports["dense"]["rows"]}
        bm25 = {str(r["qid"]): r for r in reports["bm25"]["rows"]}
        qwen_dense = {str(r["qid"]): r for r in reports["qwen_dense"]["rows"]}
        qwen_bm25 = {str(r["qid"]): r for r in reports["qwen_bm25"]["rows"]}
        cross = reports["cross"]
        cross_rows = {str(r["qid"]): r for r in cross["per_query"]}

        for label, mapping in (("dense", dense), ("bm25", bm25), ("qwen_dense", qwen_dense), ("qwen_bm25", qwen_bm25)):
            check(len(mapping) > 0, f"{dataset}/{label}: empty report")
            for qid, row in mapping.items():
                check(len(row["docs"]) == 100, f"{dataset}/{label}/{qid}: docs length != 100")
                check(len(row["dense"]) == 100 and len(row["bge"]) == 100, f"{dataset}/{label}/{qid}: score length != 100")
                check(len(set(map(str, row["docs"]))) == 100, f"{dataset}/{label}/{qid}: duplicate candidate docids")
                check(np.isfinite(np.asarray(row["dense"], float)).all(), f"{dataset}/{label}/{qid}: non-finite first-stage score")
                check(np.isfinite(np.asarray(row["bge"], float)).all(), f"{dataset}/{label}/{qid}: non-finite reranker score")
        check(set(dense) == set(bm25) == set(qwen_dense) == set(qwen_bm25) == set(cross_rows),
              f"{dataset}: query sets differ across reports")
        check(cross.get("missing_bge") == 0, f"{dataset}: cross missing_bge={cross.get('missing_bge')}")

        max_diag = 0.0
        for qid in sorted(set(dense) & set(cross_rows)):
            rel = qrels.get(qid, {})
            row = cross_rows[qid]
            expected = {
                "A30": fused_ndcg(dense[qid], 30, rel),
                "A100": fused_ndcg(dense[qid], 100, rel),
                "D30": fused_ndcg(bm25[qid], 30, rel),
                "D100": fused_ndcg(bm25[qid], 100, rel),
            }
            for key, value in expected.items():
                diff = abs(float(row[key]) - float(value))
                max_diag = max(max_diag, diff)
                check(diff <= 1e-9, f"{dataset}/{qid}/{key}: diagonal mismatch {row[key]} vs {value}")
        check(max_diag <= 1e-9, f"{dataset}: max per-query diagonal difference {max_diag}")

        for key, value in cross["means"].items():
            check(abs(float(value) - float(np.mean([r[key] for r in cross["per_query"]]))) <= 1e-12,
                  f"{dataset}/means/{key}: stored mean does not match per-query mean")

        strata = load_json(paths["strata"])
        bge_strata = strata["BGE"]
        check(bge_strata["queries"] == len(dense), f"{dataset}: strata query count mismatch")
        check(sum(v["queries"] for v in bge_strata["groups"].values()) == bge_strata["queries"],
              f"{dataset}: strata groups do not partition queries")
        expected_total = float(np.mean([r["D100"] - r["D30"] - r["A100"] + r["A30"] for r in cross["per_query"]]))
        check(abs(bge_strata["total_bm25_minus_dense"] - expected_total) <= 1e-9,
              f"{dataset}: strata total {bge_strata['total_bm25_minus_dense']} != cross {expected_total}")
        contrib_sum = sum(v["contribution"] for v in bge_strata["groups"].values())
        check(abs(contrib_sum - expected_total) <= 1e-9, f"{dataset}: strata contributions do not sum to total")

        interaction = next(d for d in load_json(paths["interaction"])["datasets"] if str(d["dataset"]) == dataset)
        expected_inter = float(np.mean([
            (r["D100"] - r["D30"]) - (r["C100"] - r["C30"]) - (r["B100"] - r["B30"]) + (r["A100"] - r["A30"])
            for r in cross["per_query"]
        ]))
        check(abs(interaction["interaction"] - expected_inter) <= 1e-9,
              f"{dataset}: stored interaction {interaction['interaction']} != {expected_inter}")

        prov = load_json(paths["provenance"])
        bge_forward = next(s for s in prov["summary"] if s["direction"] == "candidate_bm25_to_dense" and s["reranker"] == "BGE")
        qwen_forward = next(s for s in prov["summary"] if s["direction"] == "candidate_bm25_to_dense" and s["reranker"] == "Qwen")
        check(bge_forward["entered_top10"] == bge_forward["entered_bucket_1_30"] + bge_forward["entered_bucket_31_100"] + bge_forward["entered_bucket_outside_100"],
              f"{dataset}: BGE provenance entry buckets do not sum")
        check(qwen_forward["entered_top10"] == qwen_forward["entered_bucket_1_30"] + qwen_forward["entered_bucket_31_100"] + qwen_forward["entered_bucket_outside_100"],
              f"{dataset}: Qwen provenance entry buckets do not sum")

        per_dataset[dataset] = {
            "queries": len(dense),
            "max_diagonal_abs_diff": max_diag,
            "strata_total": bge_strata["total_bm25_minus_dense"],
            "interaction": interaction["interaction"],
            "provenance_bge_entered": bge_forward["entered_top10"],
            "provenance_qwen_entered": qwen_forward["entered_top10"],
        }

    result = {
        "status": "passed" if not failures else "failed",
        "checks": checks,
        "failures": failures,
        "datasets": per_dataset,
        "metric": "linear-gain nDCG@10, full test qrels",
        "tolerance": 1e-9,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps({k: v for k, v in result.items() if k != "failures"}, indent=2))
    if failures:
        print("\n".join(failures[:20]), file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
