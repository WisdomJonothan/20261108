"""Structural and arithmetic checks for E5 audit and E6 oracle artifacts."""
from __future__ import annotations

import gzip
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
E1 = ROOT / "results/analysis/two_stage_selection_20261215.json.gz"
E4 = ROOT / "results/analysis/shared_ranking_causes_20261215.json.gz"
E5 = ROOT / "results/analysis/unjudged_doc_audit_20261215.json.gz"
E6 = ROOT / "results/analysis/oracle_reference_20261215.json.gz"


def load(path):
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return json.load(handle)


def main():
    checks = 0
    failures = []

    def check(condition, message):
        nonlocal checks
        checks += 1
        if not condition:
            failures.append(message)

    e1 = load(E1)
    e4 = load(E4)
    e5 = load(E5)
    e6 = load(E6)

    # E5 structural audit.
    check(e5["protocol"]["category_limitation"].startswith("Official test qrels"), "E5 caveat")
    check(
        e5["manual_audit"]["reviewed_pairs"] == len(e5["manual_audit"]["labels"]),
        "E5 reviewed count",
    )
    counts = e5["manual_audit"]["label_counts"]
    check(sum(counts.values()) == e5["manual_audit"]["reviewed_pairs"], "E5 label sum")
    check(
        e5["dataset_summary"]["fiqa"]["unique_unjudged_pairs"] == 45
        and e5["dataset_summary"]["nfcorpus"]["unique_unjudged_pairs"] == 23
        and e5["dataset_summary"]["scifact"]["unique_unjudged_pairs"] == 6,
        "E5 unique pair counts",
    )
    check(
        e5["dataset_summary"]["fiqa"]["leaver_events_bge_plus_qwen"] == 22
        and e5["dataset_summary"]["nfcorpus"]["leaver_events_bge_plus_qwen"] == 21
        and e5["dataset_summary"]["scifact"]["leaver_events_bge_plus_qwen"] == 3,
        "E5 leaver events",
    )
    for ds, payload in e5["dataset_summary"].items():
        top = payload["top_estimated_loss"][:8]
        check(
            all(item["manual_label"] is not None for item in top),
            f"E5 top-8 labels {ds}",
        )
        check(
            [item["estimated_loss_share"] for item in top]
            == sorted((item["estimated_loss_share"] for item in top), reverse=True),
            f"E5 loss sort {ds}",
        )
    check("not human adjudication" in e5["protocol"]["category_limitation"], "E5 provisional notice")

    # E6 structure and arithmetic.
    check(e6["protocol"]["candidate_universe"] == "mxbai top-100", "E6 universe")
    for ds in ("fiqa", "nfcorpus", "scifact"):
        for rr in ("bge", "qwen"):
            cell = e6["datasets"][ds][rr]
            summary = cell["summary"]
            rows = cell["per_query"]
            check(summary["queries"] == len(rows) and len(rows) > 0, f"E6 n {ds}/{rr}")
            expected_two_stage = e1["datasets"][ds][rr]["two_stage"]["mean"]
            check(
                abs(summary["two_stage_k15"] - expected_two_stage) < 1e-12,
                f"E6 two_stage matches E1 {ds}/{rr}",
            )
            check(
                abs(
                    summary["fixed100_exact_K100_subset_nDCG"]
                    - summary["full_mxbai100"]
                )
                < 1e-12,
                f"E6 K100 identity {ds}/{rr}",
            )
            check(
                abs(
                    summary["fixed100_exact_K100_fixed_nDCG"]
                    - summary["full_mxbai100"]
                )
                < 1e-12,
                f"E6 fixed K100 identity {ds}/{rr}",
            )
            check(
                summary["headroom_oracle_K15"]
                >= summary["fixed100_exact_K15_subset_nDCG"]
                - summary["two_stage_k15"]
                - 1e-12,
                f"E6 K15 headroom {ds}/{rr}",
            )
            check(
                summary["headroom_full100"]
                >= summary["full_mxbai100"] - summary["two_stage_k15"] - 1e-12,
                f"E6 full headroom {ds}/{rr}",
            )
            check(
                summary["headroom_ideal"]
                >= summary["ideal_pool_ceiling"] - summary["two_stage_k15"] - 1e-12,
                f"E6 ideal headroom {ds}/{rr}",
            )
            check(
                summary["ideal_pool_ceiling"] + 1e-12 >= summary["best_policy_oracle"],
                f"E6 ceiling >= best policy {ds}/{rr}",
            )
            check(
                summary["ideal_pool_ceiling"] + 1e-12
                >= summary["best_budget_fixed_oracle"],
                f"E6 ceiling >= best budget {ds}/{rr}",
            )
            check(
                abs(
                    sum(q["metrics"]["two_stage_k15"] for q in rows) / len(rows)
                    - summary["two_stage_k15"]
                )
                < 1e-12,
                f"E6 per-query mean {ds}/{rr}",
            )
            for q in rows:
                m = q["metrics"]
                check(
                    m["best_policy_oracle"]
                    + 1e-12
                    >= max(
                        m["two_way_rrf_k15"],
                        m["two_stage_k15"],
                        m["three_way_rrf_k25"],
                        m["full_mxbai100"],
                        m["fixed100_exact_K15_subset_nDCG"],
                    ),
                    f"E6 best policy row {ds}/{rr}/{q['qid']}",
                )
                check(
                    m["ideal_pool_ceiling"] + 1e-12 >= m["best_policy_oracle"],
                    f"E6 ceiling row {ds}/{rr}/{q['qid']}",
                )

    print(json.dumps({"checks": checks, "failures": len(failures), "first_failures": failures[:10]}))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
