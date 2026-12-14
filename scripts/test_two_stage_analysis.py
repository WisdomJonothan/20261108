"""Independent structural and arithmetic checks for the E2-E4 two-stage analyses.

Run from the repository root:
    python scripts/test_two_stage_analysis.py
"""
from __future__ import annotations

import gzip
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
A = ROOT / "results/analysis"


def load(name):
    with gzip.open(A / name, "rt", encoding="utf-8") as f:
        return json.load(f)


def main():
    checks = 0
    failures = []

    def ok(cond, name):
        nonlocal checks
        checks += 1
        if not cond:
            failures.append(name)

    e1 = load("two_stage_decomposition_20261215.json.gz")
    e1s = load("two_stage_selection_20261215.json.gz")
    e2 = load("two_stage_axes_20261215.json.gz")
    e4 = load("shared_ranking_causes_20261215.json.gz")

    # E1 closure and user-table reproduction.
    ok(e1["identity"]["failures"] == 0, "E1 identity has no failures")
    ok(e1["identity"]["max_abs_error"] < 1e-12, "E1 identity error below 1e-12")
    ok(e1["identity"]["checked_queries"] == 2542, "E1 checks 2,542 query-reranker cells")
    rr = e1["reranker_average"]["macro"]
    ok(abs(rr["new"] - 0.010170045048573348) < 1e-12, "E1 macro new gain")
    ok(abs(rr["removed"] + 0.0039645595772578425) < 1e-12, "E1 macro removed loss")
    ok(abs(rr["shared"] + 0.0038261017339134935) < 1e-12, "E1 macro shared contribution")
    ok(abs(rr["total"] - 0.002379383737402012) < 1e-12, "E1 macro total")
    sm = e1s["reranker_average"]["macro"]
    ok(abs(rr["base_ndcg"] - sm["baseline_ndcg"]) < 1e-12, "E1 baseline agrees with selection artifact")
    ok(abs(rr["two_stage_ndcg"] - sm["two_stage_ndcg"]) < 1e-12, "E1 two-stage agrees with selection artifact")
    ok(e1s["query_outcomes_two_reranker_average"]["improved"] == 150, "150 improved query-reranker cells")
    ok(e1s["query_outcomes_two_reranker_average"]["degraded"] == 212, "212 degraded query-reranker cells")
    ok(e1s["query_outcomes_two_reranker_average"]["unchanged"] == 909, "909 unchanged query-reranker cells")
    ok(all(e1s["user_target_check"].values()), "all user target checks pass")

    # E2/E3 candidate x normalization factorial closure.
    fm = e2["axes"]["factorial"]["macro"]
    resid = fm["candidate_effect"] + fm["norm_at_two_stage"] - fm["norm_at_baseline"] - fm["total"]
    ok(abs(resid) < 1e-12, "E2/E3 macro factorial identity closes")
    ok(e2["axes"]["factorial"]["per_dataset"]["fiqa"]["identity"]["ok"], "E2/E3 FiQA identity")
    ok(e2["axes"]["factorial"]["per_dataset"]["nfcorpus"]["identity"]["ok"], "E2/E3 NFC identity")
    ok(e2["axes"]["factorial"]["per_dataset"]["scifact"]["identity"]["ok"], "E2/E3 SciFact identity")
    ok(e2["crosscheck"]["ok"], "E2/E3 pool_z crosscheck matches E1")
    for ds in ("fiqa", "nfcorpus", "scifact"):
        r = e2["reranker_average"][ds]["pool_z"]
        b = sum(e1s["datasets"][ds][rr]["baseline"]["mean"] for rr in ("bge", "qwen")) / 2.0
        t = sum(e1s["datasets"][ds][rr]["two_stage"]["mean"] for rr in ("bge", "qwen")) / 2.0
        ok(abs(r["baseline"]["mean"] - b) < 1e-12, f"{ds} E3 baseline matches E1")
        ok(abs(r["two_stage"]["mean"] - t) < 1e-12, f"{ds} E3 two-stage matches E1")

    # E4 cause-loss accounting and cross-artifact shared contribution.
    for ds in ("fiqa", "nfcorpus", "scifact"):
        r = e4["reranker_average"][ds]
        s = sum(v["mean_per_query_loss"] for v in r["primary_cause"].values())
        ok(abs(s - r["shared_dropped_top10_ndcg_loss"]) < 1e-12, f"{ds} primary-cause losses sum to dropped loss")
        ok(abs(r["shared_contrib_total"] - e1["reranker_average"][ds]["shared"]) < 1e-12, f"{ds} E4 shared contribution matches E1")
    ok(abs(e4["macro"]["shared_contrib_total"] - e1["reranker_average"]["macro"]["shared"]) < 1e-12, "E4 macro shared matches E1")
    ok(abs(e4["macro"]["shared_dropped_top10_ndcg_loss"] - 0.0031456841780602416) < 1e-12, "E4 macro dropped loss")
    ok(abs(e4["macro"]["normalization_induced_ndcg_loss"] - 0.0006248588914282522) < 1e-12, "E4 macro normalization loss")
    ok(abs(e4["macro"]["normalization_induced_share_of_dropped_loss"] - 0.19864005922348058) < 1e-12, "E4 normalization share")
    counts = {
        c: sum(e4["reranker_average"][ds]["primary_cause"][c]["count_bge_plus_qwen"] for ds in ("fiqa", "nfcorpus", "scifact"))
        for c in ("new_relevant", "new_explicit_nonrelevant", "new_unjudged", "shared_promoted", "normalization_or_other")
    }
    ok(counts == {"new_relevant": 32, "new_explicit_nonrelevant": 0, "new_unjudged": 46, "shared_promoted": 4, "normalization_or_other": 0}, "E4 primary cause counts")
    ok(all(v["count_bge_plus_qwen"] >= 0 for ds in ("fiqa", "nfcorpus", "scifact") for v in e4["reranker_average"][ds]["primary_cause"].values()), "E4 counts nonnegative")

    print(f"checks={checks} failures={len(failures)}")
    for name in failures:
        print("FAIL", name)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
