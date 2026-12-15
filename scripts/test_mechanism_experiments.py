#!/usr/bin/env python3
"""Independent checks for the third-phase mechanism artifacts.

Checks the frozen artifacts for F4 (BM25 single swap), F5 (visible-rank
boundary intervention), F6 (external three-way K15 comparator), M1 (visible
depth), M3 (swap counts) and M4 (document diagnostics).  It also exercises
the pure reference functions directly so the artifact cannot drift away from
the protocol.
"""
from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import truncation_mechanism as tm  # noqa: E402

CHECKS = []
FAILURES = []


def check(name, condition, detail=None):
    CHECKS.append(name)
    if not condition:
        FAILURES.append({"name": name, "detail": detail})


def load(name):
    with gzip.open(ROOT / "results/analysis" / name, "rt", encoding="utf-8") as f:
        return json.load(f)


def close(a, b, tol=1e-9):
    return abs(float(a) - float(b)) <= tol


def ci(obj):
    return obj.get("ci95", obj.get("ci")) if isinstance(obj, dict) else None


def main():
    t = load("truncation_mechanism_20261216.json.gz")
    m = load("mechanism_experiments_20261216.json.gz")

    # ---- pure reference functions ----
    r = 100
    raw = 1.0 / (60.0 + r)
    check("rrf standard term", close(tm.bm25_rrf_term(r, 100, "standard"), raw))
    check("rrf boundary term", close(tm.bm25_rrf_term(r, 100, "boundary"), raw - 1.0 / 161.0))
    check("rrf weight term", close(tm.bm25_rrf_term(r, 100, "weight_control"),
                                   (1.0 - 61.0 / 161.0) * raw))
    check("rrf missing term is zero", tm.bm25_rrf_term(None, 100, "standard") == 0.0
          and tm.bm25_rrf_term(101, 100, "boundary") == 0.0
          and tm.bm25_rrf_term(101, 100, "weight_control") == 0.0)

    # ---- F4 single swap ----
    f4 = t["F4_bm25_white"] if "F4_bm25_white" in t else t["F4_bm25_single_swap"]
    macro = f4["macro"]
    check("F4 BM25 delta macro", close(macro["bm25_top"]["macro"], 0.004516817057000753))
    check("F4 baseline + delta = swap",
          close(0.5556002867250477 + macro["bm25_top"]["macro"], 0.5601171037820484))
    check("F4 BM25 positive every dataset",
          all(macro["bm25_top"][ds] > 0 for ds in ("fiqa", "nfcorpus", "scifact")))
    comp = macro["bm25_top"]["components"]
    check("F4 new positive", comp["new_mean"] > 0)
    check("F4 removed negative", comp["removed_mean"] < 0)
    check("F4 identity closes", comp["identity_max_abs_error"] < 1e-12)
    check("F4 query total", comp["n_queries_total"] == 2542)
    check("F4 BM25 is best single-swap rule",
          all(macro["bm25_top"]["macro"] >= macro[rule]["macro"]
              for rule in ("dense_top", "e5_top", "rrf3_top", "next_mxbai")))
    check("F4 outcome counts sum",
          f4["outcomes_vs_full100"]["improved"] + f4["outcomes_vs_full100"]["degraded"]
          + f4["outcomes_vs_full100"]["unchanged"] == 1271
          and f4["outcomes_vs_full100"]["severe_drop_0.10"]
          <= f4["outcomes_vs_full100"]["degraded"])

    # ---- F5 missing-rank intervention ----
    f5 = t["F5_missing_rank_intervention"]
    fm = f5["macro"]
    check("F5 standard direct", close(fm["standard"]["macro"]["direct"], 0.5528598542443043))
    check("F5 standard two-stage", close(fm["standard"]["macro"]["two_stage"], 0.5579796704624497))
    check("F5 boundary direct", close(fm["boundary"]["macro"]["direct"], 0.558150571967356))
    check("F5 boundary two-stage", close(fm["boundary"]["macro"]["two_stage"], 0.5570151653283759))
    check("F5 weight direct", close(fm["weight_control"]["macro"]["direct"], 0.5568887998967271))
    check("F5 weight two-stage", close(fm["weight_control"]["macro"]["two_stage"], 0.5581442295279656))
    check("F5 standard stage2 gain positive",
          fm["standard"]["macro"]["stage2_contribution"] > 0)
    check("F5 boundary stage2 gain negative",
          fm["boundary"]["macro"]["stage2_contribution"] < 0)
    boot = f5["bootstrap"]
    check("F5 interaction boundary-minus-standard negative",
          abs(boot["interaction_boundary_vs_standard_stage2"]["mean"] - (-0.0062547)) < 2e-5)
    check("F5 interaction CI negative",
          boot["interaction_boundary_vs_standard_stage2"]["ci95"][1] < 0)
    check("F5 boundary vs weight direct CI spans zero",
          boot["boundary_minus_weight_control_direct"]["ci95"][0] < 0
          < boot["boundary_minus_weight_control_direct"]["ci95"][1])
    check("F5 boundary vs weight two-stage negative",
          boot["boundary_minus_weight_control_two_stage"]["mean"] < 0
          and boot["boundary_minus_weight_control_two_stage"]["ci95"][1] < 0)
    for key in ("boundary_minus_standard_direct", "standard_stage2_contribution",
                "boundary_stage2_contribution", "weight_control_stage2_contribution"):
        check("F5 bootstrap key " + key, key in boot)

    # ---- F6 external three-way ----
    f6 = t["F6_external_three_way_comparator"]
    g = f6["macro"]
    check("F6 external datasets", set(f6["per_dataset"]) == {"quora", "nq", "dbpedia", "climate"})
    check("F6 macro two-way", close(g["two_way_rrf_k15"], 0.5053644859462976))
    check("F6 macro two-stage", close(g["two_stage_k15"], 0.5041608070571164))
    check("F6 macro three-way K15", close(g["rrf_k15"], 0.5070325920029866))
    check("F6 macro three-way K25", close(g["rrf_k25"], 0.5068297500725621))
    check("F6 macro full", close(g["rrf_k100"], 0.5124025654933244))
    check("F6 macro sequential", close(g["sequential_k15"], 0.5027168820198545))
    comp6 = f6["comparisons"]["two_stage_k15_minus_rrf_k15"]
    check("F6 two-stage vs three-way negative", comp6["mean"] < 0)
    check("F6 two-stage vs three-way CI negative", comp6["ci95"][1] < 0)
    check("F6 per-dataset direction negative",
          all(v < 0 for v in comp6["per_dataset_means"].values()))
    check("F6 queries", comp6["queries"] == 800 and comp6["stratified_by_dataset"])

    # ---- M1 visible depth ----
    m1 = m["M1_visible_depth"]["by_dataset_reranker"]
    b = m1["bm25"]
    for L, std, bnd in (("10", 0.5576948795270945, 0.5562542274441645),
                       ("25", 0.5537531351279298, 0.5574459559438858),
                       ("50", 0.5542691215310719, 0.557863717446662),
                       ("100", 0.5528598542443043, 0.558150571967356)):
        check("M1 bm25 standard L" + L, close(b[L]["standard"]["direct"]["macro"], std))
        check("M1 bm25 boundary L" + L, close(b[L]["boundary"]["direct"]["macro"], bnd))
    check("M1 depth list", set(m1["bm25"]) == {"10", "20", "25", "30", "50", "75", "100"})
    for axis in ("bm25", "e5", "both"):
        for L in m1[axis]:
            d = m1[axis][L]
            check(f"M1 mode keys {axis} {L}",
                  set(d) == {"standard", "boundary", "weight_control"})
            check(f"M1 policy keys {axis} {L}",
                  all(set(d[mode]) == {"direct", "two_stage"} for mode in d)
                  and all(set(d[mode][pol]) == {"bge", "qwen", "macro", "by_dataset_macro"}
                          for mode in d for pol in ("direct", "two_stage")))

    # ---- M3 swap counts ----
    m3 = m["M3_swap_counts"]
    table = m3["macro_table"]
    check("M3 m list", list(table) == ["0", "1", "2", "3", "5", "8", "10", "15"])
    base = 0.5556002867250477
    check("M3 m0 base", all(close(table["0"][r], base) for r in table["0"]))
    check("M3 bm25 m1", close(table["1"]["bm25_top"], 0.5601171037820484))
    check("M3 boundary m1", close(table["1"]["boundary_rrf_top"], 0.5582419191762903))
    check("M3 rrf3 m1", close(table["1"]["rrf3_top"], 0.5582247406835321))
    check("M3 m1 bm25 best", max(table["1"].values()) == table["1"]["bm25_top"])
    check("M3 m15 collapse", max(table["15"].values()) < 0.10)
    check("M3 bootstrap bm25", m3["bootstrap"]["bm25_top_m1_vs_m0"]["mean"]
          > 0 and m3["bootstrap"]["bm25_top_m1_vs_m0"]["stratified_by_dataset"])
    check("M3 by cell coverage",
          len(m3["by_cell"]) == 6
          and all(len(by_m) == 8 for by_m in m3["by_cell"].values())
          and all(len(by_m[mm]) == 2 and all(len(by_m[mm][rr]) == 3
                                             for rr in by_m[mm])
                  for by_m in m3["by_cell"].values() for mm in by_m)
          and all(np.isfinite(float(x)) for by_m in m3["by_cell"].values()
                  for by_mm in by_m.values() for by_rr in by_mm.values()
                  for x in by_rr.values()))

    # ---- M4 diagnostics ----
    m4 = m["M4_bm25_swap_diagnostics"]["unique_total"]
    check("M4 unique queries", m4["n_queries"] == 1271)
    check("M4 E5-missing count", m4["j_e5_missing"] == 655)
    check("M4 relevant incoming", m4["j_relevant"] == 71)
    check("M4 incoming top10", m4["j_enters_top10"] == 387)
    check("M4 removed relevant", m4["removed_doc_relevant"] == 57)
    check("M4 removed top10", m4["removed_doc_top10"] == 326)

    result = {"status": "passed" if not FAILURES else "failed",
              "n_checks": len(CHECKS), "n_failures": len(FAILURES),
              "first_failures": FAILURES[:8]}
    out = ROOT / "results/analysis/test_mechanism_experiments_20261216.json"
    out.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps(result, indent=1))
    if FAILURES:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
