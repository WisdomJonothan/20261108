#!/usr/bin/env python3
"""Correctness checks for F4/F5/F6 truncation-mechanism artifacts."""
from __future__ import annotations

import gzip
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "results/analysis/truncation_mechanism_20261216.json.gz"
CHECKS = []
FAILURES = []


def check(name, cond, detail=None):
    CHECKS.append(name)
    if not cond:
        FAILURES.append({"check": name, "detail": detail})


def close(a, b, tol=1e-9):
    return abs(float(a) - float(b)) <= tol


def main():
    with gzip.open(ART, "rt", encoding="utf-8") as f:
        d = json.load(f)
    check("artifact keys", {"F4_bm25_single_swap", "F5_missing_rank_intervention",
                            "F6_external_three_way_comparator", "protocol_meta"} <= set(d))
    f4 = d["F4_bm25_single_swap"]
    f5 = d["F5_missing_rank_intervention"]
    f6 = d["F6_external_three_way_comparator"]

    # F4: BM25 single swap vs base/others, semantic identity.
    m4 = f4["macro"]["bm25_top"]
    check("F4 bm25 macro", close(m4["macro"], 0.004516817057000753))
    check("F4 base composite",
          close(m4["macro"] + 0.5556002867250477, 0.5601171037820484))
    check("F4 dataset signs",
          all(v > 0 for k, v in m4.items() if k in ("fiqa", "nfcorpus", "scifact")))
    comp = m4["components"]
    check("F4 component identity",
          abs(comp["new_mean"] + comp["removed_mean"] + comp["shared_mean"]
              - m4["macro"]) < 1e-12)
    check("F4 identity max error", comp["identity_max_abs_error"] < 1e-12)
    check("F4 bm25 bootstrap significant",
          f4["bootstrap"]["bm25_top_vs_two_way"]["ci95"][0] > 0
          and f4["bootstrap"]["bm25_top_vs_two_way"]["queries"] == 1271)
    check("F4 bm25 vs two-stage CI includes zero",
          f4["bootstrap"]["bm25_top_vs_two_stage"]["ci95"][0] < 0
          < f4["bootstrap"]["bm25_top_vs_two_stage"]["ci95"][1])

    # F5: reference implementation reproduction and interaction.
    check("F5 standard", close(f5["macro"]["standard"]["macro"]["direct"], 0.5528598542443043)
          and close(f5["macro"]["standard"]["macro"]["two_stage"], 0.5579796704624497))
    check("F5 boundary", close(f5["macro"]["boundary"]["macro"]["direct"], 0.558150571967356)
          and close(f5["macro"]["boundary"]["macro"]["two_stage"], 0.5570151653283759))
    check("F5 weight control",
          close(f5["macro"]["weight_control"]["macro"]["direct"], 0.5568887998967271)
          and close(f5["macro"]["weight_control"]["macro"]["two_stage"], 0.5581442295279656))
    inter = f5["bootstrap"]["interaction_boundary_vs_standard_stage2"]
    check("F5 interaction negative", close(inter["mean"], -0.006255222857125324)
          and inter["ci95"][1] < 0)
    check("F5 weight interaction not established",
          f5["bootstrap"]["boundary_minus_weight_control_direct"]["ci95"][0] < 0
          < f5["bootstrap"]["boundary_minus_weight_control_direct"]["ci95"][1])
    check("F5 standard stage2 positive",
          f5["macro"]["standard"]["macro"]["stage2_contribution"] > 0)
    check("F5 boundary stage2 negative",
          f5["macro"]["boundary"]["macro"]["stage2_contribution"] < 0)

    # F6: external same-information three-way K15 comparator.
    m6 = f6["macro"]
    check("F6 macros",
          close(m6["two_way_rrf_k15"], 0.5053644859462976)
          and close(m6["two_stage_k15"], 0.5041608070571164)
          and close(m6["rrf_k15"], 0.5070325920029866)
          and close(m6["k100_e5"], 0.5124025654933244))
    comp6 = f6["comparisons"]["two_stage_vs_three_way_same_information"]
    check("F6 comparison", close(comp6["mean"], -0.00287178494587016)
          and comp6["ci95"][1] < 0 and comp6["queries"] == 800
          and comp6["n_datasets"] == 4)
    pm = comp6["per_dataset_means"]
    check("F6 per-dataset negative",
          all(close(pm[k], v) for k, v in {
              "quora": -0.003094785694819855, "nq": -0.003950081541627495,
              "dbpedia": -0.003925367982777068, "climate": -0.0005169045642562226}.items()))
    check("F6 per-dataset files", set(f6["per_dataset"]) == {"quora", "nq", "dbpedia", "climate"})

    result = {"status": "passed" if not FAILURES else "failed",
              "n_checks": len(CHECKS), "n_failures": len(FAILURES),
              "first_failures": FAILURES[:8]}
    out = ROOT / "results/analysis/test_truncation_mechanism_20261216.json"
    out.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps(result, indent=1))
    if FAILURES:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
