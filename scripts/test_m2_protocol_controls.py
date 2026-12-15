#!/usr/bin/env python3
"""Checks for the M2 candidate-protocol A/B/C/D artifact (SciFact/NFCorpus/FiQA)."""
from __future__ import annotations

import gzip
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "results/analysis/m2_protocol_controls_20261216.json.gz"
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
    check("M2 datasets", set(d["datasets"]) == {"scifact", "nfcorpus", "fiqa"})
    check("M2 rerankers", set(d["protocol"]["rerankers"]) == {"bge", "qwen"})
    check("M2 protocols", set(d["macro"]) == {"A", "B", "C", "D"})
    check("M2 definition A", "mxbai" in d["protocol"]["definitions"]["A"])
    check("M2 definition C", "BM25" in d["protocol"]["definitions"]["C"])
    check("M2 stratified bootstrap", "stratified" in str(d["protocol"]["bootstrap"]).lower())

    expected_a = {
        "two_way_rrf_k15": 0.5556002867250477,
        "three_way_rrf_k15": 0.5528598542443043,
        "three_way_rrf_k25": 0.55915763454454,
        "two_stage_k15": 0.5579796704624497,
        "full_k100": 0.5573331657918197,
    }
    expected_b = {
        "two_way_rrf_k15": 0.5561529021361812,
        "three_way_rrf_k15": 0.5515542579590321,
        "three_way_rrf_k25": 0.5555802880014934,
        "two_stage_k15": 0.5541135461336818,
        "full_k100": 0.5565026541470673,
    }
    expected_c = {
        "two_way_rrf_k15": 0.5033988154001824,
        "three_way_rrf_k15": 0.5039590127805998,
        "three_way_rrf_k25": 0.5059955456695676,
        "two_stage_k15": 0.5039618053401956,
        "full_k100": 0.5066304641683145,
    }
    expected_d = {
        "two_way_rrf_k15": 0.504417526873552,
        "three_way_rrf_k15": 0.5043530127985961,
        "three_way_rrf_k25": 0.5058677017601475,
        "two_stage_k15": 0.5032919209403914,
        "full_k100": 0.5069468885146756,
    }
    for protocol, expected in zip("ABCD", (expected_a, expected_b, expected_c, expected_d)):
        for method, value in expected.items():
            got = d["macro"][protocol][method]
            check(f"M2 {protocol} {method} macro", close(got["macro"], value), got["macro"])
            by = got["by_dataset"]
            check(f"M2 {protocol} {method} dataset closure",
                  close(sum(by.values()) / len(by), value), by)
            check(f"M2 {protocol} {method} reranker closure",
                  set(got["by_dataset_reranker"]) == {"bge", "qwen"})

    # A must reproduce the original E1 macro numbers exactly.
    check("M2 A reproduces E1 two-way", close(d["macro"]["A"]["two_way_rrf_k15"]["macro"], 0.5556002867250477))
    check("M2 A reproduces E1 two-stage", close(d["macro"]["A"]["two_stage_k15"]["macro"], 0.5579796704624497))

    def comp(method, pair):
        return d["comparisons"][f"{method}::{pair}"]

    c = comp("two_stage_k15", "B-A")
    check("M2 two-stage B-A significant negative",
          close(c["mean"], -0.0038661243287679715)
          and c["bootstrap"]["ci95"][1] < 0
          and c["bootstrap"]["p_bootstrap"] < 0.05, c)
    check("M2 two-stage B-A stratification",
          c["bootstrap"]["queries"] == 1271
          and c["bootstrap"]["n_datasets"] == 3
          and c["bootstrap"]["stratified_by_dataset"] is True)
    check("M2 two-stage B-A per-dataset",
          close(c["by_dataset"]["scifact"], -0.0026621030715637197)
          and close(c["by_dataset"]["nfcorpus"], -0.0011559081603939535)
          and close(c["by_dataset"]["fiqa"], -0.007780361754346241))
    check("M2 two-stage B-A dataset closure",
          close(sum(c["by_dataset"].values()) / 3, c["mean"]))
    c = comp("two_stage_k15", "C-A")
    check("M2 two-stage C-A large negative",
          close(c["mean"], -0.05401786512225406)
          and c["bootstrap"]["ci95"][1] < 0, c)
    c = comp("two_stage_k15", "D-C")
    check("M2 two-stage D-C unresolved",
          close(c["mean"], -0.0006698843998041993)
          and c["bootstrap"]["ci95"][0] < 0 < c["bootstrap"]["ci95"][1], c)
    c = comp("three_way_rrf_k15", "B-A")
    check("M2 three-way B-A unresolved",
          close(c["mean"], -0.001305596285272179)
          and c["bootstrap"]["ci95"][0] < 0 < c["bootstrap"]["ci95"][1], c)
    c = comp("three_way_rrf_k15", "D-C")
    check("M2 three-way D-C unresolved",
          close(c["mean"], 0.00039400001799631503)
          and c["bootstrap"]["ci95"][0] < 0 < c["bootstrap"]["ci95"][1], c)
    c = comp("two_way_rrf_k15", "B-A")
    check("M2 two-way B-A unresolved",
          c["bootstrap"]["ci95"][0] < 0 < c["bootstrap"]["ci95"][1], c)
    c = comp("two_way_rrf_k15", "C-A")
    check("M2 two-way C-A negative",
          close(c["mean"], -0.052201471324865335) and c["bootstrap"]["ci95"][1] < 0, c)

    # Selection-rule interaction across candidate protocols.
    check("M2 A two-stage beats three-way",
          d["macro"]["A"]["two_stage_k15"]["macro"] > d["macro"]["A"]["three_way_rrf_k15"]["macro"])
    check("M2 B two-stage beats three-way",
          d["macro"]["B"]["two_stage_k15"]["macro"] > d["macro"]["B"]["three_way_rrf_k15"]["macro"])
    check("M2 D two-stage below three-way",
          d["macro"]["D"]["two_stage_k15"]["macro"] < d["macro"]["D"]["three_way_rrf_k15"]["macro"])

    result = {
        "status": "passed" if not FAILURES else "failed",
        "n_checks": len(CHECKS),
        "n_failures": len(FAILURES),
        "first_failures": FAILURES[:8],
    }
    out = ROOT / "results/analysis/test_m2_protocol_controls_20261216.json"
    out.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps(result, indent=1))
    if FAILURES:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
