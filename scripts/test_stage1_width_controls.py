#!/usr/bin/env python3
"""Correctness checks for the P1 first-stage-width controls."""
from __future__ import annotations

import gzip
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "results/analysis/stage1_width_controls_20261216.json.gz"


def main():
    d = json.load(gzip.open(ART, "rt", encoding="utf-8"))
    checks = 0
    failures = []
    def ck(cond, name):
        nonlocal checks
        checks += 1
        if not cond:
            failures.append(name)
    ck(d["protocol"]["budgets"] == [10, 15, 20, 25, 40], "budgets")
    ck(set(d["by_budget"]) == {"10", "15", "20", "25", "40"}, "budget keys")
    expected = {
        10: ({"current": .555073, "fixed50": .552425, "double": .554652}, .539247),
        15: ({"current": .557980, "fixed50": .555672, "double": .557268}, .552860),
        20: ({"current": .557974, "fixed50": .555911, "double": .556858}, .558011),
        25: ({"current": .559158, "fixed50": .556504, "double": .556504}, .559158),
        40: ({"current": .558096, "fixed50": .557382, "double": .556604}, .558096),
    }
    for k, (vals, direct) in expected.items():
        b = d["by_budget"][str(k)]
        ck(b["K"] == k, f"K field {k}")
        ck(abs(b["metric_macro"]["direct_three_way_k"]["macro"] - direct) < 5e-7,
           f"direct {k}")
        ck(b["degenerate_current"] == (k in (25, 40)), f"degenerate {k}")
        for name, w in b["first_stage_widths"].items():
            ck(abs(b["metric_macro"][name]["macro"] - vals[name]) < 5e-7,
               f"macro {k} {name}")
            ds = b["metric_macro"][name]["by_dataset"]
            mm = sum(ds.values()) / 3
            ck(abs(mm - b["metric_macro"][name]["macro"]) < 1e-12,
               f"dataset closure {k} {name}")
            for rr in ("bge", "qwen"):
                rrds = b["per_reranker_macro"][name][rr]["by_dataset"]
                ck(abs(sum(rrds.values()) / 3 -
                       b["per_reranker_macro"][name][rr]["macro"]) < 1e-12,
                   f"per-reranker closure {k} {name} {rr}")
        # query arrays, paired direct, closure
        pq = b["per_query"]
        for ds in ("fiqa", "nfcorpus", "scifact"):
            qb = pq[ds]["bge"]
            qq = pq[ds]["qwen"]
            ck(qb["qids"] == qq["qids"], f"qid alignment {k} {ds}")
            for name in b["first_stage_widths"]:
                mb = sum(qb[name]) / len(qb[name])
                mq = sum(qq[name]) / len(qq[name])
                ck(abs((mb + mq) / 2 - b["per_cell"][ds]["bge"][name] / 2 -
                       (b["per_cell"][ds]["qwen"][name] / 2)) < 1e-9,
                   f"cell mean {k} {ds} {name}")
                ck(abs(mb - b["per_cell"][ds]["bge"][name]) < 1e-9,
                   f"bge query mean {k} {ds} {name}")
                ck(abs(mq - b["per_cell"][ds]["qwen"][name]) < 1e-9,
                   f"qwen query mean {k} {ds} {name}")
        for name in b["first_stage_widths"]:
            bb = b["bootstrap"][f"stage2_{name}_vs_direct_three_way"]
            ck(bb["stratified_by_dataset"] == 1 and bb["equal_dataset_weights"] == 1,
               f"stratified {k} {name}")
            ck(bb["queries"] == 1271, f"queries {k} {name}")
            ck(bb["ci95"][0] <= bb["mean"] <= bb["ci95"][1], f"ci {k} {name}")
            if k in (25, 40) and name == "current":
                ck(abs(bb["mean"]) < 1e-15, f"degenerate zero {k}")
    # K15 current must match the main two-stage and direct K15 artifact values.
    b15 = d["by_budget"]["15"]
    ck(abs(b15["metric_macro"]["current"]["macro"] - 0.5579796704624497) < 1e-12,
       "K15 two-stage E1")
    ck(abs(b15["metric_macro"]["direct_three_way_k"]["macro"] - 0.5528598542443043) < 1e-12,
       "K15 direct three-way")
    # per-reranker K15 macro
    ck(abs(b15["per_reranker_macro"]["current"]["bge"]["macro"] -
           0.5587051988662936) < 1e-12, "K15 bge")
    ck(abs(b15["per_reranker_macro"]["current"]["qwen"]["macro"] -
           0.5572541420586058) < 1e-12, "K15 qwen")
    print(json.dumps({"checks": checks, "failures": failures,
                      "status": "passed" if not failures else "failed"}, indent=2))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
