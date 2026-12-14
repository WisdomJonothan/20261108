#!/usr/bin/env python3
"""Consistency tests for the fixed-budget selection experiments."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ANALYSIS = ROOT / "results" / "analysis"
sys.path.insert(0, str(ROOT / "scripts"))

from selection_common import global_selection, rank_map, rows_by_qid, triple_rrf_scores  # noqa: E402


def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def main():
    checks = []
    failures = []

    def check(name, ok, detail=""):
        checks.append({"name": name, "ok": bool(ok), "detail": str(detail)})
        if not ok:
            failures.append({"name": name, "detail": str(detail)})

    # 1. Standard truncated RRF formula, including missing-rank zero.
    docs = ["a", "b", "c"]
    e5 = {"a": 1}
    bm = {"c": 1}
    scores = triple_rrf_scores(docs, e5, bm)
    expected = np.array([1 / 61 + 1 / 61, 1 / 62, 1 / 63 + 1 / 61])
    check("rrf standard formula", np.allclose(scores, expected),
          {"got": scores.tolist(), "expected": expected.tolist()})
    legacy_missing = 1 / (60 + 1000)
    check("rrf missing contributes zero", scores[1] == 1 / 62 and
          not np.isclose(scores[1], 1 / 62 + legacy_missing),
          float(scores[1]))
    check("rrf three-way includes mxbai", np.isclose(scores[0], 1 / 61 + 1 / 61))

    # 2. Exact K25 targets from the latest review (six cells).
    k25_targets = {
        ("fiqa", "bge"): 0.49740, ("fiqa", "qwen"): 0.49512,
        ("nfcorpus", "bge"): 0.40102, ("nfcorpus", "qwen"): 0.40923,
        ("scifact", "bge"): 0.77510, ("scifact", "qwen"): 0.77708,
    }
    global_artifacts = {}
    for ds in ("fiqa", "nfcorpus", "scifact"):
        path = ANALYSIS / f"global_candidate_selection_{ds}_20261214.json"
        check(f"global artifact exists: {ds}", path.exists(), str(path))
        if not path.exists():
            continue
        d = load(path)
        global_artifacts[ds] = d
        for model in ("bge", "qwen"):
            got = round(d["summaries"][model]["rrf_k25"], 5)
            tgt = k25_targets[(ds, model)]
            check(f"K25 target {ds}/{model}", abs(got - tgt) < 5e-6,
                  {"got": got, "target": tgt})
            check(f"K25 finite {ds}/{model}", np.isfinite(d["summaries"][model]["rrf_k25"]))
        check(f"K25 budgets {ds}", d["budgets"] == [10, 15, 20, 25, 30, 40, 50, 100],
              d["budgets"])
        check(f"K25 query count {ds}", d["queries"] in (300, 323, 648), d["queries"])

    # Direct deterministic selection checks on FiQA.
    if "fiqa" in global_artifacts:
        d = rows_by_qid(ANALYSIS / "fiqa_untouched_20261213.json.gz")
        e = rows_by_qid(ANALYSIS / "e5_fiqa_fixed_20261214.json.gz")
        b = rows_by_qid(ANALYSIS / "bm25_fiqa_v2_20261213.json.gz")
        qid = sorted(set(d) & set(e) & set(b))[0]
        docs = [str(x) for x in d[qid]["docs"]]
        idx = global_selection(docs, rank_map(e[qid]), rank_map(b[qid]), 25)
        check("K25 unique count", len(idx) == 25 and len(set(idx)) == 25, len(idx))
        check("K25 deterministic repeat", idx == global_selection(docs, rank_map(e[qid]), rank_map(b[qid]), 25))
        check("K25 tail count matches artifact",
              sum(i >= 30 for i in idx) == global_artifacts["fiqa"]["per_query"][0]["rrf_top25_tail_count"])

    # 3. Selection-scale decomposition identities and historical values.
    expected_decomp = {
        ("fiqa", "bge", "legacy"): (0.003999, 0.001096, 0.002903),
        ("fiqa", "qwen", "legacy"): (0.003192, 0.001530, 0.001661),
        ("nfcorpus", "bge", "legacy"): (-0.000023, 0.000506, -0.000530),
        ("nfcorpus", "qwen", "legacy"): (0.000566, 0.001250, -0.000684),
        ("scifact", "bge", "legacy"): (0.001162, 0.001314, -0.000153),
        ("scifact", "qwen", "legacy"): (0.001162, 0.001096, 0.000067),
    }
    for ds in ("fiqa", "nfcorpus", "scifact"):
        path = ANALYSIS / f"selection_scale_decomposition_{ds}_20261214.json"
        check(f"decomposition artifact exists: {ds}", path.exists(), str(path))
        if not path.exists():
            continue
        d = load(path)
        max_err = max(
            abs(r[m][label]["candidate"] + r[m][label]["scale"] - r[m][label]["total"])
            for r in d["per_query"] for m in ("bge", "qwen") for label in ("standard", "legacy")
        )
        check(f"decomposition identity {ds}", max_err < 1e-12, max_err)
        for model in ("bge", "qwen"):
            s = d["summaries"][model]["legacy"]
            tgt = expected_decomp[(ds, model, "legacy")]
            got = (round(s["total"], 6), round(s["candidate"], 6), round(s["scale"], 6))
            check(f"legacy decomposition {ds}/{model}",
                  all(abs(a - b) < 1e-6 for a, b in zip(got, tgt)),
                  {"got": got, "target": tgt})
            check(f"standard decomposition finite {ds}/{model}",
                  all(np.isfinite(d["summaries"][model]["standard"][k])
                      for k in ("total", "candidate", "scale")))

    # 3b. SciDocs frozen K25: negative transfer, not a universal gain.
    scidocs_path = ANALYSIS / "scidocs_global_selection_20261214.json"
    check("SciDocs frozen K25 artifact exists", scidocs_path.exists(), str(scidocs_path))
    if scidocs_path.exists():
        d = load(scidocs_path)
        m = d["means"]
        c = d["comparisons"]
        check("SciDocs K25 target", round(m["rrf_k25"], 6) == 0.227742,
              round(m["rrf_k25"], 6))
        check("SciDocs sequential K25 target", round(m["sequential_k25"], 6) == 0.229628,
              round(m["sequential_k25"], 6))
        check("SciDocs K100+E5 target", round(m["k100_e5"], 6) == 0.230458,
              round(m["k100_e5"], 6))
        check("SciDocs support20 target", round(m["k100_support20"], 6) == 0.226881,
              round(m["k100_support20"], 6))
        check("SciDocs K25 below K100+E5",
              c["rrf_k25_vs_k100_e5"]["mean"] < 0 and
              c["rrf_k25_vs_k100_e5"]["ci95"][1] < 0,
              c["rrf_k25_vs_k100_e5"])
        check("SciDocs selection counts",
              abs(d["selection"]["rrf_top25_mean_head"] - 18.062) < 1e-6 and
              abs(d["selection"]["rrf_top25_mean_tail"] - 6.938) < 1e-6,
              d["selection"])

    # 3c. K100 three-way support baselines.
    three_targets = {
        ("fiqa", "bge"): (0.486642, 0.492442, 0.493624, 0.490161),
        ("fiqa", "qwen"): (0.477909, 0.490160, 0.493418, 0.488477),
        ("nfcorpus", "bge"): (0.397591, 0.401257, 0.401492, 0.399660),
        ("nfcorpus", "qwen"): (0.405942, 0.406578, 0.407542, 0.406883),
        ("scifact", "bge"): (0.773250, 0.776663, 0.774867, 0.775077),
        ("scifact", "qwen"): (0.773937, 0.776900, 0.771366, 0.775944),
    }
    for ds in ("fiqa", "nfcorpus", "scifact"):
        path = ANALYSIS / f"three_way_k100_{ds}_20261214.json"
        check(f"three-way K100 artifact exists: {ds}", path.exists(), str(path))
        if not path.exists():
            continue
        d = load(path)
        for model in ("bge", "qwen"):
            means = d["summary"]["models"][model]["means"]
            tgt = three_targets[(ds, model)]
            got = (round(means["none"], 6), round(means["e5"], 6),
                   round(means["support20"], 6), round(means["support10"], 6))
            check(f"three-way K100 targets {ds}/{model}",
                  all(abs(a - b) < 1e-6 for a, b in zip(got, tgt)),
                  {"got": got, "target": tgt})
            c = d["summary"]["models"][model]["comparisons"]["support20_vs_e5"]
            check(f"three-way identity {ds}/{model}",
                  abs(c["mean"] - (means["support20"] - means["e5"])) < 1e-12,
                  c["mean"])

    # 4. Fixed-scale exact oracle: exact >= fixed RSF, and review targets.
    exact_targets = {
        ("fiqa", "bge"): (0.490120, 0.489522, 5),
        ("fiqa", "qwen"): (0.488369, 0.487119, 9),
        ("nfcorpus", "bge"): (0.404093, 0.401297, None),
        ("nfcorpus", "qwen"): (0.408950, 0.405396, None),
        ("scifact", "bge"): (0.779038, 0.777023, None),
        ("scifact", "qwen"): (0.778950, 0.774613, None),
    }
    for ds in ("fiqa", "nfcorpus", "scifact"):
        path = ANALYSIS / f"fixed_scale_exact_oracle_{ds}_20261214.json"
        check(f"fixed oracle artifact exists: {ds}", path.exists(), str(path))
        if not path.exists():
            continue
        d = load(path)
        for model in ("bge", "qwen"):
            s = d["summaries"][model]
            check(f"exact oracle dominates fixed RRF {ds}/{model}",
                  s["exact_oracle"] + 1e-12 >= s["fixed_scale_rrf"],
                  (s["exact_oracle"], s["fixed_scale_rrf"]))
            pos = sum(r[model]["exact_oracle"] + 1e-12 < r[model]["fixed_scale_rrf"]
                      for r in d["per_query"])
            check(f"exact oracle never below fixed RRF per query {ds}/{model}", pos == 0, pos)
            tgt = exact_targets[(ds, model)]
            check(f"exact oracle target {ds}/{model}",
                  round(s["exact_oracle"], 6) == tgt[0], (round(s["exact_oracle"], 6), tgt[0]))
            check(f"fixed RRF target {ds}/{model}",
                  round(s["fixed_scale_rrf_legacy"], 6) == tgt[1],
                  (round(s["fixed_scale_rrf_legacy"], 6), tgt[1]))
            headroom = sum(r[model]["headroom_vs_fixed_rrf"] > 1e-12 for r in d["per_query"])
            if tgt[2] is not None:
                check(f"positive headroom queries {ds}/{model}", headroom == tgt[2], headroom)
            check(f"exact oracle tail count {ds}/{model}",
                  all(len(r[model]["exact_selected_tail"]) == 10 for r in d["per_query"]))

    # 5. Permutation: legacy targets from Table 5; true-swap identity.
    perm_targets = {
        ("fiqa", "bge"): (0.492667, 0.490769, 0.001898),
        ("fiqa", "qwen"): (0.489336, 0.488059, 0.001276),
        ("nfcorpus", "bge"): (0.401013, 0.399394, 0.001619),
        ("nfcorpus", "qwen"): (0.407471, 0.404939, 0.002532),
        ("scifact", "bge"): (0.776169, 0.776709, -0.000540),
        ("scifact", "qwen"): (0.775926, 0.777624, -0.001698),
    }
    for ds in ("fiqa", "nfcorpus", "scifact"):
        path = ANALYSIS / f"selection_permutation_{ds}_20261214.json"
        check(f"permutation artifact exists: {ds}", path.exists(), str(path))
        if not path.exists():
            continue
        d = load(path)
        for model in ("bge", "qwen"):
            s = d["summaries"][f"{model}_legacy"]
            tgt = perm_targets[(ds, model)]
            got = (round(s["true"], 6), round(s["swapped_mean_others"], 6), round(s["gain"], 6))
            check(f"legacy permutation target {ds}/{model}",
                  all(abs(a - b) < 2e-6 for a, b in zip(got, tgt)),
                  {"got": got, "target": tgt})
            check(f"permutation p in [0,1] {ds}/{model}",
                  0.0 <= s["permutation_p_one_sided"] <= 1.0,
                  s["permutation_p_one_sided"])
            diff = abs(s["true"] - s["swapped_mean_others"] - s["gain"])
            check(f"permutation gain identity {ds}/{model}", diff < 1e-12, diff)
            check(f"standard permutation present {ds}/{model}",
                  f"{model}_standard" in d["summaries"])

    # 6. Symmetric tail: all controls and original reproduction.
    for ds, expected_original in {
        "fiqa": (-0.02085449430120102, -0.0162445),
    }.items():
        path = ANALYSIS / f"symmetric_tail_competition_{ds}_20261214.json"
        check(f"symmetric artifact exists: {ds}", path.exists(), str(path))
        if not path.exists():
            continue
        d = load(path)
        for mode in ("original", "independent", "symmetric_intersection", "swapped_order"):
            for model in ("bge", "qwen"):
                s = d["summaries"].get(mode, {}).get(model)
                check(f"symmetric cell exists {ds}/{mode}/{model}", s is not None)
                if s:
                    check(f"symmetric finite {ds}/{mode}/{model}", np.isfinite(s["mean"]))
                    check(f"symmetric CI order {ds}/{mode}/{model}",
                          s["ci95"][0] <= s["mean"] <= s["ci95"][1])
        bge = d["summaries"]["original"]["bge"]["mean"]
        check("symmetric original BGE reproduction", abs(bge - expected_original[0]) < 1e-9, bge)

    # 6b. Marginal-utility binary pilot: values and CI/identity consistency.
    marginal_path = ANALYSIS / "marginal_utility_pilot_20261214.json"
    check("marginal-utility artifact exists", marginal_path.exists(), str(marginal_path))
    if marginal_path.exists():
        d = load(marginal_path)
        for ds in ("fiqa", "nfcorpus", "scifact"):
            s = d[ds]["summaries"]
            check(f"marginal-utility target {ds}",
                  s["target"] == "positive_marginal_ndcg_gain_added_to_K30_BGE_E5",
                  s["target"])
            diff = s["utility_k40_e5_bge"] - s["rrf_k40_e5_bge"]
            reported = s["utility_vs_rrf_k40_e5_bge"]["mean"]
            check(f"marginal-utility difference {ds}", abs(diff - reported) < 1e-12,
                  (diff, reported))
            ci = s["utility_vs_rrf_k40_e5_bge"]["ci95"]
            check(f"marginal-utility CI order {ds}", ci[0] <= reported <= ci[1], ci)
            check(f"marginal-utility selected tail {ds}",
                  all(len(r["selected_tail"]) == 10 for r in d[ds]["per_query"]))

    # 6c. ArguAna distribution-shift check: frozen K25 is negative.
    arguana_path = ANALYSIS / "arguana_global_selection_20261214.json"
    check("ArguAna selection artifact exists", arguana_path.exists(), str(arguana_path))
    if arguana_path.exists():
        a = load(arguana_path)
        check("ArguAna dataset", a["dataset"] == "arguana", a["dataset"])
        check("ArguAna queries", a["queries"] == 1406, a["queries"])
        check("ArguAna budgets", a["budgets"] == [10, 15, 20, 25, 30, 40, 50, 100],
              a["budgets"])
        targets = {
            "rrf_k25": 0.4715280152248359,
            "sequential_k25": 0.4795269959657671,
            "k100_e5": 0.4760847296668813,
            "k100_support20": 0.4822982806966829,
        }
        for name, target in targets.items():
            check(f"ArguAna target {name}", abs(a["means"][name] - target) < 1e-12,
                  (a["means"][name], target))
        c = a["comparisons"]["rrf_k25_vs_k100_e5"]
        check("ArguAna K25 vs K100+E5 difference",
              abs(c["mean"] - (a["means"]["rrf_k25"] - a["means"]["k100_e5"])) < 1e-12,
              c["mean"])
        check("ArguAna K25 vs K100+E5 negative", c["mean"] < 0 and c["ci95"][1] < 0,
              c)
        check("ArguAna selection head+tail",
              abs(a["selection"]["rrf_top25_mean_head"] +
                  a["selection"]["rrf_top25_mean_tail"] - 25.0) < 1e-9,
              a["selection"])
        rows_path = ANALYSIS / "arguana_global_selection_rows_20261214.json.gz"
        check("ArguAna rows artifact exists", rows_path.exists(), str(rows_path))
        if rows_path.exists():
            import gzip
            with gzip.open(rows_path, "rt", encoding="utf-8") as handle:
                payload = json.load(handle)
            rows = payload["per_query"]
            check("ArguAna row count", len(rows) == 1406, len(rows))
            check("ArguAna rows finite",
                  all(all(np.isfinite(r[k]) for k in
                          ("rrf_k25", "sequential_k25", "k100_e5", "k100_support20"))
                      for r in rows))

    # 7. No stale FiQA value / old oracle name in the report.
    report = (ROOT / "docs" / "DEPTH_CALIBRATION_EXTERNAL_20261213.md").read_text(encoding="utf-8")
    check("stale FiQA -0.01568 removed", "−.01568" not in report and "-0.01568" not in report
          and "−0.01568" not in report)
    check("correct FiQA -0.01496 present", "−.01496" in report or "-0.01496" in report)
    check("greedy oracle named in report", "Greedy Oracle" in report or "greedy_oracle" in report)
    check("standard RRF described in report", "标准" in report or "standard truncated" in report)
    check("marginal-utility pilot reported", "marginal-utility" in report.lower())
    check("marginal-utility artifact listed", "marginal_utility_pilot_20261214.json" in report)
    check("SciDocs frozen K25 negative result reported",
          "SciDocs" in report and "−.002716" in report)
    check("SciDocs frozen K25 script/artifact named",
          "scidocs_global_selection" in report)
    check("three-way K100 support baseline reported",
          "support20" in report and "three_way_k100" in report)

    payload = {
        "status": "passed" if not failures else "failed",
        "n_checks": len(checks),
        "n_failures": len(failures),
        "checks": checks,
        "failures": failures,
        "metric": "linear-gain nDCG@10, full official qrels",
    }
    out = ANALYSIS / "test_selection_consistency_20261214.json"
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: payload[k] for k in ("status", "n_checks", "n_failures")}, indent=2))
    if failures:
        print(json.dumps(failures, ensure_ascii=False, indent=2))
        raise SystemExit(1)


if __name__ == "__main__":
    main()
