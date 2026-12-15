#!/usr/bin/env python3
"""Consistency tests for the fixed-budget selection experiments."""
from __future__ import annotations

import gzip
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
    standard_targets = {
        ("fiqa", "bge"): (0.492299, 0.001565),
        ("fiqa", "qwen"): (0.488367, 0.000610),
        ("nfcorpus", "bge"): (0.401271, 0.001595),
        ("nfcorpus", "qwen"): (0.408405, 0.003432),
        ("scifact", "bge"): (0.776675, 0.000009),
        ("scifact", "qwen"): (0.775997, -0.001458),
    }
    for ds in ("fiqa", "nfcorpus", "scifact"):
        path = ANALYSIS / f"selection_permutation_{ds}_20261215.json"
        check(f"permutation artifact exists: {ds}", path.exists(), str(path))
        if not path.exists():
            continue
        d = load(path)
        for model in ("bge", "qwen"):
            st = d["summaries"][f"{model}_standard"]
            st_tgt = standard_targets[(ds, model)]
            check(f"standard permutation target {ds}/{model}",
                  abs(round(st["true"], 6) - st_tgt[0]) < 2e-6
                  and abs(round(st["gain"], 6) - st_tgt[1]) < 2e-6,
                  {"got": (round(st["true"], 6), round(st["gain"], 6)),
                   "target": st_tgt})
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

    # 6b. Marginal-utility binary pilot: corrected BGE/Qwen separation and CI.
    marginal_path = ANALYSIS / "marginal_utility_pilot_20261215.json"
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
            audit = d[ds].get("report_audit")
            check(f"marginal-utility reranker audit {ds}",
                  audit is not None and audit["identical_rows"] == 0, audit)
        s = d["fiqa"]["summaries"]
        check("marginal-utility BGE/Qwen scores are distinct",
              abs(s["sequential_e5_bge"] - s["sequential_e5_qwen"]) > 1e-4,
              (s["sequential_e5_bge"], s["sequential_e5_qwen"]))
        check("marginal-utility corrected FiQA BGE baseline",
              abs(s["rrf_k40_e5_bge"] - 0.494334) < 1e-6, s["rrf_k40_e5_bge"])

    # 6c. ArguAna after removing the query's own document from all three lists.
    arguana_path = ANALYSIS / "arguana_global_selection_20261215.json"
    check("ArguAna selection artifact exists", arguana_path.exists(), str(arguana_path))
    if arguana_path.exists():
        a = load(arguana_path)
        check("ArguAna dataset", a["dataset"] == "arguana", a["dataset"])
        check("ArguAna queries", a["queries"] == 1406, a["queries"])
        check("ArguAna budgets", a["budgets"] == [10, 15, 20, 25, 30, 40, 50, 100],
              a["budgets"])
        targets = {
            "rrf_k25": 0.68048943903671,
            "sequential_k25": 0.6951574203331342,
            "k100_e5": 0.6851988700095101,
            "k100_support20": 0.68972077658995,
            "k100_support10": 0.690821692614643,
        }
        for name, target in targets.items():
            check(f"ArguAna target {name}", abs(a["means"][name] - target) < 1e-12,
                  (a["means"][name], target))
        c = a["comparisons"]["rrf_k25_vs_k100_e5"]
        check("ArguAna K25 vs K100+E5 difference",
              abs(c["mean"] - (a["means"]["rrf_k25"] - a["means"]["k100_e5"])) < 1e-12,
              c["mean"])
        check("ArguAna K25 vs K100+E5 unresolved", c["ci95"][0] < 0 < c["ci95"][1], c)
        cs = a["comparisons"]["rrf_k25_vs_sequential_k25"]
        check("ArguAna K25 below sequential is resolved",
              cs["mean"] < 0 and cs["ci95"][1] < 0, cs)
        check("ArguAna selection head+tail",
              abs(a["selection"]["rrf_top25_mean_head"] +
                  a["selection"]["rrf_top25_mean_tail"] - 25.0) < 1e-9,
              a["selection"])
        rows_path = ANALYSIS / "arguana_global_selection_rows_20261215.json.gz"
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

    # 6d. Calibration methods on the frozen K25 candidate set (with true cost).
    cal_path = ANALYSIS / "selection_calibration_20261215.json"
    check("calibration artifact exists", cal_path.exists(), str(cal_path))
    if cal_path.exists():
        cal = load(cal_path)["summary"]
        check("calibration methods", cal["methods"] == ["pool_z", "head_z", "dense100", "robust_z", "rank_fusion", "learned"],
              cal["methods"])
        table = {
            "fiqa|bge|k25|pool_z": 0.497397,
            "fiqa|qwen|k25|pool_z": 0.495120,
            "nfcorpus|bge|k25|pool_z": 0.401021,
            "nfcorpus|qwen|k25|pool_z": 0.409225,
            "scifact|bge|k25|pool_z": 0.775105,
            "scifact|qwen|k25|pool_z": 0.777077,
            "fiqa|bge|k25|head_z": 0.492793,
            "fiqa|bge|k25|learned": 0.493082,
            "scifact|qwen|k25|head_z": 0.773879,
            "scifact|qwen|k25|dense100": 0.773652,
            "nfcorpus|qwen|k25|learned": 0.411470,
        }
        for name, target in table.items():
            check(f"calibration target {name}", abs(cal["means"][name] - target) < 1e-6,
                  (cal["means"].get(name), target))
        for name, entry in cal["comparisons_vs_pool_z"].items():
            check(f"calibration CI order {name}",
                  entry["ci95"][0] <= entry["mean"] <= entry["ci95"][1], entry)
        diff = cal["means"]["fiqa|bge|k25|head_z"] - cal["means"]["fiqa|bge|k25|pool_z"]
        check("calibration difference identity",
              abs(diff - cal["comparisons_vs_pool_z"]["fiqa|bge|k25|head_z"]["mean"]) < 1e-9,
              diff)
        check("calibration Head Z records real rerank cost",
              abs(cal["mean_rerank_cost"]["fiqa|bge|k25|head_z"] - 38.06172839506173) < 1e-6,
              cal["mean_rerank_cost"].get("fiqa|bge|k25|head_z"))
        check("calibration Pool Z cost is K25",
              cal["mean_rerank_cost"]["fiqa|bge|k25|pool_z"] == 25.0)
        audit = cal.get("report_audit", {})
        check("calibration owner audit exists",
              all(k in audit for k in ("fiqa", "nfcorpus", "scifact")), list(audit))
        check("calibration owner audit has no identical rows",
              all(audit[k]["identical_rows"] == 0 for k in audit), audit)

    # 6e. Dynamic-budget and direct-triage negatives.
    dyn_path = ANALYSIS / "dynamic_budget_20261214.json"
    check("dynamic-budget artifact exists", dyn_path.exists(), str(dyn_path))
    if dyn_path.exists():
        dyn = load(dyn_path)
        check("dynamic-budget budgets", dyn["budgets"] == [25, 40, 100], dyn["budgets"])
        s = dyn["summaries"]["fiqa|bge|lambda=0.005"]
        check("dynamic-budget mean budget above K25", s["mean_budget"] > 25, s["mean_budget"])
        check("dynamic-budget finite", np.isfinite(s["mean_ndcg"]))
        check("dynamic-budget oracle present", "oracle_ndcg" in s and s["oracle_ndcg"] > s["mean_ndcg"] - 1e-9)
    tri_path = ANALYSIS / "direct_triage_20261215.json"
    check("direct-triage artifact exists", tri_path.exists(), str(tri_path))
    if tri_path.exists():
        tri = load(tri_path)
        check("direct-triage policies", tri["policies"] == ["retain_high", "filter_bottom"], tri["policies"])
        check("direct-triage r values", tri["r_values"] == [0, 5, 10, 15, 20], tri["r_values"])
        s10 = tri["summaries"]["fiqa|bge|retain_high|r=10"]
        s20 = tri["summaries"]["fiqa|bge|filter_bottom|r=20"]
        check("direct-triage reranked at r10", abs(s10["mean_reranked"] - 15.0) < 1e-9, s10["mean_reranked"])
        check("direct-triage reranked at r20", abs(s20["mean_reranked"] - 5.0) < 1e-9, s20["mean_reranked"])
        check("direct-triage FiQA BGE retain r10 corrected value",
              abs(s10["mean_ndcg"] - 0.481437) < 1e-6, s10["mean_ndcg"])
        check("direct-triage report audit",
              tri.get("report_audit") and tri["report_audit"]["fiqa"]["identical_rows"] == 0)
        check("direct-triage causal test artifact exists",
              (ROOT / "scripts" / "test_unscored_invariance.py").exists())

    # 6f. Set-level marginal-utility learner and relevance learner.
    learned_path = ANALYSIS / "learned_set_selector_20261215.json"
    check("learned set-selector artifact exists", learned_path.exists(), str(learned_path))
    if learned_path.exists():
        learned = load(learned_path)
        for key in ("protocol", "features", "label_variants", "exchange_grid", "summaries",
                    "comparisons_vs_rrf", "reranker_audit"):
            check(f"learned selector key {key}", key in learned)
        c = learned["comparisons_vs_rrf"]
        check("learned relevance FiQA negative",
              c["fiqa|bge|relevance|k25"]["mean"] < 0 and c["fiqa|bge|relevance|k25"]["ci95"][1] < 0,
              c["fiqa|bge|relevance|k25"])
        check("learned utility FiQA is not resolved positive",
              c["fiqa|bge|utility|k25"]["mean"] < 0.003, c["fiqa|bge|utility|k25"])
        check("learned exchange grid is full 25x75",
              learned["exchange_grid"] == {"inside": 25, "outside": 75,
                                            "pairs_per_query_per_reranker": 1875},
              learned["exchange_grid"])
        check("learned utility label sign corrected",
              learned.get("utility_label_sign") == "inside=-mean(delta); outside=mean(delta)",
              learned.get("utility_label_sign"))
        for name, entry in c.items():
            check(f"learned selector CI order {name}",
                  entry["ci95"][0] <= entry["mean"] <= entry["ci95"][1], entry)

    # 6f-2. Protected-head grid, global K25 decomposition, local exchange,
    # adaptive-head regret, and independent reranker identity audit.
    protected_path = ANALYSIS / "protected_head_selection_20261215.json"
    check("protected-head artifact exists", protected_path.exists(), str(protected_path))
    if protected_path.exists():
        p = load(protected_path)
        expected = {
            "fiqa|bge": 0.493616, "fiqa|qwen": 0.491357,
            "nfcorpus|bge": 0.400460, "nfcorpus|qwen": 0.408047,
            "scifact|bge": 0.776721, "scifact|qwen": 0.778162,
            "scidocs|bge": 0.228101, "arguana|bge": 0.688699,
        }
        for key, target in expected.items():
            cell = p["key_protected_h10_k25"].get(key)
            check(f"protected H10 K25 target {key}",
                  cell is not None and abs(cell["means"]["protected_h10_k25"] - target) < 1e-6,
                  None if cell is None else cell["means"]["protected_h10_k25"])
        check("protected grid covers K/H grid",
              p["hs"] == [0, 5, 10, 15, 20, 25] and p["ks"] == [15, 20, 25, 30, 40],
              (p["hs"], p["ks"]))
        fiqa = p["key_protected_h10_k25"]["fiqa|bge"]["comparisons"]
        check("protected FiQA beats sequential resolved",
              fiqa["protected_vs_sequential_k25"]["mean"] > 0
              and fiqa["protected_vs_sequential_k25"]["ci95"][0] > 0, fiqa)
        check("protected FiQA below RRF resolved",
              fiqa["protected_vs_rrf_k25"]["mean"] < 0
              and fiqa["protected_vs_rrf_k25"]["ci95"][1] < 0, fiqa)

    decomp_path = ANALYSIS / "global_k25_decomposition_20261215.json"
    check("global K25 decomposition artifact exists", decomp_path.exists(), str(decomp_path))
    if decomp_path.exists():
        d = load(decomp_path)
        targets = {
            "fiqa|bge": (0.005957, 0.003478),
            "fiqa|qwen": (0.007670, 0.003674),
            "nfcorpus|bge": (0.003505, -0.001907),
            "nfcorpus|qwen": (0.002451, 0.002419),
            "scifact|bge": (-0.001825, 0.002165),
            "scifact|qwen": (-0.001231, 0.002485),
        }
        for key, (cand, scale) in targets.items():
            s = d["summaries"][key]
            check(f"K25 decomposition target {key}",
                  abs(s["candidate"] - cand) < 2e-6 and abs(s["scale"] - scale) < 2e-6,
                  (s["candidate"], s["scale"]))
            check(f"K25 decomposition identity {key}",
                  s["max_abs_identity_error"] < 1e-12, s["max_abs_identity_error"])

    local_path = ANALYSIS / "local_exchange_selector_20261215.json"
    check("local-exchange artifact exists", local_path.exists(), str(local_path))
    if local_path.exists():
        x = load(local_path)
        check("local-exchange max steps", x["steps"] == [3, 5], x["steps"])
        check("local-exchange outside pool", x["outside_r"] == 20, x["outside_r"])
        fiqa = x["summary"]["fiqa|bge|B5|tau0.0"]
        check("local-exchange FiQA below RRF",
              fiqa["mean_local"] < fiqa["mean_rrf_k25"], fiqa)
        sci = x["summary"]["scifact|qwen|B5|tau0.0"]
        check("local-exchange SciFact Qwen point estimate above RRF",
              abs(sci["mean_local"] - 0.7812369855245229) < 1e-6, sci)
        check("local-exchange report audit",
              x.get("report_audit") and x["report_audit"]["fiqa"]["identical_rows"] == 0)

    regret_path = ANALYSIS / "selection_regret_analysis_20261215.json"
    check("adaptive-head regret artifact exists", regret_path.exists(), str(regret_path))
    if regret_path.exists():
        g = load(regret_path)
        check("adaptive-head H grid", g["H_grid"] == [0, 5, 10, 15, 20, 25], g["H_grid"])
        check("adaptive-head FiQA point estimate below RRF",
              g["summaries"]["fiqa|bge"]["adaptive"]
              < g["summaries"]["fiqa|bge"]["fixed_h0_rrf_k25"])
        check("adaptive-head oracle headroom present",
              g["summaries"]["fiqa|bge"]["oracle_h_k25"]
              >= g["summaries"]["fiqa|bge"]["adaptive"])
        audit = g.get("report_audit", {})
        check("adaptive-head owner audit no identical rows",
              all(audit[k]["identical_rows"] == 0 for k in audit), audit)

    audit_path = ANALYSIS / "reranker_identity_audit_20261215.json"
    check("reranker identity audit exists", audit_path.exists(), str(audit_path))
    if audit_path.exists():
        ia = load(audit_path)
        check("reranker identity audit covers three datasets",
              set(ia["datasets"]) == {"fiqa", "nfcorpus", "scifact"},
              list(ia["datasets"]))
        check("reranker identity audit no identical rows",
              all(ia["datasets"][ds]["identical_rows"] == 0 for ds in ia["datasets"]))

    # 6g. TREC-COVID restricted BM25-pool probe and SciFact component timing.
    trec_meta_path = ANALYSIS / "trec_covid_pool_probe_summary_20261214.json"
    trec_path = ANALYSIS / "trec_covid_pool_probe_20261214.json"
    check("TREC probe summary exists", trec_meta_path.exists(), str(trec_meta_path))
    check("TREC probe artifact exists", trec_path.exists(), str(trec_path))
    if trec_meta_path.exists() and trec_path.exists():
        meta = load(trec_meta_path)
        check("TREC probe restricted protocol", "BM25 top-100" in meta["protocol"], meta["protocol"])
        check("TREC probe queries", meta["queries"] == 50, meta["queries"])
        check("TREC probe union", meta["pool_union"] == 4370, meta["pool_union"])
        check("TREC probe pairs", meta["bge_pairs"] == 5000 and meta["qwen_pairs"] == 5000,
              (meta["bge_pairs"], meta["qwen_pairs"]))
        trec = load(trec_path)
        check("TREC selector protocol", "restricted" in trec["summary"]["candidate_pool"],
              trec["summary"]["candidate_pool"])
        check("TREC query count", trec["summary"]["queries"] == 50, trec["summary"]["queries"])
        for model, target in (("bge", 0.8055843516322346), ("qwen", 0.8014631819736237)):
            got = trec["rerankers"][model]["rrf_k25"]
            check(f"TREC K25 target {model}", abs(got - target) < 1e-9, (got, target))
        for model, target in (("bge", 0.0012970597663623685), ("qwen", 0.0016686939274590572)):
            comp = trec["rerankers"][model]["comparisons"]["rrf_k25_vs_k100_e5"]
            check(f"TREC K25 vs K100+E5 {model}", abs(comp["mean"] - target) < 1e-9, comp)
            check(f"TREC K25 vs K100+E5 CI {model}", comp["ci95"][0] < 0 < comp["ci95"][1], comp)
        check("TREC support20 artifact",
              abs(trec["rerankers"]["bge"]["k100_support20"] - 0.7996798252698357) < 1e-9)
        check("TREC selected tail", abs(trec["rerankers"]["bge"]["mean_tail"] - 4.1) < 1e-9)

    # 6g-2. Touché-2020 restricted BM25-pool probe.
    touche_meta_path = ANALYSIS / "touche2020_pool_probe_summary_20261214.json"
    touche_path = ANALYSIS / "touche2020_pool_probe_20261214.json"
    check("Touche probe summary exists", touche_meta_path.exists(), str(touche_meta_path))
    check("Touche probe artifact exists", touche_path.exists(), str(touche_path))
    if touche_meta_path.exists() and touche_path.exists():
        meta = load(touche_meta_path)
        check("Touche probe restricted protocol", "BM25 top-100" in meta["protocol"], meta["protocol"])
        check("Touche probe queries", meta["queries"] == 49, meta["queries"])
        check("Touche probe union", meta["pool_union"] == 4845, meta["pool_union"])
        check("Touche probe pairs", meta["bge_pairs"] == 4900 and meta["qwen_pairs"] == 4900,
              (meta["bge_pairs"], meta["qwen_pairs"]))
        touche = load(touche_path)
        check("Touche selector protocol", "restricted" in touche["summary"]["candidate_pool"],
              touche["summary"]["candidate_pool"])
        check("Touche query count", touche["summary"]["queries"] == 49, touche["summary"]["queries"])
        for model, target in (("bge", 0.32884656135528484), ("qwen", 0.3181749713086679)):
            got = touche["rerankers"][model]["rrf_k25"]
            check(f"Touche K25 target {model}", abs(got - target) < 1e-9, (got, target))
        bge = touche["rerankers"]["bge"]
        qwen = touche["rerankers"]["qwen"]
        check("Touche support20 BGE target",
              abs(bge["k100_support20"] - 0.37078753096054295) < 1e-9)
        qcomp = qwen["comparisons"]["rrf_k25_vs_k100_e5"]
        check("Touche Qwen K25 vs K100+E5 target",
              abs(qcomp["mean"] - 0.017221261042181073) < 1e-9, qcomp)
        check("Touche Qwen K25 vs K100+E5 resolved positive", qcomp["ci95"][0] > 0, qcomp)
        rrf_comp = qwen["comparisons"]["rrf_k25_vs_k100_rrf_only"]
        check("Touche Qwen K25 below RRF-only",
              rrf_comp["mean"] < -0.07 and rrf_comp["ci95"][1] < 0, rrf_comp)
        check("Touche selected tail", abs(qwen["mean_tail"] - 3.816326530612245) < 1e-9)

    bench_path = ANALYSIS / "end_to_end_scifact_20261214.json"
    check("SciFact component timing artifact exists", bench_path.exists(), str(bench_path))
    if bench_path.exists():
        bench = load(bench_path)
        check("SciFact timing corpus/queries", bench["corpus"] == 5183 and bench["queries"] == 20,
              (bench["corpus"], bench["queries"]))
        for stage in ("bm25", "mxbai", "e5", "selection", "rerank_bge", "rerank_qwen"):
            check(f"SciFact timing stage {stage}", stage in bench["stages"])
        comp = bench["composed_stage_sum_ms"]
        check("SciFact timing composed K25 < K100 BGE",
              comp["bge_k25_mean_ms"] < comp["bge_k100_mean_ms"], comp)
        check("SciFact timing composed K25 < K100 Qwen",
              comp["qwen_k25_mean_ms"] < comp["qwen_k100_mean_ms"], comp)
        check("SciFact timing Qwen peak", bench["stages"]["rerank_qwen"]["peak_mib"] > 2000,
              bench["stages"]["rerank_qwen"]["peak_mib"])
        check("SciFact timing token reduction",
              bench["stages"]["rerank_bge"]["tokens_k25"] < bench["stages"]["rerank_bge"]["tokens_k100"])
        check("SciFact timing storage", bench["storage"]["dense_index_note"].startswith("dense embeddings"),
              bench["storage"]["dense_index_note"])
        check("SciFact timing CPU concurrency",
              bench["stages"]["bm25"]["concurrency"]["1"]["throughput_qps"] > 0)

    report_path = ROOT / "docs" / "DEPTH_CALIBRATION_EXTERNAL_20261213.md"
    report_text = report_path.read_text(encoding="utf-8")
    for phrase in ("4.16 Calibration", "4.18 Corrected labels", "Pool Z",
                   "dynamic_budget", "direct_triage", "selection_calibration",
                   "learned_set_selector_20261215", "marginal_utility_pilot_20261215",
                   "protected_head_selection_20261215",
                   "global_k25_decomposition_20261215",
                   "selection_regret_analysis_20261215",
                   "local_exchange_selector_20261215",
                   "reranker_identity_audit_20261215",
                   "selection_permutation_{fiqa,nfcorpus,scifact}_20261215",
                   "4.17 Real component timing", "trec_covid_pool_probe",
                   "touche2020_pool_probe", "Touché-2020 restricted",
                   "end_to_end_scifact_20261214.json", "restricted BM25-pool",
                   "4.19 Utility-aware candidate selection",
                   "two_stage_selection_20261215", "two_stage_decomposition_20261215",
                   "two_stage_axes_20261215", "shared_ranking_causes_20261215",
                   "unjudged_doc_audit_20261215", "oracle_reference_20261215",
                   "utility_hypotheses_20261215", "two_round_budget_20261215",
                   "utility_aware_methods_20261215",
                   "4.20 External validation on Quora, NQ, DBPedia-Entity, and Climate-FEVER", "4.21 Budgeted system benchmark",
                   "quora_restricted_selection_20261215", "quora_pool_probe_summary_20261215",
                   "nq_restricted_selection_20261215", "nq_pool_probe_summary_20261215",
                   "dbpedia_restricted_selection_20261215", "dbpedia_pool_probe_summary_20261215",
                   "climate_restricted_selection_20261215", "climate_pool_probe_summary_20261215", "300 checks",
                   "budgeted_system_benchmark_scifact_20261215",
                   "test_external_and_system.py",
                   "4.22 Blinded audit package", "4.23 Budget robustness",
                   "budget_sweep_20261215", "test_budget_sweep.py", "1,038 checks",
                   "blind_audit_package_20261215",
                   "blind_audit_sheets_20261215.zip", "test_blind_audit_package.py",
                   "4.24 Truncated multi-retriever ranks", "truncation_mechanism_20261216",
                   "mechanism_experiments_20261216", "stage1_width_controls_20261216",
                   "m2_protocol_controls_20261216", "cqadupstack_prepare_manifest_20261216",
                   "test_truncation_mechanism.py", "test_mechanism_experiments.py",
                   "test_stage1_width_controls.py", "test_m2_protocol_controls.py",
                   "test_cqadupstack_prepare.py", "106 checks", "81 checks", "278 checks",
                   "457,199", "third_phase_signatures_20261216", "test_third_phase_signatures.py",
                   "249 checks"):
        check(f"report includes {phrase}", phrase in report_text)

    # 7. No stale FiQA value / old oracle name in the report.
    report = (ROOT / "docs" / "DEPTH_CALIBRATION_EXTERNAL_20261213.md").read_text(encoding="utf-8")
    check("stale FiQA -0.01568 removed", "−.01568" not in report and "-0.01568" not in report
          and "−0.01568" not in report)
    check("correct FiQA -0.01496 present", "−.01496" in report or "-0.01496" in report)
    check("greedy oracle named in report", "Greedy Oracle" in report or "greedy_oracle" in report)
    check("standard RRF described in report", "标准" in report or "standard truncated" in report)
    check("marginal-utility pilot reported", "marginal-utility" in report.lower())
    check("marginal-utility artifact listed", "marginal_utility_pilot_20261215.json" in report)
    check("old ArguAna value is not in a current table",
          "| **.471528** | **.479527** |" not in report)
    check("corrected ArguAna value present", ".680489" in report)
    paper_text = (ROOT / "docs" / "PAPER_DRAFT_DEPTH_20261213.md").read_text(encoding="utf-8")
    check("paper old ArguAna claim removed",
          "the same frozen K25 selector scores .4715, below sequential" not in paper_text)
    check("paper corrected ArguAna value present", ".680489" in paper_text)
    check("paper corrected exchange labels reported", "25×75" in paper_text)
    check("paper protected-head result reported", "protected-head" in paper_text)
    check("paper Quora restricted row reported", "BEIR Quora (restricted probe)" in paper_text)
    check("paper external/benchmark paragraph reported", "External checks and expanded budgeted benchmark" in paper_text)
    check("paper NQ restricted row reported", "BEIR NQ (restricted probe)" in paper_text)
    check("paper DBPedia restricted row reported", "BEIR DBPedia-Entity (restricted probe)" in paper_text)
    check("paper Climate-FEVER restricted row reported", "BEIR Climate-FEVER (restricted probe)" in paper_text)
    check("paper CQADupStack prepared but unscored stated",
          "CQADupStack was prepared" in paper_text and "no CQADupStack scores were computed" in paper_text)
    check("paper human audit limitation stated", "23-pair unjudged-competitor audit" in paper_text)
    check("paper blind audit package status stated", "blinded audit package of 189 disputed" in paper_text and "**not completed**" in paper_text)
    check("paper budget robustness stated", "Budget robustness (K=10/20/25/40)" in paper_text and "1,038-check multi-budget" in paper_text)
    check("SciDocs frozen K25 negative result reported",
          "SciDocs" in report and "−.002716" in report)
    check("SciDocs frozen K25 script/artifact named",
          "scidocs_global_selection" in report)
    check("three-way K100 support baseline reported",
          "support20" in report and "three_way_k100" in report)

    # 8. Second-phase two-stage, oracle, and utility-aware artifacts.
    expected_artifacts = [
        "two_stage_selection_20261215.json.gz",
        "two_stage_decomposition_20261215.json.gz",
        "two_stage_axes_20261215.json.gz",
        "shared_ranking_causes_20261215.json.gz",
        "unjudged_doc_audit_20261215.json.gz",
        "oracle_reference_20261215.json.gz",
        "utility_hypotheses_20261215.json.gz",
        "two_round_budget_20261215.json.gz",
        "utility_aware_methods_20261215.json.gz",
        "quora_restricted_selection_20261215.json.gz",
        "quora_pool_probe_summary_20261215.json",
        "nq_restricted_selection_20261215.json.gz",
        "nq_pool_probe_summary_20261215.json",
        "dbpedia_restricted_selection_20261215.json.gz",
        "dbpedia_pool_probe_summary_20261215.json",
        "climate_restricted_selection_20261215.json.gz",
        "climate_pool_probe_summary_20261215.json",
        "budgeted_system_benchmark_scifact_20261215.json",
        "blind_audit_package_20261215.json.gz",
        "blind_audit_sheets_20261215.zip",
        "budget_sweep_20261215.json.gz",
        "truncation_mechanism_20261216.json.gz",
        "mechanism_experiments_20261216.json.gz",
        "stage1_width_controls_20261216.json.gz",
        "m2_protocol_controls_20261216.json.gz",
        "cqadupstack_prepare_manifest_20261216.json",
        "third_phase_signatures_20261216.json",
        "test_third_phase_signatures_20261216.json",
    ]
    for name in expected_artifacts:
        path = ANALYSIS / name
        check(f"second-phase artifact exists: {name}", path.exists(), str(path))
    with gzip.open(ANALYSIS / "two_stage_selection_20261215.json.gz", "rt", encoding="utf-8") as f:
        sel = json.load(f)
    macro = sel.get("reranker_average", {}).get("macro", {})
    check("two-stage macro baseline", abs(macro.get("baseline_ndcg", 0.0) - 0.5556002867250477) < 1e-12, macro)
    check("two-stage macro result", abs(macro.get("two_stage_ndcg", 0.0) - 0.5579796704624497) < 1e-12, macro)
    with gzip.open(ANALYSIS / "utility_aware_methods_20261215.json.gz", "rt", encoding="utf-8") as f:
        util = json.load(f)
    umacro = util["macro"]
    check("utility V1 macro", abs(umacro["v1_per_doc_utility"] - 0.5499941528713568) < 1e-12, umacro["v1_per_doc_utility"])
    check("utility V2 macro", abs(umacro["v2_decomposed_local_exchange"] - 0.5584987954946677) < 1e-12, umacro["v2_decomposed_local_exchange"])
    check("utility V3 macro", abs(umacro["v3_with_ce"] - 0.5572246542052374) < 1e-12, umacro["v3_with_ce"])
    check("utility V3 oracle macro", abs(umacro["v3_greedy_oracle"] - 0.5690301947459862) < 1e-12, umacro["v3_greedy_oracle"])
    check("utility V3 baseline alignment", abs(umacro["_v3check_two_stage"] - 0.5579796704624497) < 1e-12, umacro["_v3check_two_stage"])
    check("utility V4 skipped", util.get("v4_decision", {}).get("status") == "skipped", util.get("v4_decision"))
    v2 = util["comparisons"].get("v2_decomposed_local_exchange_minus_policy_two_stage_k15")
    check("utility V2 comparison exists", isinstance(v2, dict), v2)
    if isinstance(v2, dict):
        check("utility V2 vs two-stage unresolved", v2.get("bootstrap", {}).get("ci95", [0, 0])[0] < 0 < v2.get("bootstrap", {}).get("ci95", [0, 0])[1], v2)
    with gzip.open(ANALYSIS / "utility_hypotheses_20261215.json.gz", "rt", encoding="utf-8") as f:
        hyp = json.load(f)
    check("utility exchange identity closes", hyp.get("identity", {}).get("max_abs_error", 1.0) < 1e-12, hyp.get("identity"))
    with gzip.open(ANALYSIS / "budget_sweep_20261215.json.gz", "rt", encoding="utf-8") as f:
        bsw = json.load(f)
    check("budget sweep five budgets", sorted(bsw["protocol"]["budgets"]) == [10, 15, 20, 25, 40], bsw.get("protocol"))
    check("budget sweep K10 two-stage", abs(bsw["by_budget"]["10"]["aggregate"]["macro"]["policy_two_stage_k15"] - 0.555073) < 5e-7)
    check("budget sweep K40 two-stage", abs(bsw["by_budget"]["40"]["aggregate"]["macro"]["policy_two_stage_k15"] - 0.558096) < 5e-7)
    check("budget sweep K25 stage width", bsw["by_budget"]["25"]["stage1_k"] == 25)
    with gzip.open(ANALYSIS / "truncation_mechanism_20261216.json.gz", "rt", encoding="utf-8") as f:
        tm = json.load(f)
    check("F4 BM25 single swap macro", abs(tm["F4_bm25_single_swap"]["macro"]["bm25_top"]["macro"] + 0.5556002867250477 - 0.5601171037820484) < 1e-12)
    check("F5 boundary direct macro", abs(tm["F5_missing_rank_intervention"]["macro"]["boundary"]["macro"]["direct"] - 0.558150571967356) < 1e-12)
    check("F6 external two-stage vs three-way negative",
          tm["F6_external_three_way_comparator"]["comparisons"]["two_stage_vs_three_way_same_information"]["ci95"][1] < 0)
    with gzip.open(ANALYSIS / "mechanism_experiments_20261216.json.gz", "rt", encoding="utf-8") as f:
        me = json.load(f)
    check("M1 boundary L100 macro",
          abs(me["M1_visible_depth"]["by_dataset_reranker"]["bm25"]["100"]["boundary"]["direct"]["macro"] - 0.558150571967356) < 1e-12)
    check("M3 one BM25 replacement macro",
          abs(me["M3_swap_counts"]["macro_table"]["1"]["bm25_top"] - 0.5601171037820484) < 1e-12)
    check("M4 unique diagnostics", me["M4_bm25_swap_diagnostics"]["unique_total"]["j_e5_missing"] == 655
          and me["M4_bm25_swap_diagnostics"]["unique_total"]["removed_doc_top10"] == 326)
    with gzip.open(ANALYSIS / "stage1_width_controls_20261216.json.gz", "rt", encoding="utf-8") as f:
        wc = json.load(f)
    check("P1 K15 current width macro", abs(wc["by_budget"]["15"]["metric_macro"]["current"]["macro"] - 0.5579796704624497) < 1e-12)
    check("P1 K25 current is direct", wc["by_budget"]["25"]["degenerate_current"] is True
          and abs(wc["by_budget"]["25"]["metric_macro"]["current"]["macro"] - wc["by_budget"]["25"]["metric_macro"]["direct_three_way_k"]["macro"]) < 1e-12)
    with gzip.open(ANALYSIS / "m2_protocol_controls_20261216.json.gz", "rt", encoding="utf-8") as f:
        m2 = json.load(f)
    check("M2 A two-stage macro", abs(m2["macro"]["A"]["two_stage_k15"]["macro"] - 0.5579796704624497) < 1e-12)
    # Historical protocol artifact. Validate arithmetic without fixing the direction of an effect.
    check("M2 archived B-A two-stage arithmetic",
          abs(m2["comparisons"]["two_stage_k15::B-A"]["mean"] -
              (m2["macro"]["B"]["two_stage_k15"]["macro"] -
               m2["macro"]["A"]["two_stage_k15"]["macro"])) < 1e-12)
    cq = json.loads((ANALYSIS / "cqadupstack_prepare_manifest_20261216.json").read_text(encoding="utf-8"))
    check("M2/CQADupStack artifacts present", cq.get("totals", {}).get("docs") == 457199
          and cq.get("totals", {}).get("queries") == 13145, cq.get("totals"))
    with gzip.open(ANALYSIS / "unjudged_doc_audit_20261215.json.gz", "rt", encoding="utf-8") as f:
        aud = json.load(f)
    check("unjudged audit provisional", "provisional" in json.dumps(aud.get("protocol", {})).lower() or "provisional" in json.dumps(aud.get("summary", {})).lower(), aud.get("summary"))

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
