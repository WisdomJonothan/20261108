#!/usr/bin/env python3
"""Checks for the restricted Quora/NQ/DBPedia-Entity/Climate-FEVER probes and the expanded SciFact system benchmark.

Artifact value checks are historical snapshot regression checks; structural checks
(interval ordering, positivity, token/pair products) are the algorithm/correctness
checks and do not require a future rerun to reproduce old CIs or hardware speeds.
"""
from __future__ import annotations

import gzip
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ANALYSIS = ROOT / "results" / "analysis"
checks, failures = [], []


def check(name, condition, detail=None):
    checks.append({"name": name, "passed": bool(condition)})
    if not condition:
        failures.append({"name": name, "detail": detail})


def close(a, b, tol=1e-9):
    return isinstance(a, (int, float)) and isinstance(b, (int, float)) and abs(a - b) <= tol


with gzip.open(ANALYSIS / "quora_restricted_selection_20261215.json.gz", "rt", encoding="utf-8") as f:
    qsel = json.load(f)
probe = json.loads((ANALYSIS / "quora_pool_probe_summary_20261215.json").read_text(encoding="utf-8"))
nqprobe = json.loads((ANALYSIS / "nq_pool_probe_summary_20261215.json").read_text(encoding="utf-8"))
with gzip.open(ANALYSIS / "nq_restricted_selection_20261215.json.gz", "rt", encoding="utf-8") as f:
    nqsel = json.load(f)
dbprobe = json.loads((ANALYSIS / "dbpedia_pool_probe_summary_20261215.json").read_text(encoding="utf-8"))
with gzip.open(ANALYSIS / "dbpedia_restricted_selection_20261215.json.gz", "rt", encoding="utf-8") as f:
    dbsel = json.load(f)
clprobe = json.loads((ANALYSIS / "climate_pool_probe_summary_20261215.json").read_text(encoding="utf-8"))
with gzip.open(ANALYSIS / "climate_restricted_selection_20261215.json.gz", "rt", encoding="utf-8") as f:
    clsel = json.load(f)
bench = json.loads((ANALYSIS / "budgeted_system_benchmark_scifact_20261215.json").read_text(encoding="utf-8"))

# ---- Quora restricted probe ----
check("Quora probe dataset", probe["dataset"] == "quora", probe.get("dataset"))
check("Quora probe queries", probe["queries"] == 200, probe.get("queries"))
check("Quora probe union", probe["pool_union"] == 19047, probe.get("pool_union"))
check("Quora probe restriction documented", "BM25 top-100" in probe["protocol"] and "within pool" in probe["protocol"], probe.get("protocol"))
check("Quora probe pairs", probe["bge_pairs"] == 20000 and probe["qwen_pairs"] == 20000, probe)
check("Quora probe memory recorded positive", probe["qwen_peak_mib"] > 0 and probe["peak_mib"] > 0, probe)
for key in ("mxbai_pool_encode_and_rank", "e5_pool_encode_and_rank", "bge_rerank", "qwen_rerank"):
    check(f"Quora probe timing positive: {key}", probe["timings_sec"].get(key, 0) > 0)

summary = qsel["summary"]
check("Quora selection dataset", summary["dataset"] == "quora", summary)
check("Quora selection queries", summary["queries"] == 200, summary["queries"])
check("Quora restricted protocol in selection", "BM25 top-100 pool" in summary["candidate_pool"] and "within pool" in summary["candidate_pool"], summary["candidate_pool"])
check("Quora rerankers present", sorted(qsel["rerankers"]) == ["bge", "qwen"], sorted(qsel["rerankers"]))
for rr in ("bge", "qwen"):
    recs = qsel["per_query"][rr]
    check(f"Quora per-query rows {rr}", len(recs) == 200, len(recs))
    check(f"Quora qids unique {rr}", len({r["qid"] for r in recs}) == 200)
    for method in ("two_way_rrf_k15", "two_stage_k15", "rrf_k25", "k100_e5"):
        recomputed = sum(r[method] for r in recs) / len(recs)
        check(f"Quora summary mean {rr} {method}", close(recomputed, qsel["rerankers"][rr][method], 1e-12), (recomputed, qsel["rerankers"][rr][method]))
    for cname in ("two_stage_k15_vs_two_way_rrf_k15", "two_stage_k15_vs_rrf_k25", "two_stage_k15_vs_k100_e5",
                  "two_way_rrf_k15_vs_sequential_k15"):
        comp = qsel["rerankers"][rr]["comparisons"][cname]
        a, b = cname.replace("_vs_", "|").split("|")
        recomputed = sum(r[a] - r[b] for r in recs) / len(recs)
        check(f"Quora comparison mean {rr} {cname}", close(recomputed, comp["mean"], 1e-12), (recomputed, comp["mean"]))
        check(f"Quora comparison CI ordered {rr} {cname}", comp["ci95"][0] <= comp["mean"] <= comp["ci95"][1], comp)
    main = qsel["rerankers"][rr]["comparisons"]["two_stage_k15_vs_two_way_rrf_k15"]
    check(f"Quora two-stage vs two-way interval well formed {rr}", main["ci95"][0] <= main["mean"] <= main["ci95"][1], main)

# Held-out expected point estimates (paired reranker averages are not computed here; these are per-reranker summaries).
check("Quora BGE two-stage mean", close(qsel["rerankers"]["bge"]["two_stage_k15"], 0.8090923668173879, 1e-10), qsel["rerankers"]["bge"]["two_stage_k15"])
check("Quora Qwen two-stage mean", close(qsel["rerankers"]["qwen"]["two_stage_k15"], 0.804950424, 1e-6), qsel["rerankers"]["qwen"]["two_stage_k15"])
check("Quora BGE two-way mean", close(qsel["rerankers"]["bge"]["two_way_rrf_k15"], 0.8114146173246953, 1e-10), qsel["rerankers"]["bge"]["two_way_rrf_k15"])
check("Quora BGE K100+E5 mean", close(qsel["rerankers"]["bge"]["k100_e5"], 0.8145931577876621, 1e-10), qsel["rerankers"]["bge"]["k100_e5"])

# ---- NQ restricted probe ----
check("NQ probe dataset", nqprobe["dataset"] == "nq", nqprobe.get("dataset"))
check("NQ probe queries", nqprobe["queries"] == 200, nqprobe.get("queries"))
check("NQ probe union", nqprobe["pool_union"] == 19593, nqprobe.get("pool_union"))
check("NQ probe restriction documented", "BM25 top-100" in nqprobe["protocol"] and "within pool" in nqprobe["protocol"], nqprobe.get("protocol"))
check("NQ probe pairs", nqprobe["bge_pairs"] == 20000 and nqprobe["qwen_pairs"] == 20000, nqprobe)
check("NQ probe memory recorded positive", nqprobe["qwen_peak_mib"] > 0 and nqprobe["peak_mib"] > 0, nqprobe)
for key in ("mxbai_pool_encode_and_rank", "e5_pool_encode_and_rank", "bge_rerank", "qwen_rerank"):
    check(f"NQ probe timing positive: {key}", nqprobe["timings_sec"].get(key, 0) > 0)

nqsum = nqsel["summary"]
check("NQ selection dataset", nqsum["dataset"] == "nq", nqsum)
check("NQ selection queries", nqsum["queries"] == 200, nqsum["queries"])
check("NQ restricted protocol in selection", "BM25 top-100 pool" in nqsum["candidate_pool"] and "within pool" in nqsum["candidate_pool"], nqsum["candidate_pool"])
check("NQ rerankers present", sorted(nqsel["rerankers"]) == ["bge", "qwen"], sorted(nqsel["rerankers"]))
for rr in ("bge", "qwen"):
    recs = nqsel["per_query"][rr]
    check(f"NQ per-query rows {rr}", len(recs) == 200, len(recs))
    check(f"NQ qids unique {rr}", len({r["qid"] for r in recs}) == 200)
    for method in ("two_way_rrf_k15", "two_stage_k15", "rrf_k25", "k100_e5"):
        recomputed = sum(r[method] for r in recs) / len(recs)
        check(f"NQ summary mean {rr} {method}", close(recomputed, nqsel["rerankers"][rr][method], 1e-12), (recomputed, nqsel["rerankers"][rr][method]))
    for cname in ("two_stage_k15_vs_two_way_rrf_k15", "two_stage_k15_vs_rrf_k25", "two_stage_k15_vs_k100_e5",
                  "two_way_rrf_k15_vs_sequential_k15"):
        comp = nqsel["rerankers"][rr]["comparisons"][cname]
        a, b = cname.replace("_vs_", "|").split("|")
        recomputed = sum(r[a] - r[b] for r in recs) / len(recs)
        check(f"NQ comparison mean {rr} {cname}", close(recomputed, comp["mean"], 1e-12), (recomputed, comp["mean"]))
        check(f"NQ comparison CI ordered {rr} {cname}", comp["ci95"][0] <= comp["mean"] <= comp["ci95"][1], comp)
    main = nqsel["rerankers"][rr]["comparisons"]["two_stage_k15_vs_two_way_rrf_k15"]
    check(f"NQ two-stage vs two-way interval well formed {rr}", main["ci95"][0] <= main["mean"] <= main["ci95"][1], main)

check("NQ BGE two-stage mean", close(nqsel["rerankers"]["bge"]["two_stage_k15"], 0.5879241478843508, 1e-9), nqsel["rerankers"]["bge"]["two_stage_k15"])
check("NQ Qwen two-stage mean", close(nqsel["rerankers"]["qwen"]["two_stage_k15"], 0.5195335022, 1e-6), nqsel["rerankers"]["qwen"]["two_stage_k15"])
check("NQ BGE two-way mean", close(nqsel["rerankers"]["bge"]["two_way_rrf_k15"], 0.5888349344962927, 1e-10), nqsel["rerankers"]["bge"]["two_way_rrf_k15"])
check("NQ Qwen two-way mean", close(nqsel["rerankers"]["qwen"]["two_way_rrf_k15"], 0.5188834684, 1e-6), nqsel["rerankers"]["qwen"]["two_way_rrf_k15"])
check("NQ Qwen K100+E5 mean", close(nqsel["rerankers"]["qwen"]["k100_e5"], 0.5347910988, 1e-6), nqsel["rerankers"]["qwen"]["k100_e5"])

# ---- DBPedia-Entity restricted probe ----
check("DBPedia probe dataset", dbprobe["dataset"] == "dbpedia_entity", dbprobe.get("dataset"))
check("DBPedia probe queries", dbprobe["queries"] == 200, dbprobe.get("queries"))
check("DBPedia probe union", dbprobe["pool_union"] == 18469, dbprobe.get("pool_union"))
check("DBPedia probe restriction documented", "BM25 top-100" in dbprobe["protocol"] and "within pool" in dbprobe["protocol"], dbprobe.get("protocol"))
check("DBPedia probe pairs", dbprobe["bge_pairs"] == 20000 and dbprobe["qwen_pairs"] == 20000, dbprobe)
check("DBPedia probe memory recorded positive", dbprobe["qwen_peak_mib"] > 0 and dbprobe["peak_mib"] > 0, dbprobe)
for key in ("mxbai_pool_encode_and_rank", "e5_pool_encode_and_rank", "bge_rerank", "qwen_rerank"):
    check(f"DBPedia probe timing positive: {key}", dbprobe["timings_sec"].get(key, 0) > 0)

dbsum = dbsel["summary"]
check("DBPedia selection dataset", dbsum["dataset"] == "dbpedia_entity", dbsum)
check("DBPedia selection queries", dbsum["queries"] == 200, dbsum["queries"])
check("DBPedia restricted protocol in selection", "BM25 top-100 pool" in dbsum["candidate_pool"] and "within pool" in dbsum["candidate_pool"], dbsum["candidate_pool"])
check("DBPedia rerankers present", sorted(dbsel["rerankers"]) == ["bge", "qwen"], sorted(dbsel["rerankers"]))
for rr in ("bge", "qwen"):
    recs = dbsel["per_query"][rr]
    check(f"DBPedia per-query rows {rr}", len(recs) == 200, len(recs))
    check(f"DBPedia qids unique {rr}", len({r["qid"] for r in recs}) == 200)
    for method in ("two_way_rrf_k15", "two_stage_k15", "rrf_k25", "k100_e5"):
        recomputed = sum(r[method] for r in recs) / len(recs)
        check(f"DBPedia summary mean {rr} {method}", close(recomputed, dbsel["rerankers"][rr][method], 1e-12), (recomputed, dbsel["rerankers"][rr][method]))
    for cname in ("two_stage_k15_vs_two_way_rrf_k15", "two_stage_k15_vs_rrf_k25", "two_stage_k15_vs_k100_e5",
                  "two_way_rrf_k15_vs_sequential_k15"):
        comp = dbsel["rerankers"][rr]["comparisons"][cname]
        a, b = cname.replace("_vs_", "|").split("|")
        recomputed = sum(r[a] - r[b] for r in recs) / len(recs)
        check(f"DBPedia comparison mean {rr} {cname}", close(recomputed, comp["mean"], 1e-12), (recomputed, comp["mean"]))
        check(f"DBPedia comparison CI ordered {rr} {cname}", comp["ci95"][0] <= comp["mean"] <= comp["ci95"][1], comp)
    main = dbsel["rerankers"][rr]["comparisons"]["two_stage_k15_vs_two_way_rrf_k15"]
    check(f"DBPedia two-stage vs two-way interval well formed {rr}", main["ci95"][0] <= main["mean"] <= main["ci95"][1], main)

check("DBPedia BGE two-stage mean", close(dbsel["rerankers"]["bge"]["two_stage_k15"], 0.36296289120615577, 1e-9), dbsel["rerankers"]["bge"]["two_stage_k15"])
check("DBPedia Qwen two-stage mean", close(dbsel["rerankers"]["qwen"]["two_stage_k15"], 0.35344038961713375, 1e-9), dbsel["rerankers"]["qwen"]["two_stage_k15"])
check("DBPedia BGE two-way mean", close(dbsel["rerankers"]["bge"]["two_way_rrf_k15"], 0.36293999783042497, 1e-9), dbsel["rerankers"]["bge"]["two_way_rrf_k15"])
check("DBPedia Qwen two-way mean", close(dbsel["rerankers"]["qwen"]["two_way_rrf_k15"], 0.35512502660596384, 1e-9), dbsel["rerankers"]["qwen"]["two_way_rrf_k15"])
check("DBPedia BGE K100+E5 mean", close(dbsel["rerankers"]["bge"]["k100_e5"], 0.37560345311799936, 1e-9), dbsel["rerankers"]["bge"]["k100_e5"])

# ---- Climate-FEVER restricted probe ----
check("Climate probe dataset", clprobe["dataset"] == "climate-fever", clprobe.get("dataset"))
check("Climate probe queries", clprobe["queries"] == 200, clprobe.get("queries"))
check("Climate probe union", clprobe["pool_union"] == 11498, clprobe.get("pool_union"))
check("Climate probe restriction documented", "BM25 top-100" in clprobe["protocol"] and "within pool" in clprobe["protocol"], clprobe.get("protocol"))
check("Climate probe pairs", clprobe["bge_pairs"] == 20000 and clprobe["qwen_pairs"] == 20000, clprobe)
check("Climate probe memory recorded positive", clprobe["qwen_peak_mib"] > 0 and clprobe["peak_mib"] > 0, clprobe)
for key in ("mxbai_pool_encode_and_rank", "e5_pool_encode_and_rank", "bge_rerank", "qwen_rerank"):
    check(f"Climate probe timing positive: {key}", clprobe["timings_sec"].get(key, 0) > 0)

clsum = clsel["summary"]
check("Climate selection dataset", clsum["dataset"] == "climate-fever", clsum)
check("Climate selection queries", clsum["queries"] == 200, clsum["queries"])
check("Climate restricted protocol in selection", "BM25 top-100 pool" in clsum["candidate_pool"] and "within pool" in clsum["candidate_pool"], clsum["candidate_pool"])
check("Climate rerankers present", sorted(clsel["rerankers"]) == ["bge", "qwen"], sorted(clsel["rerankers"]))
for rr in ("bge", "qwen"):
    recs = clsel["per_query"][rr]
    check(f"Climate per-query rows {rr}", len(recs) == 200, len(recs))
    check(f"Climate qids unique {rr}", len({r["qid"] for r in recs}) == 200)
    for method in ("two_way_rrf_k15", "two_stage_k15", "rrf_k25", "k100_e5"):
        recomputed = sum(r[method] for r in recs) / len(recs)
        check(f"Climate summary mean {rr} {method}", close(recomputed, clsel["rerankers"][rr][method], 1e-12), (recomputed, clsel["rerankers"][rr][method]))
    for cname in ("two_stage_k15_vs_two_way_rrf_k15", "two_stage_k15_vs_rrf_k25", "two_stage_k15_vs_k100_e5",
                  "two_way_rrf_k15_vs_sequential_k15"):
        comp = clsel["rerankers"][rr]["comparisons"][cname]
        a, b = cname.replace("_vs_", "|").split("|")
        recomputed = sum(r[a] - r[b] for r in recs) / len(recs)
        check(f"Climate comparison mean {rr} {cname}", close(recomputed, comp["mean"], 1e-12), (recomputed, comp["mean"]))
        check(f"Climate comparison CI ordered {rr} {cname}", comp["ci95"][0] <= comp["mean"] <= comp["ci95"][1], comp)
    main = clsel["rerankers"][rr]["comparisons"]["two_stage_k15_vs_two_way_rrf_k15"]
    check(f"Climate two-stage vs two-way interval well formed {rr}", main["ci95"][0] <= main["mean"] <= main["ci95"][1], main)
check("Climate BGE two-stage mean", close(clsel["rerankers"]["bge"]["two_stage_k15"], 0.29776232641692657, 1e-9), clsel["rerankers"]["bge"]["two_stage_k15"])
check("Climate Qwen two-stage mean", close(clsel["rerankers"]["qwen"]["two_stage_k15"], 0.29762061783806876, 1e-9), clsel["rerankers"]["qwen"]["two_stage_k15"])
check("Climate BGE two-way mean", close(clsel["rerankers"]["bge"]["two_way_rrf_k15"], 0.2998620821609667, 1e-9), clsel["rerankers"]["bge"]["two_way_rrf_k15"])
check("Climate Qwen two-way mean", close(clsel["rerankers"]["qwen"]["two_way_rrf_k15"], 0.30031515173573675, 1e-9), clsel["rerankers"]["qwen"]["two_way_rrf_k15"])
check("Climate BGE K100+E5 mean", close(clsel["rerankers"]["bge"]["k100_e5"], 0.2977681644821064, 1e-9), clsel["rerankers"]["bge"]["k100_e5"])
check("Climate Qwen K100+E5 mean", close(clsel["rerankers"]["qwen"]["k100_e5"], 0.30922663198547157, 1e-9), clsel["rerankers"]["qwen"]["k100_e5"])

# ---- SciFact budgeted benchmark ----
check("Benchmark dataset", bench["dataset"] == "scifact", bench.get("dataset"))
check("Benchmark query count", bench["queries"] == 20, bench.get("queries"))
check("Benchmark corpus size", bench["corpus"] == 5183, bench.get("corpus"))
check("Benchmark device", bench["device"] == "cuda:0", bench.get("device"))
check("Benchmark methods", bench["protocol"]["methods"] == ["two_way_rrf_k15", "two_stage_k15", "three_way_rrf_k25", "full_k100"], bench["protocol"])
check("Benchmark shared-server caveat", "shared GPU" in bench["protocol"]["system_note"], bench["protocol"])
check("Benchmark selection methods", set(bench["stages"]["selection"]) == {"two_way_rrf_k15", "two_stage_k15", "three_way_rrf_k25", "full_k100"}, bench["stages"]["selection"].keys())
check("Benchmark BM25 latency positive", bench["stages"]["bm25"]["query"]["mean_ms"] > 0, bench["stages"]["bm25"]["query"])
check("Benchmark mxbai query encode positive", bench["stages"]["mxbai_query_encode"]["mean_ms"] > 0, bench["stages"]["mxbai_query_encode"])
check("Benchmark mxbai retrieval positive", bench["stages"]["mxbai_retrieval"]["mean_ms"] > 0, bench["stages"]["mxbai_retrieval"])
check("Benchmark corpus encode times positive", bench["stages"]["e5_corpus_encode_sec"] > 0 and bench["stages"]["mxbai_corpus_encode_sec"] > 0, bench["stages"]["mxbai_corpus_encode_sec"])
for method in ("two_way_rrf_k15", "two_stage_k15", "three_way_rrf_k25", "full_k100"):
    sel = bench["stages"]["selection"][method]
    check(f"Benchmark selection positive {method}", sel["query"]["mean_ms"] > 0 and sel["query"]["p95_ms"] > 0, sel)
    for workers in ("1", "2", "4"):
        check(f"Benchmark selection concurrency {method} {workers}", sel["concurrency"][workers]["throughput_qps"] > 0, sel["concurrency"][workers])
check("Benchmark selection order", bench["stages"]["selection"]["full_k100"]["query"]["mean_ms"] < bench["stages"]["selection"]["two_stage_k15"]["query"]["mean_ms"])

expected_budget = {"two_way_rrf_k15": 15, "two_stage_k15": 15, "three_way_rrf_k25": 25, "full_k100": 100}
for rr in ("bge", "qwen"):
    block = bench["rerankers"][rr]
    peak = block["peak_mib"]
    check(f"Benchmark peak {rr} recorded positive", peak > 0, peak)
    check(f"Benchmark two-round entry {rr}", "two_round_split_of_two_stage_k15" in block and block["two_round_split_of_two_stage_k15"]["pairs"] == 300, block.get("two_round_split_of_two_stage_k15"))
    for method, budget in expected_budget.items():
        row = block[method]
        check(f"Benchmark pairs {rr} {method}", row["pairs"] == budget * 20, row.get("pairs"))
        check(f"Benchmark tokens positive {rr} {method}", row["tokens"] > 0, row.get("tokens"))
        check(f"Benchmark latency {rr} {method}", row["rerank_latency"]["mean_ms"] > 0 and row["rerank_latency"]["p95_ms"] >= row["rerank_latency"]["p50_ms"], row["rerank_latency"])
        check(f"Benchmark metrics range {rr} {method}", 0 <= row["ndcg10"] <= 1 and 0 <= row["recall10"] <= 1 and row["qps"] > 0, row)
check("Benchmark BGE two-stage tokens", bench["rerankers"]["bge"]["two_stage_k15"]["tokens"] == 121388)
check("Benchmark Qwen two-stage tokens", bench["rerankers"]["qwen"]["two_stage_k15"]["tokens"] == 137773)
check("Benchmark BGE K100 tokens", bench["rerankers"]["bge"]["full_k100"]["tokens"] == 777949)
check("Benchmark Qwen K100 tokens", bench["rerankers"]["qwen"]["full_k100"]["tokens"] == 855495)
check("Benchmark BGE two-way ndcg", close(bench["rerankers"]["bge"]["two_way_rrf_k15"]["ndcg10"], 0.879782, 1e-5), bench["rerankers"]["bge"]["two_way_rrf_k15"]["ndcg10"])
check("Benchmark BGE two-stage ndcg", close(bench["rerankers"]["bge"]["two_stage_k15"]["ndcg10"], 0.865329, 1e-5), bench["rerankers"]["bge"]["two_stage_k15"]["ndcg10"])
check("Benchmark Qwen two-way ndcg", close(bench["rerankers"]["qwen"]["two_way_rrf_k15"]["ndcg10"], 0.842556, 1e-5), bench["rerankers"]["qwen"]["two_way_rrf_k15"]["ndcg10"])
check("Benchmark Qwen two-stage ndcg", close(bench["rerankers"]["qwen"]["two_stage_k15"]["ndcg10"], 0.841662, 1e-5), bench["rerankers"]["qwen"]["two_stage_k15"]["ndcg10"])
check("Benchmark BGE two-round pair count", bench["rerankers"]["bge"]["two_round_split_of_two_stage_k15"]["pairs"] == 300)
check("Benchmark Qwen two-round latency", bench["rerankers"]["qwen"]["two_round_split_of_two_stage_k15"]["rerank_latency"]["mean_ms"] > 0)

# ---- Report / paper statements and scripts ----
report = (ROOT / "docs" / "DEPTH_CALIBRATION_EXTERNAL_20261213.md").read_text(encoding="utf-8")
paper = (ROOT / "docs" / "PAPER_DRAFT_DEPTH_20261213.md").read_text(encoding="utf-8")
for phrase in ("4.20 External validation on Quora, NQ, DBPedia-Entity, and Climate-FEVER", "4.21 Budgeted system benchmark",
               "quora_restricted_selection_20261215", "quora_pool_probe_summary_20261215",
               "nq_restricted_selection_20261215", "nq_pool_probe_summary_20261215",
               "dbpedia_restricted_selection_20261215", "dbpedia_pool_probe_summary_20261215",
               "climate_restricted_selection_20261215", "climate_pool_probe_summary_20261215",
               "budgeted_system_benchmark_scifact_20261215", "not an open-corpus replication",
               "five additional BEIR collections", "CQADupStack", "Climate-FEVER"):
    check(f"report includes {phrase}", phrase in report)
for phrase in ("BEIR Quora (restricted probe)", "BEIR NQ (restricted probe)",
               "BEIR DBPedia-Entity (restricted probe)", "BEIR Climate-FEVER (restricted probe)",
               "External checks and expanded budgeted benchmark",
               "are not open-corpus dense top-100 protocols", "Four 200-query BEIR probes",
               "CQADupStack was not run"):
    check(f"paper includes {phrase}", phrase in paper)
for script in ("new_dataset_selection_analysis.py", "budgeted_system_benchmark.py", "new_dataset_pipeline.py", "bm25_pool_probe.py"):
    check(f"script exists: {script}", (ROOT / "scripts" / script).exists(), script)
check("report does not claim open-corpus Quora completed", "no open-corpus result is claimed" in report)
check("paper does not claim five new datasets completed", "CQADupStack was not run" in paper and "were not executed" not in paper)
check("report test coverage named", "test_external_and_system.py" in report)

payload = {
    "status": "passed" if not failures else "failed",
    "n_checks": len(checks),
    "n_failures": len(failures),
    "checks": checks,
    "failures": failures,
    "metric": "linear-gain nDCG@10, full official qrels",
}
out = ANALYSIS / "test_external_and_system_20261215.json"
out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps({k: payload[k] for k in ("status", "n_checks", "n_failures")}, indent=2))
if failures:
    print(json.dumps(failures, ensure_ascii=False, indent=2))
    raise SystemExit(1)
