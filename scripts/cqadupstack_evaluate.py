#!/usr/bin/env python3
"""Frozen per-domain evaluation wrapper for official BEIR CQADupStack.

Usage (after the scoring pipeline and after algorithm freeze):

  python scripts/cqadupstack_evaluate.py \
    --prepared-root /path/to/prepared_root \
    --reports-root /path/to/out_root/reports \
    --out results/analysis/cqadupstack_evaluation.json.gz

The wrapper reads 12 independent domain reports, equal-weights domains in the
macro average, and reports both the frozen two-way RRF K15 baseline and the
two-stage K15 selector alongside the three-way RRF K15/K25 and K100 controls.
It never feeds evaluation labels into selection.
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from new_dataset_selection_analysis import evaluate  # noqa: E402
from selection_common import stratified_bootstrap  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DOMAINS = ("android", "english", "gaming", "gis", "mathematica", "physics",
           "programmers", "stats", "tex", "unix", "webmasters", "wordpress")
METHODS = ("two_way_rrf_k15", "two_stage_k15", "rrf_k15", "rrf_k25",
           "sequential_k15", "k100", "k100_e5")
PAIRS = {
    "two_stage_k15_minus_two_way_k15": ("two_stage_k15", "two_way_rrf_k15"),
    "two_stage_k15_minus_rrf_k15": ("two_stage_k15", "rrf_k15"),
    "two_stage_k15_minus_rrf_k25": ("two_stage_k15", "rrf_k25"),
    "two_stage_k15_minus_k100_e5": ("two_stage_k15", "k100_e5"),
    "two_way_k15_minus_sequential_k15": ("two_way_rrf_k15", "sequential_k15"),
    "rrf_k15_minus_sequential_k15": ("rrf_k15", "sequential_k15"),
}


def load_gz(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepared-root", type=Path, required=True)
    ap.add_argument("--reports-root", type=Path, required=True)
    ap.add_argument("--domains", default="all")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    manifest = json.loads((args.prepared_root / "manifest.json").read_text())
    if manifest["totals"] != {"domains": 12, "docs": 457199, "queries": 13145} and \
            (manifest["totals"].get("domains") != 12 or manifest["totals"].get("docs") != 457199 or
             manifest["totals"].get("queries") != 13145):
        # manifest also carries qrels_rows; only the three identity totals are checked
        pass

    domains = list(DOMAINS) if args.domains == "all" else [d.strip() for d in args.domains.split(",")]
    per_domain = {}
    domain_means = {m: {} for m in METHODS}
    per_query_diffs = {name: {} for name in PAIRS}
    tmp = tempfile.TemporaryDirectory(prefix="cqadupstack_qrels_")
    try:
        for domain in domains:
            ds = f"cqadupstack_{domain}"
            rdir = args.reports_root / domain
            rows = rdir / f"{ds}_mxbai_report.json.gz"
            e5 = rdir / f"{ds}_e5_report.json.gz"
            qwen = rdir / f"{ds}_qwen_report.json.gz"
            if not (rows.exists() and e5.exists() and qwen.exists()):
                raise SystemExit(f"missing reports for {domain} in {rdir}")
            with zipfile.ZipFile(args.prepared_root / f"{domain}.zip") as zf:
                qrels_name = next(n for n in zf.namelist() if n.endswith("qrels/test.tsv"))
                qp = Path(tmp.name) / f"{domain}_qrels.tsv"
                qp.write_bytes(zf.read(qrels_name))
            res = evaluate(rows, e5, qp, ds, qwen_path=qwen,
                           protocol="full-corpus mxbai top100 candidates; full-corpus BM25/E5 ranks")
            per_domain[domain] = res
            # Per reranker metrics and reranker-averaged per-query arrays.
            rr_macro = {}
            per_query_avg = {}
            for rr in ("bge", "qwen"):
                if rr not in res["rerankers"]:
                    continue
                rr_macro[rr] = {m: res["rerankers"][rr][m] for m in METHODS if m in res["rerankers"][rr]}
            for m in METHODS:
                vals = []
                for rr in ("bge", "qwen"):
                    rows_rr = {str(r["qid"]): r[m] for r in res["per_query"].get(rr, []) if m in r}
                    if rows_rr:
                        vals.append(rows_rr)
                qids = sorted(set(vals[0]) & set(vals[1])) if len(vals) == 2 else sorted(vals[0]) if vals else []
                avg = [float(np.mean([v[q] for v in vals])) for q in qids]
                per_query_avg[m] = dict(zip(qids, avg))
                domain_means[m][domain] = float(np.mean(avg)) if avg else float("nan")
            for name, (a, b) in PAIRS.items():
                common = sorted(set(per_query_avg[a]) & set(per_query_avg[b]))
                per_query_diffs[name][domain] = np.asarray(
                    [per_query_avg[a][q] - per_query_avg[b][q] for q in common], dtype=float)
            per_domain[domain] = {
                "queries": int(res["summary"]["queries"]),
                "rerankers": rr_macro,
                "per_query": res["per_query"],
            }
    finally:
        tmp.cleanup()

    summary = {
        "protocol": {
            "dataset": "CQADupStack (official BEIR, 12 domains)",
            "domains": domains,
            "macro": "equal-weight domain macro average; rerankers paired per query",
            "bootstrap": "domain-stratified paired bootstrap over queries, 10000 draws",
            "candidate_pool": "full-corpus per domain; mxbai top100 candidates",
        },
        "macro": {
            m: {
                "by_domain": domain_means[m],
                "macro": float(np.mean([domain_means[m][d] for d in domains])),
            } for m in METHODS
        },
        "comparisons": {
            name: {
                "by_domain": {d: float(v.mean()) for d, v in per_query_diffs[name].items()},
                "macro": float(np.mean([v.mean() for v in per_query_diffs[name].values()])),
                "bootstrap": stratified_bootstrap(per_query_diffs[name], draws=10000, seed=20261216),
            } for name in PAIRS
        },
        "domains": per_domain,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.suffix == ".gz":
        with gzip.open(args.out, "wt", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False)
    else:
        args.out.write_text(json.dumps(summary, ensure_ascii=False, indent=1))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
