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
import hashlib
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
METHODS = ("bm25_swap_k15", "dense_swap_k15", "two_way_rrf_k15", "two_stage_k15", "rrf_k15", "rrf_k25",
           "sequential_k15", "k100", "k100_e5")
PAIRS = {
    "bm25_swap_minus_two_way": ("bm25_swap_k15", "two_way_rrf_k15"),
    "bm25_swap_minus_dense_swap": ("bm25_swap_k15", "dense_swap_k15"),
    "bm25_swap_minus_three_way": ("bm25_swap_k15", "rrf_k15"),
    "bm25_swap_minus_two_stage": ("bm25_swap_k15", "two_stage_k15"),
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
    expected = json.loads((ROOT / "results/analysis/cqadupstack_prepare_manifest_20261216.json")
                          .read_text(encoding="utf-8"))
    if manifest["totals"] != expected["totals"] or set(manifest["domains"]) != set(DOMAINS):
        raise ValueError("expected the complete 12-domain CQADupStack snapshot")
    if args.out.exists():
        raise FileExistsError(args.out)
    domains = list(DOMAINS) if args.domains == "all" else [d.strip() for d in args.domains.split(",")]
    if len(domains) != len(set(domains)) or not set(domains) <= set(DOMAINS):
        raise ValueError("unknown or duplicate domain")
    for domain in domains:
        meta = expected["domains"][domain]
        with zipfile.ZipFile(args.prepared_root / f"{domain}.zip") as archive:
            for suffix, key in (("corpus.jsonl", "corpus_sha256"), ("queries.jsonl", "queries_sha256"),
                                ("qrels/test.tsv", "qrels_sha256")):
                names = [n for n in archive.namelist() if n == suffix or n.endswith("/" + suffix)]
                if len(names) != 1 or hashlib.sha256(archive.read(names[0])).hexdigest() != meta[key]:
                    raise ValueError(f"{domain}: release hash mismatch for {suffix}")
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
            n = expected["domains"][domain]["queries"]
            ids = None
            for report, doc_key in ((rows, "mxbai_docs"), (e5, "docs"), (qwen, "docs")):
                items = load_gz(report)["rows"]
                qids = {str(r["qid"]) for r in items}
                if len(items) != n or len(qids) != n or (ids is not None and qids != ids):
                    raise ValueError(f"{domain}: query coverage error in {report.name}")
                ids = qids
                for row in items:
                    for field in ([doc_key, "bm25_docs"] if report == rows else [doc_key]):
                        if len(row[field]) != 100 or len(set(map(str, row[field]))) != 100:
                            raise ValueError(f"{domain}: invalid top-100 in {field}")
                    for field in (["mxbai_dense", "mxbai_bge"] if report == rows else
                                  ["bge"] if report == qwen else []):
                        x = np.asarray(row[field], dtype=float)
                        if x.shape != (100,) or not np.isfinite(x).all():
                            raise ValueError(f"{domain}: bad scores in {field}")
                del items
            res = evaluate(rows, e5, qp, ds, qwen_path=qwen,
                           protocol="full-corpus mxbai top100 candidates; full-corpus BM25/E5 ranks")
            if res["summary"]["queries"] != n or set(res["per_query"]) != {"bge", "qwen"}:
                raise ValueError(f"{domain}: missing queries or reranker")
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
                    if set(rows_rr) != ids or len(res["per_query"][rr]) != n:
                        raise ValueError(f"{domain}/{rr}/{m}: incomplete paired scores")
                    if not all(0 <= v <= 1 + 1e-12 for v in rows_rr.values()):
                        raise ValueError(f"{domain}/{rr}/{m}: invalid nDCG")
                    vals.append(rows_rr)
                qids = sorted(ids)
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
            "dataset": "CQADupStack (official BEIR)",
            "complete": len(domains) == 12,
            "phase4_primary": "bm25_swap_minus_two_way",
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
        with gzip.open(args.out, "xt", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, allow_nan=False)
    else:
        with args.out.open("x", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=1, allow_nan=False)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
