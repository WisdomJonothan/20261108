#!/usr/bin/env python3
"""Per-domain full-corpus scoring pipeline for the official BEIR CQADupStack.

Each of the 12 domains is processed independently and sequentially:

  full-corpus BM25 top-100
  full-corpus mxbai dense top-100 (fp16)
  full-corpus E5 dense top-100 (fp16)
  BGE reranking of mxbai top-100
  Qwen reranking of mxbai top-100

This orchestrator only writes retrieval/reranking artifacts and a manifest.
It intentionally does not run selection evaluation or print any nDCG values;
the frozen evaluation wrapper is cqadupstack_evaluate.py.  Extracted corpus
files are removed after each domain to keep peak disk usage bounded.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/new_dataset_pipeline.py"
DOMAINS = ("android", "english", "gaming", "gis", "mathematica", "physics",
           "programmers", "stats", "tex", "unix", "webmasters", "wordpress")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepared-root", type=Path, required=True,
                    help="root produced by cqadupstack_prepare.py (contains manifest.json and <domain>.zip)")
    ap.add_argument("--out-root", type=Path, required=True)
    ap.add_argument("--domains", default="all")
    ap.add_argument("--stages", default="all")
    ap.add_argument("--device", default="cuda:2")
    ap.add_argument("--mxbai", type=Path, required=True)
    ap.add_argument("--e5", type=Path, required=True)
    ap.add_argument("--bge", type=Path, required=True)
    ap.add_argument("--qwen", type=Path, required=True)
    ap.add_argument("--dense-batch", type=int, default=16)
    ap.add_argument("--ce-batch", type=int, default=8)
    ap.add_argument("--max-length", type=int, default=512)
    ap.add_argument("--cleanup-work", action="store_true", default=True)
    ap.add_argument("--keep-work", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    prepared = args.prepared_root
    manifest = json.loads((prepared / "manifest.json").read_text())
    if manifest["totals"]["docs"] != 457199 or manifest["totals"]["queries"] != 13145 or \
            manifest["totals"]["domains"] != 12:
        raise SystemExit(f"prepared manifest is not the full official 12-domain release: {manifest['totals']}")
    domains = list(DOMAINS) if args.domains == "all" else [d.strip() for d in args.domains.split(",")]
    for d in domains:
        if d not in DOMAINS:
            raise SystemExit(f"unknown domain {d}")
        if not (prepared / f"{d}.zip").exists():
            raise SystemExit(f"missing prepared zip {prepared}/{d}.zip")
    out_root = args.out_root
    reports = out_root / "reports"
    work = out_root / "work"
    logs = out_root / "logs"
    for p in (reports, work, logs):
        p.mkdir(parents=True, exist_ok=True)
    status_path = out_root / "pipeline_manifest.json"
    state = json.loads(status_path.read_text()) if status_path.exists() else {
        "protocol": {
            "dataset": "CQADupStack (official BEIR, 12 domains)",
            "source": "BeIR/cqadupstack + BeIR/cqadupstack-qrels (manifest.json has URLs/hashes)",
            "candidate_universe": "full corpus per domain; BM25 top100; mxbai top100; E5 top100",
            "stages": "bm25,dense,rerank,qwen (all queries, no max-queries cap)",
            "evaluation": "not run by this scoring orchestrator; use cqadupstack_evaluate.py after freeze",
        },
        "domains": {},
    }
    for d in domains:
        dom_reports = reports / d
        dom_reports.mkdir(parents=True, exist_ok=True)
        dom_work = work / d
        dom_log = logs / f"{d}.log"
        cmd = [
            sys.executable, str(SCRIPT),
            "--zip", str(prepared / f"{d}.zip"),
            "--work", str(dom_work),
            "--out-dir", str(dom_reports),
            "--dataset", f"cqadupstack_{d}",
            "--mxbai", str(args.mxbai),
            "--e5", str(args.e5),
            "--bge", str(args.bge),
            "--qwen", str(args.qwen),
            "--device", args.device,
            "--dense-batch", str(args.dense_batch),
            "--ce-batch", str(args.ce_batch),
            "--max-length", str(args.max_length),
            "--stages", args.stages,
        ]
        # A domain is considered complete only when the pipeline summary exists.
        done_marker = dom_reports / f"cqadupstack_{d}_pipeline_summary.json.gz"
        if done_marker.exists() and not args.force:
            state["domains"].setdefault(d, {})["status"] = "skipped_existing"
            print(f"{d}: already complete, skipped", flush=True)
            continue
        t0 = time.perf_counter()
        print(f"{d}: running stages={args.stages}", flush=True)
        with open(dom_log, "ab") as lf:
            proc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT)
        elapsed = time.perf_counter() - t0
        entry = {
            "status": "complete" if proc.returncode == 0 else "failed",
            "returncode": proc.returncode,
            "elapsed_sec": elapsed,
            "reports_dir": str(dom_reports),
            "log": str(dom_log),
        }
        state["domains"][d] = entry
        status_path.write_text(json.dumps(state, ensure_ascii=False, indent=1))
        print(f"{d}: rc={proc.returncode} elapsed={elapsed:.1f}s", flush=True)
        if proc.returncode != 0:
            raise SystemExit(f"domain {d} failed; see {dom_log}")
        if not args.keep_work and args.cleanup_work:
            shutil.rmtree(dom_work, ignore_errors=True)
            entry["cleaned_work"] = True
            status_path.write_text(json.dumps(state, ensure_ascii=False, indent=1))
    print("wrote", status_path)


if __name__ == "__main__":
    main()
