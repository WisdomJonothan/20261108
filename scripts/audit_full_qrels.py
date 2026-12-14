#!/usr/bin/env python3
"""Audit every cached report's relevance labels against the full official qrels.

Cache ``rel`` fields are a convenience, not an evaluation source.  A report
fails this audit when it omits a positive qrel document for a query it covers,
or when it carries a positive label absent from the official qrels.  Missing
queries are reported separately because some reports intentionally cover a
subset; ``--strict`` turns those into failures too.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from depth_analysis_common import load_json, load_qrels  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CACHE = ROOT / "results/analysis"


def report_rows(path: Path):
    payload = load_json(path)
    if not isinstance(payload, dict) or not isinstance(payload.get("rows"), list):
        return None
    return payload


def positives(rel: dict) -> set[str]:
    return {str(d) for d, grade in rel.items() if float(grade) > 0}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    ap.add_argument("--qrels", default=None, help="TSV or archive.zip::member")
    ap.add_argument("--glob", default="*.json.gz")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--strict", action="store_true", help="also fail on uncovered queries")
    args = ap.parse_args()

    qrels = load_qrels(args.dataset, args.qrels)
    files = sorted(args.cache_dir.glob(args.glob))
    entries = []
    failures = []
    for path in files:
        payload = report_rows(path)
        if payload is None:
            continue
        rows = payload["rows"]
        if not rows or not isinstance(rows[0], dict) or "rel" not in rows[0]:
            continue
        declared = str(payload.get("dataset", "")).lower()
        name_hit = args.dataset.lower() in path.name.lower()
        declared_hit = bool(declared) and args.dataset.lower() in declared
        if not name_hit and not declared_hit:
            continue
        missing_qids = sorted(set(qrels) - {str(r["qid"]) for r in rows})
        missing_queries = 0
        missing_pos = 0
        extra_pos = 0
        for row in rows:
            qid = str(row["qid"])
            gold = positives(qrels.get(qid, {}))
            cached = positives(row.get("rel", {}))
            gap = gold - cached
            if gap:
                missing_queries += 1
                missing_pos += len(gap)
            extra_pos += len(cached - gold)
        entry = {
            "file": path.name,
            "dataset": payload.get("dataset", args.dataset),
            "rows": len(rows),
            "missing_query_ids": len(missing_qids),
            "queries_with_missing_positives": missing_queries,
            "missing_positive_documents": missing_pos,
            "extra_positive_documents": extra_pos,
            "status": "passed" if not missing_queries and not missing_pos and not extra_pos and (not args.strict or not missing_qids) else "failed",
        }
        entries.append(entry)
        if entry["status"] == "failed":
            failures.append(entry)

    result = {
        "dataset": args.dataset,
        "qrels": args.qrels or "default mapping",
        "qrels_queries": len(qrels),
        "cache_dir": str(args.cache_dir),
        "files_checked": len(entries),
        "files_passed": sum(e["status"] == "passed" for e in entries),
        "files_failed": len(failures),
        "failures": failures,
        "entries": entries,
        "protocol": "cached positives must equal official qrels positives for covered queries; cache rel is never used as the evaluation source",
    }
    text = json.dumps(result, ensure_ascii=False, indent=1)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
