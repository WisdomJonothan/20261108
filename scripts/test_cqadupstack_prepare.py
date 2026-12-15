#!/usr/bin/env python3
"""Structural validation of the official BEIR CQADupStack preparation manifest."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "results/analysis/cqadupstack_prepare_manifest_20261216.json"
CHECKS = []
FAILURES = []


def check(name, cond, detail=None):
    CHECKS.append(name)
    if not cond:
        FAILURES.append({"check": name, "detail": detail})


DOMAIN_DOCS = {
    "android": 22998, "english": 40221, "gaming": 45301, "gis": 37637,
    "mathematica": 16705, "physics": 38316, "programmers": 32176,
    "stats": 42269, "tex": 68184, "unix": 47382, "webmasters": 17405,
    "wordpress": 48605,
}
DOMAIN_QUERIES = {
    "android": 699, "english": 1570, "gaming": 1595, "gis": 885,
    "mathematica": 804, "physics": 1039, "programmers": 876, "stats": 652,
    "tex": 2906, "unix": 1072, "webmasters": 506, "wordpress": 541,
}


def main():
    m = json.loads(MANIFEST.read_text(encoding="utf-8"))
    proto = m["protocol"]
    check("protocol keys", {"source_repo", "qrels_repo", "mirror",
                            "expected_total_docs", "expected_total_queries"} <= set(proto))
    check("source repo", proto["source_repo"] == "BeIR/cqadupstack")
    check("qrels repo", proto["qrels_repo"] == "BeIR/cqadupstack-qrels")
    check("expected totals", proto["expected_total_docs"] == 457199
          and proto["expected_total_queries"] == 13145)
    check("12 domains", set(m["domains"]) == set(DOMAIN_DOCS) and len(m["domains"]) == 12)
    check("totals", m["totals"]["domains"] == 12 and m["totals"]["docs"] == 457199
          and m["totals"]["queries"] == 13145 and m["totals"]["qrels_rows"] == 23703)
    check("per-domain docs", all(m["domains"][d]["docs"] == n for d, n in DOMAIN_DOCS.items()))
    check("per-domain queries", all(m["domains"][d]["queries"] == n for d, n in DOMAIN_QUERIES.items()))
    check("doc sum", sum(v["docs"] for v in m["domains"].values()) == 457199)
    check("query sum", sum(v["queries"] for v in m["domains"].values()) == 13145)
    check("qrels row sum", sum(v["qrels_rows"] for v in m["domains"].values()) == 23703)
    for d, v in m["domains"].items():
        check(f"hashes {d}", all(isinstance(v[k], str) and len(v[k]) == 64
                                 for k in ("corpus_sha256", "queries_sha256", "qrels_sha256",
                                           "zip_sha256")))
        check(f"source URLs {d}",
              "hf-mirror.com/datasets/BeIR/cqadupstack/" in v["source"]["corpus"]
              and "hf-mirror.com/datasets/BeIR/cqadupstack/" in v["source"]["queries"]
              and "cqadupstack-qrels" in v["source"]["qrels"])
    check("scripts exist", all((ROOT / "scripts" / s).exists() for s in (
        "cqadupstack_prepare.py", "cqadupstack_pipeline.py", "cqadupstack_evaluate.py")))
    check("pipeline full-total guard",
          "457199" in (ROOT / "scripts/cqadupstack_pipeline.py").read_text(encoding="utf-8")
          and "13145" in (ROOT / "scripts/cqadupstack_pipeline.py").read_text(encoding="utf-8"))

    result = {"status": "passed" if not FAILURES else "failed",
              "n_checks": len(CHECKS), "n_failures": len(FAILURES),
              "first_failures": FAILURES[:8]}
    out = ROOT / "results/analysis/test_cqadupstack_prepare_20261216.json"
    out.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps(result, indent=1))
    if FAILURES:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
