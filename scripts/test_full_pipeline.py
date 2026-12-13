#!/usr/bin/env python3
"""End-to-end consistency test for the depth-calibration pipeline.

Runs the cross-2x2 audit and the corrected E5 audit, then checks that every
reported artifact family is present and internally complete.  The individual
audits own the numerical assertions; this wrapper makes a single entry point
and records the combined count.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ANALYSIS = ROOT / "results" / "analysis"
OUT = ANALYSIS / "test_full_pipeline_20261214.json"


def run(script, *args):
    cmd = [sys.executable, str(ROOT / "scripts" / script), *map(str, args)]
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    if proc.returncode != 0:
        raise SystemExit(
            f"{script} failed ({proc.returncode})\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return proc.stdout


def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def main():
    run("test_depth_consistency.py", "--out", ANALYSIS / "test_depth_consistency_20261214.json")
    run("test_e5_consistency.py")

    cross = load(ANALYSIS / "test_depth_consistency_20261214.json")
    e5 = load(ANALYSIS / "test_e5_consistency_20261214.json")
    checks = []
    failures = []

    def check(name, ok, detail=""):
        checks.append({"name": name, "ok": bool(ok), "detail": str(detail)})
        if not ok:
            failures.append({"name": name, "detail": str(detail)})

    check("cross status", cross.get("status") == "passed", cross.get("status"))
    check("cross check count", cross.get("checks") == 30573, cross.get("checks"))
    check("cross failures", not cross.get("failures"), len(cross.get("failures", [])))
    check("e5 status", e5.get("status") == "passed", e5.get("status"))
    check("e5 check count", e5.get("n_checks") == 38611, e5.get("n_checks"))
    check("e5 failures", e5.get("n_failures") == 0, e5.get("n_failures"))

    cross_datasets = set(cross.get("datasets", {}))
    check("cross datasets", cross_datasets == {"scifact", "nfcorpus", "fiqa"}, sorted(cross_datasets))
    check("e5 datasets", set(e5.get("datasets", [])) == {"scifact", "nfcorpus", "fiqa", "scidocs"},
          e5.get("datasets"))

    for ds in ("scifact", "nfcorpus", "fiqa", "scidocs"):
        check(f"e5 fixed report: {ds}", (ANALYSIS / f"e5_{ds}_fixed_20261214.json.gz").exists())
    for ds in ("scifact", "nfcorpus", "fiqa"):
        check(f"constructed artifact: {ds}",
              (ANALYSIS / f"constructed_competition_{ds}_20261214.json").exists())
        for kind in ("json", "csv"):
            check(f"provenance artifact: {ds}/{kind}",
                  (ANALYSIS / f"cross_retriever_provenance_{ds}_20261214.{kind}").exists())

    mult = load(ANALYSIS / "cross_dataset_multiplicity_20261214.json")
    check("multiplicity family size", mult.get("family_size") == 9, mult.get("family_size"))
    check("multiplicity cells", len(mult.get("cells", [])) == 9, len(mult.get("cells", [])))

    total = int(cross.get("checks", 0)) + int(e5.get("n_checks", 0))
    payload = {
        "status": "passed" if not failures else "failed",
        "n_checks": len(checks),
        "n_numeric_checks": total,
        "n_failures": len(failures),
        "components": {
            "cross": {"checks": cross.get("checks"), "failures": len(cross.get("failures", []))},
            "e5": {"checks": e5.get("n_checks"), "failures": e5.get("n_failures")},
        },
        "checks": checks,
        "failures": failures,
        "metric": "linear-gain nDCG@10, full test qrels",
    }
    ANALYSIS.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(json.dumps({k: payload[k] for k in
                      ("status", "n_checks", "n_numeric_checks", "n_failures")}, indent=2))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
