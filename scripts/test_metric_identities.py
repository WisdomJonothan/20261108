#!/usr/bin/env python3
"""Enforce arithmetic identities in reranker summary files.

The two identities that caught the SciDocs error are:

    total = D - A
    total = scale + candidates = (D-A)
    qwen_minus_bge.total = qwen.total - baseline.total
    qwen_minus_bge.total = qwen_minus_bge.scale + qwen_minus_bge.candidates

Every summary in the checked files must satisfy them within a small numerical
tolerance; a failure is a test failure, not a warning.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TOL = 5e-10


def mean(value):
    if isinstance(value, list):
        return float(value[0])
    return float(value)


def check_block(name, block, errors):
    if not isinstance(block, dict):
        return
    needed = {"A", "D", "total"}
    if not needed <= set(block):
        return
    try:
        a, d, total = mean(block["A"]), mean(block["D"]), mean(block["total"])
    except (TypeError, ValueError):
        errors.append(f"{name}: unreadable A/D/total")
        return
    if not math.isclose(total, d - a, abs_tol=TOL):
        errors.append(f"{name}: total={total:.12f} != D-A={d-a:.12f}")
    if "scale" in block and "candidates" in block:
        split = mean(block["scale"]) + mean(block["candidates"])
        if not math.isclose(total, split, abs_tol=TOL):
            errors.append(f"{name}: total={total:.12f} != scale+candidates={split:.12f}")


def check_file(path: Path, errors):
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        errors.append(f"{path.name}: unreadable JSON ({exc})")
        return 0
    checks = 0
    if isinstance(payload, dict):
        for key in ("qwen", "baseline_bge"):
            if key in payload:
                check_block(f"{path.name}:{key}", payload[key], errors)
                checks += 1
        diff = payload.get("qwen_minus_bge")
        if isinstance(diff, dict):
            check_block(f"{path.name}:qwen_minus_bge", diff, errors)
            checks += 1
            q, b = payload.get("qwen"), payload.get("baseline_bge")
            if isinstance(q, dict) and isinstance(b, dict) and "total" in diff:
                expected = mean(q["total"]) - mean(b["total"])
                got = mean(diff["total"])
                if not math.isclose(got, expected, abs_tol=TOL):
                    errors.append(
                        f"{path.name}: qwen-bge total={got:.12f} != qwen-bge means={expected:.12f}"
                    )
    return checks


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", type=Path, default=ROOT / "results/analysis")
    ap.add_argument("--glob", default="*analysis*.json")
    ap.add_argument("--out", type=Path, default=ROOT / "results/analysis/metric_identities_20261214.json")
    args = ap.parse_args()
    files = sorted(p for p in args.dir.glob(args.glob) if p.is_file())
    errors = []
    checks = 0
    for path in files:
        checks += check_file(path, errors)
    result = {
        "files_checked": len(files),
        "blocks_checked": checks,
        "status": "passed" if not errors else "failed",
        "tolerance": TOL,
        "errors": errors,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=1))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
