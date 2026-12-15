#!/usr/bin/env python3
"""Verify the third-phase artifact/cache SHA-256 signature manifest."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAN = ROOT / "results" / "analysis" / "third_phase_signatures_20261216.json"


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    m = json.loads(MAN.read_text(encoding="utf-8"))
    checks, failures = [], []

    def check(name, ok, detail=""):
        checks.append({"name": name, "ok": bool(ok), "detail": str(detail)})
        if not ok:
            failures.append({"name": name, "detail": str(detail)})

    check("protocol", "signature" in m.get("protocol", "").lower(), m.get("protocol"))
    for section in ("repo_scripts", "repo_results", "docs"):
        for rel, meta in m.get(section, {}).items():
            p = ROOT / rel
            check(f"{section} exists {rel}", p.exists(), str(p))
            if p.exists():
                check(f"{section} sha256 {rel}", sha(p) == meta["sha256"], rel)
                check(f"{section} size {rel}", p.stat().st_size == meta["bytes"], rel)
    for label, meta in m.get("local_caches", {}).items():
        p = Path(meta["path"])
        if p.exists():
            check(f"local cache sha256 {label}", sha(p) == meta.get("sha256"), label)
            check(f"local cache size {label}", p.stat().st_size == meta.get("bytes"), label)
    cq = m.get("cqadupstack_zips", {})
    check("12 CQADupStack zips recorded", len(cq) == 12, len(cq))
    check("M2 full artifact signed", "results/analysis/m2_protocol_controls_20261216.json.gz" in m["repo_results"])
    check("truncation artifact signed", "results/analysis/truncation_mechanism_20261216.json.gz" in m["repo_results"])
    check("CQADupStack manifest signed", m.get("cqadupstack_manifest", {}).get("bytes", 0) > 0)
    out = {"status": "passed" if not failures else "failed", "n_checks": len(checks),
           "n_failures": len(failures), "failures": failures, "checks": checks}
    (ROOT / "results" / "analysis" / "test_third_phase_signatures_20261216.json").write_text(
        json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("status", "n_checks", "n_failures")}))


if __name__ == "__main__":
    main()
