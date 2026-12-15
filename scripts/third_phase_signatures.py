#!/usr/bin/env python3
"""Write SHA-256 signatures for third-phase artifacts, scripts, and local caches."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "analysis" / "third_phase_signatures_20261216.json"


def sig(path: Path) -> dict:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return {"sha256": h.hexdigest(), "bytes": path.stat().st_size}


def main() -> None:
    repo_paths = sorted((ROOT / "scripts").glob("*.py"))
    keep = (
        "third_phase", "truncation_mechanism", "mechanism_experiments", "stage1_width",
        "m2_protocol_controls", "m2_restricted_scores", "cqadupstack_", "test_m2_",
        "test_mechanism_", "test_stage1_", "test_truncation_", "test_cqadupstack_",
        "selection_common", "selection_calibration", "utility_hypotheses",
        "utility_aware_methods", "budget_sweep", "oracle_reference", "test_selection_consistency",
        "test_utility_analysis", "test_budget_sweep", "test_external_and_system",
        "test_blind_audit_package", "test_two_stage_", "two_round_budget",
        "unjudged_doc_audit", "blind_audit_package",
    )
    scripts = {p.relative_to(ROOT).as_posix(): sig(p) for p in repo_paths if p.name.startswith(keep)}
    results = {}
    for p in sorted((ROOT / "results" / "analysis").rglob("*")):
        if p.is_file() and not p.name.startswith("test_") and p.resolve() != OUT.resolve() and (
            p.name.endswith(("_20261216.json.gz", "_20261216.json", "_20261215.json.gz"))
            or p.name.endswith(("_20261215.json", "_20261215.zip"))
            or "e5_raw" in p.parts
            or "blind_audit_README" in p.name
        ):
            results[p.relative_to(ROOT).as_posix()] = sig(p)
    docs = {p.relative_to(ROOT).as_posix(): sig(p) for p in [
        ROOT / "docs" / "DEPTH_CALIBRATION_EXTERNAL_20261213.md",
        ROOT / "docs" / "PAPER_DRAFT_DEPTH_20261213.md",
        ROOT / "docs" / "BLIND_AUDIT_README_20261215.md",
    ]}
    off = Path(os.environ.get("RETECO_OFFLOAD_TMP", "C:/RETECO_offload_tmp"))
    local = {}
    for label, path in [
        ("utility_cache_v2/bundle_bge_None.pkl", off / "utility_cache_v2" / "bundle_bge_None.pkl"),
        ("utility_cache_v2/bundle_qwen_None.pkl", off / "utility_cache_v2" / "bundle_qwen_None.pkl"),
        ("m2_scores/m2_scores_scifact.json.gz", off / "m2_scores" / "m2_scores_scifact.json.gz"),
        ("m2_scores/m2_scores_nfcorpus.json.gz", off / "m2_scores" / "m2_scores_nfcorpus.json.gz"),
        ("m2_scores/m2_scores_fiqa.json.gz", off / "m2_scores" / "m2_scores_fiqa.json.gz"),
    ]:
        local[label] = {"path": path.as_posix(), "present": path.exists()}
        if path.exists():
            local[label].update(sig(path))
    prep = ROOT / "results" / "analysis" / "cqadupstack_prepare_manifest_20261216.json"
    prep_data = json.loads(prep.read_text(encoding="utf-8"))
    cq_root = off / "cqadupstack"
    cq_zips = {}
    for dom in sorted(prep_data.get("domains", {})):
        p = cq_root / f"{dom}.zip"
        if p.exists():
            cq_zips[f"{dom}.zip"] = sig(p)
        else:
            cq_zips[f"{dom}.zip"] = {"present": False}
    payload = {
        "protocol": "third-phase SHA-256 signatures v1",
        "generated_by": "scripts/third_phase_signatures.py",
        "repo_scripts": scripts,
        "repo_results": results,
        "docs": docs,
        "local_caches": local,
        "cqadupstack_zips": cq_zips,
        "cqadupstack_manifest": sig(prep),
    }
    OUT.write_text(json.dumps(payload, indent=1, sort_keys=True), encoding="utf-8")
    print(f"wrote {OUT} ({OUT.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
