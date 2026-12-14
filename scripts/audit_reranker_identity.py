#!/usr/bin/env python3
"""Audit that primary BGE and Qwen reports are distinct and aligned."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from selection_calibration import audit_primary_reports  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    out = {
        "protocol": (
            "Compare primary BGE and Qwen reports: metadata/path guard, "
            "pairwise reranker score equality, mxbai dense score equality, "
            "and full per-query score hashes.  Histories do not carry a "
            "cryptographic model signature; this audit detects accidental "
            "slot swaps but not an adversarial relabeling of an entire cache."
        ),
        "datasets": audit_primary_reports(),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(out["datasets"], ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
