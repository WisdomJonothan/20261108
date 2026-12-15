#!/usr/bin/env python3
"""Compare the historical manifest to the Git objects it describes, plus optional inputs."""
import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = "b4654c12587ef2b5a8efbaeb48a50dd60b0d3b7a"
MANIFEST = "results/analysis/third_phase_signatures_20261216.json"


def blob(rel):
    return subprocess.run(["git", "cat-file", "blob", BASE + ":" + rel], cwd=ROOT,
                          check=True, stdout=subprocess.PIPE).stdout


def matches(data, meta):
    return len(data) == meta["bytes"] and hashlib.sha256(data).hexdigest() == meta["sha256"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--offload", type=Path, default=os.getenv("RETECO_OFFLOAD_TMP"))
    p.add_argument("--require-external", action="store_true")
    args = p.parse_args()
    manifest = json.loads(blob(MANIFEST))
    report = {"snapshot": BASE, "exact": [], "crlf_only": [], "failed": [],
              "external_verified": [], "external_unchecked": []}
    for section in ("repo_scripts", "repo_results", "docs"):
        for path, meta in manifest[section].items():
            data = blob(path)
            if matches(data, meta):
                report["exact"].append(path)
            elif Path(path).suffix in (".py", ".md", ".json") and matches(
                    data.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"), meta):
                report["crlf_only"].append(path)
            else:
                report["failed"].append(path)
    external = dict(manifest["local_caches"])
    external.update({"cqadupstack/" + k: m for k, m in manifest["cqadupstack_zips"].items()})
    for path, meta in external.items():
        if args.offload is None or not (args.offload / path).is_file() or "sha256" not in meta:
            report["external_unchecked"].append(path)
        elif matches((args.offload / path).read_bytes(), meta):
            report["external_verified"].append(path)
        else:
            report["failed"].append(path)
    print(json.dumps(report, indent=2))
    if report["failed"] or (args.require_external and report["external_unchecked"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
