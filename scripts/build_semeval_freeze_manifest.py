#!/usr/bin/env python3
"""Build or verify the SemEval 2027 RETECO 0.40674 dev freeze manifest.

The manifest pins the committed dev ranking, the evidence files behind the
official 0.40674 score, the archive replay and the six checkpoint md5 values.
It deliberately separates what is verified from what is still blocked: the
checkpoints are not published, so a public from-scratch rebuild is not claimed.

Usage:
  PYTHONUTF8=1 python scripts/build_semeval_freeze_manifest.py --root .
  PYTHONUTF8=1 python scripts/build_semeval_freeze_manifest.py --root . --verify
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCHEMA = "reteco-semeval2027-freeze-v1"
FREEZE_TAG = "semeval2027-dev-freeze-0.40674"
EXPECTED_DOMAINS = 13
EXPECTED_QUERIES = 519
EXPECTED_TREC_ROWS = 5190
OFFICIAL_DEV_SCORE = 0.40674178096988606
DEFAULT_OUT = "results/analysis/semeval2027_freeze_manifest_20261213.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        value = json.load(fh)
    if not isinstance(value, dict):
        raise SystemExit(f"expected a JSON object: {path}")
    return value


def line_count(path: Path) -> int:
    with path.open("rb") as fh:
        return sum(1 for _ in fh)


def git(root: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", *args], cwd=root, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE
    )
    if proc.returncode != 0:
        raise SystemExit(f"git {' '.join(args)} failed: {proc.stderr.strip()}")
    return proc.stdout.strip()


def aggregate_hash(records: dict[str, dict[str, Any]]) -> str:
    h = hashlib.sha256()
    for name in sorted(records):
        row = records[name]
        h.update(f"{name}\t{row['sha256']}\t{row['rows']}\n".encode("utf-8"))
    return h.hexdigest()


def parse_checkpoints(doc_path: Path) -> dict[str, dict[str, Any]]:
    """Parse the frozen md5 table from results/CHECKPOINTS.md."""
    text = doc_path.read_text(encoding="utf-8")
    pattern = re.compile(
        r"^\|\s*([^|]+?)\s*\|\s*`([^`]+)`\s*\|\s*([^|]+?)\s*\|\s*"
        r"`([0-9a-f]{32})`\s*\((\d+) MB\)\s*\|",
        re.MULTILINE,
    )
    checkpoints: dict[str, dict[str, Any]] = {}
    for match in pattern.finditer(text):
        tag, rel_path, epoch, md5, size_mb = match.groups()
        checkpoints[tag.strip()] = {
            "path": rel_path.strip(),
            "epoch_selected": epoch.strip(),
            "md5": md5,
            "size_mb": int(size_mb),
            "published": False,
        }
    if len(checkpoints) != 6:
        raise SystemExit(f"expected 6 checkpoints in {doc_path}, found {len(checkpoints)}")
    return checkpoints


def artifact_record(root: Path, rel_path: str) -> dict[str, Any]:
    path = root / rel_path
    if not path.is_file():
        raise SystemExit(f"missing freeze evidence: {path}")
    return {"path": rel_path, "sha256": sha256_file(path), "bytes": path.stat().st_size}


def collect_evidence(root: Path) -> dict[str, Any]:
    run_dir = root / "runs/maintained_consensus_dev"
    trec_files = sorted(run_dir.glob("*.trec"))
    if len(trec_files) != EXPECTED_DOMAINS:
        raise SystemExit(f"expected {EXPECTED_DOMAINS} TREC files, found {len(trec_files)}")

    runs: dict[str, dict[str, Any]] = {}
    total_rows = 0
    for path in trec_files:
        rows = line_count(path)
        total_rows += rows
        runs[path.name] = {"rows": rows, "sha256": sha256_file(path)}
    if total_rows != EXPECTED_TREC_ROWS:
        raise SystemExit(f"expected {EXPECTED_TREC_ROWS} TREC rows, found {total_rows}")

    validation_path = root / "results/analysis/maintained_dev_run_validation_20261203.json"
    reference_path = root / "results/analysis/maintained_reference_model_20261203.json"
    preflight_path = root / "results/analysis/maintained_submission_preflight_20261205.json"
    replay_path = root / "results/analysis/maintained_pipeline_replay_20261211.json"
    live_path = root / "results/analysis/live_consensus_chain_comparison_20261211.json"

    validation = read_json(validation_path)
    reference = read_json(reference_path)
    preflight = read_json(preflight_path)
    replay = read_json(replay_path)
    live = read_json(live_path)

    score = float(validation["domain_macro_ndcg10"])
    if abs(score - OFFICIAL_DEV_SCORE) > 1e-12:
        raise SystemExit(f"unexpected official dev score: {score!r}")
    if int(validation["queries"]) != EXPECTED_QUERIES:
        raise SystemExit("validation query count mismatch")
    if int(validation["domains"]) != EXPECTED_DOMAINS:
        raise SystemExit("validation domain count mismatch")
    if int(validation["total_rank_rows"]) != EXPECTED_TREC_ROWS:
        raise SystemExit("validation rank-row count mismatch")
    if int(preflight["files"][0].get("lines", 0)) < 0:
        raise SystemExit("bad preflight file shape")

    replay_files = replay["archive_replay"]["files"]
    if set(replay_files) != set(runs):
        raise SystemExit("replay file set differs from committed TREC files")
    for name, record in runs.items():
        archived = replay_files[name]
        if int(archived["rows"]) != record["rows"] or archived["sha256"] != record["sha256"]:
            raise SystemExit(f"replay hash/row mismatch for {name}")

    exact_positions = replay["archive_replay"]["exact_positions"]
    expected_positions = {"reference30": 15570, "wide60": 31140, "reasoner14": 7266}
    if exact_positions != expected_positions:
        raise SystemExit(f"unexpected exact-position counts: {exact_positions!r}")
    if int(replay["archive_replay"]["byte_identical_trec_rows"]) != EXPECTED_TREC_ROWS:
        raise SystemExit("archive replay is not byte-identical for all 5,190 rows")

    live_totals = live["totals"]
    expected_live = {
        "exact_reference": 17,
        "exact_evidence_order": 17,
        "exact_evidence_set": 24,
        "exact_final_order": 14,
        "exact_final_set": 20,
    }
    if live_totals != expected_live:
        raise SystemExit(f"unexpected live-rehearsal totals: {live_totals!r}")

    checkpoints = parse_checkpoints(root / "results/CHECKPOINTS.md")
    artifact_paths = [
        "results/analysis/maintained_dev_run_validation_20261203.json",
        "results/analysis/maintained_reference_model_20261203.json",
        "results/analysis/maintained_submission_preflight_20261205.json",
        "results/analysis/maintained_pipeline_replay_20261211.json",
        "results/analysis/live_consensus_chain_comparison_20261211.json",
        "results/checkpoints.md",
    ]
    artifacts = {}
    for rel_path in artifact_paths[:-1]:
        artifacts[Path(rel_path).name] = artifact_record(root, rel_path)
    artifacts["CHECKPOINTS.md"] = artifact_record(root, "results/CHECKPOINTS.md")

    return {
        "dev_rankings": {
            "directory": "runs/maintained_consensus_dev",
            "domains": len(runs),
            "total_rows": total_rows,
            "aggregate_sha256": aggregate_hash(runs),
            "files": runs,
        },
        "official_dev": {
            "score": score,
            "rounded_5dp": round(score, 5),
            "queries": int(validation["queries"]),
            "domains": int(validation["domains"]),
            "rank_rows": int(validation["total_rank_rows"]),
            "scope": validation.get("scope", ""),
            "validation_sha256": sha256_file(validation_path),
        },
        "reference_model": {
            "schema": reference.get("schema"),
            "train_queries": reference.get("train_queries"),
            "coefficients": reference.get("coefficients"),
            "intercept": reference.get("intercept"),
            "sha256": sha256_file(reference_path),
        },
        "preflight": {
            "split": preflight.get("split"),
            "files": len(preflight.get("files", [])),
            "total_errors": preflight.get("total_errors"),
            "exact_count": preflight.get("exact_count"),
            "qrels_enabled": preflight.get("qrels_enabled"),
            "sha256": sha256_file(preflight_path),
        },
        "archive_replay": {
            "topics": replay["archive_replay"]["topics"],
            "domains": replay["archive_replay"]["domains"],
            "accepted": replay["archive_replay"]["accepted"],
            "fallback": replay["archive_replay"]["fallback"],
            "exact_positions": exact_positions,
            "byte_identical_trec_rows": replay["archive_replay"]["byte_identical_trec_rows"],
            "qrels_reads": replay["archive_replay"]["qrels_reads"],
            "new_model_calls": replay["archive_replay"]["new_model_calls"],
            "sha256": sha256_file(replay_path),
        },
        "live_rehearsal": {
            "queries": int(live["queries"]),
            "totals": live_totals,
            "lock_sha256": live.get("lock_sha256"),
            "paid_api_cost": live.get("paid_api_cost"),
            "sha256": sha256_file(live_path),
        },
        "checkpoints": checkpoints,
        "artifacts": artifacts,
    }


def reproducibility_levels(evidence: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {
            "id": "L0",
            "claim": "official dev 0.40674 over 519 queries / 13 domains / 5,190 rows",
            "status": "verified",
            "method": "committed official-scorer validation + 13 TREC files; this script checks row counts, hashes and score identity, not a fresh scorer run",
            "evidence": "results/analysis/maintained_dev_run_validation_20261203.json",
        },
        {
            "id": "L1",
            "claim": "archive replay rebuilds all 5,190 TREC rows byte for byte",
            "status": "verified",
            "method": "committed replay report: 256 accepted + 263 fallback, 15,570/31,140/7,266 ordered positions, 0 qrels reads, 0 new model calls",
            "evidence": "results/analysis/maintained_pipeline_replay_20261211.json",
        },
        {
            "id": "L2",
            "claim": "new-topic live rehearsal on locked shortlist inputs",
            "status": "partial",
            "method": "26 topics: final top-10 set 20/26, exact order 14/26, 1,560 scores and 213/260 positions; generated explanations are the main order-changing source",
            "evidence": "results/analysis/live_consensus_chain_comparison_20261211.json",
        },
        {
            "id": "L3",
            "claim": "public from-scratch rebuild on a clean checkout",
            "status": "blocked",
            "method": "six 1,082 MB cross-encoder checkpoints are not published; md5 values identify them but do not substitute for the weights",
            "evidence": "results/CHECKPOINTS.md",
        },
    ]


def build_manifest(root: Path) -> dict[str, Any]:
    evidence = collect_evidence(root)
    return {
        "schema": SCHEMA,
        "freeze_tag": FREEZE_TAG,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "dev-artifact-frozen",
        "evaluation_window": {"open": "2027-01-10", "latest_close": "2027-01-31"},
        "test_predictions_present": False,
        "public_rebuildable": False,
        "source_commit": git(root, "rev-parse", "HEAD"),
        "source_commit_subject": git(root, "log", "-1", "--format=%s"),
        "reproducibility": reproducibility_levels(evidence),
        "known_gaps": [
            "Six checkpoints (1,082 MB each) are unpublished; L3 public rebuild is blocked.",
            "The 26-topic live rehearsal matches 20/26 final top-10 sets and 14/26 exact orders; explanation generation is the main source of order drift.",
            "A full fresh-topic rehearsal with the original competition checkpoints and 80-token generation setting is still outstanding.",
            "Official test predictions cannot exist before the 2027-01-10 evaluation window opens.",
        ],
        "next_actions": [
            "Publish v2m3_pool8_e2/best with md5 ff2b4ab8ebe61d0ce787310a91cdf890 and a one-command rerank snippet.",
            "Repeat the 26-topic live rehearsal three times, then extend to >=100 topics and record order-stability counts.",
            "Freeze the test command and run it unchanged inside the 2027-01-10..31 window.",
        ],
        "evidence": evidence,
    }


def compare(expected: Any, actual: Any, path: str, diffs: list[str]) -> None:
    if type(expected) is not type(actual):
        diffs.append(f"{path}: type {type(expected).__name__} != {type(actual).__name__}")
        return
    if isinstance(expected, dict):
        if set(expected) != set(actual):
            diffs.append(f"{path}: keys differ")
            return
        for key in expected:
            compare(expected[key], actual[key], f"{path}.{key}", diffs)
    elif isinstance(expected, list):
        if len(expected) != len(actual):
            diffs.append(f"{path}: length {len(expected)} != {len(actual)}")
            return
        for index, (left, right) in enumerate(zip(expected, actual)):
            compare(left, right, f"{path}[{index}]", diffs)
    elif expected != actual:
        diffs.append(f"{path}: {expected!r} != {actual!r}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=".", help="repository root")
    parser.add_argument("--out", default=DEFAULT_OUT)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    out = root / args.out

    if args.verify:
        if not out.is_file():
            raise SystemExit(f"missing manifest: {out}")
        manifest = read_json(out)
        if manifest.get("schema") != SCHEMA:
            raise SystemExit(f"unexpected schema: {manifest.get('schema')!r}")
        actual = collect_evidence(root)
        diffs: list[str] = []
        compare(manifest["evidence"], actual, "evidence", diffs)
        if diffs:
            print("FREEZE VERIFY: FAILED", file=sys.stderr)
            for diff in diffs[:30]:
                print(" -", diff, file=sys.stderr)
            return 1
        print("FREEZE VERIFY: PASS")
        print(f"  score: {actual['official_dev']['score']:.11f}")
        print(f"  rows: {actual['dev_rankings']['total_rows']}")
        print(f"  domains: {actual['dev_rankings']['domains']}")
        print(f"  archive replay: {actual['archive_replay']['byte_identical_trec_rows']} rows byte-identical")
        print(f"  live rehearsal: {actual['live_rehearsal']['totals']}")
        print(f"  checkpoints pinned: {len(actual['checkpoints'])} (none published)")
        return 0

    manifest = build_manifest(root)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out}")
    print(f"  source commit: {manifest['source_commit']}")
    print(f"  score: {manifest['evidence']['official_dev']['score']:.11f}")
    print(f"  rows: {manifest['evidence']['dev_rankings']['total_rows']}")
    print(f"  aggregate: {manifest['evidence']['dev_rankings']['aggregate_sha256']}")
    print("  status: dev-artifact-frozen; public rebuild blocked by unpublished weights")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
