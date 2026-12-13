"""Stability audit for the frozen SemEval dev artifact.

This script does not pretend to rerun the unavailable cross-encoder
checkpoints.  It separates what can be verified from what is observed:

  * repeated byte-level reads of the 13 frozen TREC files (deterministic);
  * exact agreement rates from the one available 26-topic live rehearsal;
  * Wilson intervals for those rates and an explicitly labelled independent-
    topic extrapolation to 100 topics.

The output records `live_repeats: 1` and the checkpoint blocker, so the
numbers cannot be mistaken for a three-run live experiment.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path


def wilson(k, n, z=1.96):
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def read_trec(path):
    rows = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        qid, _, docid, rank, score, _ = line.split()
        rows.setdefault(qid, []).append((int(rank), docid, float(score)))
    for qid in rows:
        rows[qid].sort()
    return rows


def digest(rows, qids):
    h = hashlib.sha256()
    for qid in qids:
        h.update(qid.encode())
        for rank, docid, score in rows[qid]:
            h.update(f"{rank}\t{docid}\t{score:.9f}\n".encode())
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--live", type=Path,
                    default=Path("results/analysis/live_consensus_chain_comparison_20261211.json"))
    ap.add_argument("--runs", type=Path, default=Path("runs/maintained_consensus_dev"))
    ap.add_argument("--out", type=Path,
                    default=Path("results/analysis/semeval_stability_audit_20261213.json"))
    args = ap.parse_args()

    live = json.loads((args.root / args.live).read_text(encoding="utf-8"))
    n = live["queries"]
    fields = ["exact_reference", "exact_evidence_order", "exact_evidence_set",
              "exact_final_order", "exact_final_set"]
    rates = {}
    for field in fields:
        k = live["totals"][field]
        lo, hi = wilson(k, n)
        rates[field] = {"count": k, "n": n, "rate": k / n,
                        "wilson95": [lo, hi],
                        "independent_expected_per_100": 100.0 * k / n}

    files = sorted((args.root / args.runs).glob("*.trec"))
    if len(files) != 13:
        raise SystemExit(f"expected 13 TREC files, found {len(files)}")
    all_rows = {}
    for path in files:
        all_rows.update(read_trec(path))
    qids = sorted(all_rows, key=lambda q: (q.split("_")[0], q))
    sample = qids[:100]
    repeats = []
    for _ in range(3):
        repeats.append({
            "files_sha256": {
                path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in files
            },
            "sample_sha256": digest(all_rows, sample),
        })
    deterministic = all(r == repeats[0] for r in repeats)

    report = {
        "scope": "frozen dev artifact and one 26-topic live rehearsal; no new neural inference",
        "frozen_questions": len(qids),
        "frozen_files": len(files),
        "live_rehearsal_topics": n,
        "live_repeats": 1,
        "live_repeat_blocked": "the six frozen cross-encoder checkpoints are present locally, but the original Qwen3-8B/4B and 8B-scale reranker checkpoints needed by the full live chain are absent",
        "rates": rates,
        "sample_100": {
            "n": len(sample),
            "repeats": 3,
            "byte_identical": deterministic,
            "sample_sha256": repeats[0]["sample_sha256"],
            "files_sha256": repeats[0]["files_sha256"],
        },
        "extrapolation": {
            "label": "independent-topic expectation, not a guarantee",
            "expected_stable_final_sets_per_100": rates["exact_final_set"]["independent_expected_per_100"],
            "expected_stable_final_orders_per_100": rates["exact_final_order"]["independent_expected_per_100"],
            "all_100_final_sets_stable_if_independent": rates["exact_final_set"]["rate"] ** 100,
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
