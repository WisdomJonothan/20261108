"""Summarize the blind dual annotation and adjudication of deep entrants."""
from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ANALYSIS = ROOT / "results" / "analysis"


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def wilson(k, n, z=1.959963984540054):
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return [center - half, center + half]


def kappa(a, b):
    labels = ["relevant", "partial", "off-topic"]
    n = len(a)
    observed = sum(x == y for x, y in zip(a, b)) / n
    expected = sum((a.count(k) / n) * (b.count(k) / n) for k in labels)
    return (observed - expected) / (1 - expected), observed, expected


def main():
    a = {r["case_id"]: r for r in read_jsonl(ANALYSIS / "deep_audit_A_labels.jsonl")}
    b = {r["case_id"]: r for r in read_jsonl(ANALYSIS / "deep_audit_B_labels.jsonl")}
    key = json.loads((ANALYSIS / "deep_audit_key_20261213.json").read_text(encoding="utf-8"))
    if set(a) != set(b) or len(a) != 100:
        raise SystemExit("label files do not contain the same 100 cases")
    final = {r["case_id"]: r for r in read_jsonl(ANALYSIS / "deep_audit_adjudicated_20261213.jsonl")}
    if set(final) != set(a):
        raise SystemExit("adjudication must cover all 100 cases")

    ka, po, pe = kappa([a[k]["label"] for k in sorted(a)], [b[k]["label"] for k in sorted(b)])
    counts = Counter(final[k]["label"] for k in final)
    n = len(final)
    result = {
        "cases": n,
        "annotators": "two independent AI annotators; not human annotators",
        "agreement": {"observed": po, "expected": pe, "cohen_kappa": ka},
        "label_counts": dict(counts),
        "strict_relevant_share": counts["relevant"] / n,
        "strict_relevant_wilson95": wilson(counts["relevant"], n),
        "relevant_or_partial_share": (counts["relevant"] + counts["partial"]) / n,
        "relevant_or_partial_wilson95": wilson(counts["relevant"] + counts["partial"], n),
        "adjudicated_cases": sorted(k for k in final if a[k]["label"] != b[k]["label"]),
        "per_domain": {},
        "limitations": [
            "The pool is the extreme tail of deep non-gold documents that entered the full-100 fusion top-10, not a random sample of all candidates.",
            "Documents were truncated to 2,500 characters for annotation; truncation inflates partial labels.",
            "Labels are model-assisted, not human adjudication.",
        ],
    }
    by_domain = {}
    for case_id, row in final.items():
        domain = key["cases"][int(case_id.split("_")[1]) - 1]["domain"]
        by_domain.setdefault(domain, Counter())[row["label"]] += 1
    result["per_domain"] = {d: dict(c) for d, c in sorted(by_domain.items())}

    out = ANALYSIS / "deep_audit_agreement_20261213.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
