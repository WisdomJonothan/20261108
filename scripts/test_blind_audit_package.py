#!/usr/bin/env python3
"""Checks for the prepared blinded audit package (no human labels claimed)."""
from __future__ import annotations

import csv
import gzip
import io
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ANALYSIS = ROOT / "results" / "analysis"
checks, failures = [], []


def check(name, condition, detail=None):
    checks.append({"name": name, "passed": bool(condition)})
    if not condition:
        failures.append({"name": name, "detail": detail})


with gzip.open(ANALYSIS / "blind_audit_package_20261215.json.gz", "rt", encoding="utf-8") as f:
    pkg = json.load(f)
protocol = pkg["protocol"]
summary = pkg["summary"]
items = pkg["items"]
key = pkg["key"]

check("blind audit status prepared-only", protocol["status"] == "prepared_not_human_adjudicated", protocol.get("status"))
check("blind audit does not claim human labels", "No human labels exist" in protocol["warning"], protocol["warning"])
check("blind audit count in 150-200", 150 <= summary["n_items"] <= 200, summary.get("n_items"))
check("blind audit n matches items", summary["n_items"] == len(items) == len(key) == 189, (len(items), len(key)))
check("blind audit dataset counts", summary["by_dataset"] == {"fiqa": 75, "nfcorpus": 105, "scifact": 9}, summary["by_dataset"])
check("blind audit role counts", summary["leaver_role_items"] == 71 and summary["entrant_role_items"] == 118, summary)
check("blind audit independent query count", summary.get("n_independent_queries") == 63, summary)
check("blind audit coverage caveat", "cannot estimate" in summary.get("independent_query_note", "").lower(), summary)
check("blind audit roles blinded", protocol["roles_blinded_from_annotators"] is True, protocol)
check("blind audit item ids unique", len(set(items)) == len(items))
check("blind audit all have query/doc", all(v["query"] and v["doc_text"] for v in items.values()))
check("blind audit key matches items",
      set(key) == set(items) and all(key[i]["dataset"] == items[i]["dataset"] and key[i]["qid"] == items[i]["qid"]
                                     and key[i]["doc_id"] == items[i]["doc_id"] for i in items))
check("blind audit no labels in items", all("grade" not in v and "label" not in v for v in items.values()))

with zipfile.ZipFile(ANALYSIS / "blind_audit_sheets_20261215.zip") as zf:
    names = zf.namelist()
    check("blind audit zip names exact", sorted(names) == ["README.md", "blind_audit_A_20261215.csv", "blind_audit_B_20261215.csv"], names)
    readme = zf.read("README.md").decode("utf-8")
    check("blind audit readme prepared-only", "prepared package" in readme and "not a completed human audit" in readme, readme[:200])
    check("blind audit readme grading rubric", "partially relevant" in readme and "not relevant" in readme and "directly addresses" in readme)
    check("blind audit readme query caveat", "63 independent" in readme and "cannot estimate" in readme, readme[-400:])
    a_text = zf.read("blind_audit_A_20261215.csv").decode("utf-8")
    b_text = zf.read("blind_audit_B_20261215.csv").decode("utf-8")

rows_a = list(csv.DictReader(io.StringIO(a_text)))
rows_b = list(csv.DictReader(io.StringIO(b_text)))
check("blind audit CSV row counts", len(rows_a) == len(rows_b) == 189, (len(rows_a), len(rows_b)))
check("blind audit CSV headers", list(rows_a[0].keys()) == ["item_id", "query", "doc_title", "doc_text", "grade"], list(rows_a[0].keys()))
check("blind audit sheets only blinded columns", all(set(r.keys()) == {"item_id", "query", "doc_title", "doc_text", "grade"} for r in rows_a + rows_b))
check("blind audit grades blank", all(r["grade"] == "" for r in rows_a + rows_b))
check("blind audit sheet item sets", {r["item_id"] for r in rows_a} == set(items) == {r["item_id"] for r in rows_b})
check("blind audit sheet order differs", [r["item_id"] for r in rows_a] != [r["item_id"] for r in rows_b])
check("blind audit sheet A unique", len({r["item_id"] for r in rows_a}) == 189)
check("blind audit sheet B unique", len({r["item_id"] for r in rows_b}) == 189)
mism = [r["item_id"] for r in rows_a if r["query"] != items[r["item_id"]]["query"]
        or r["doc_text"] != items[r["item_id"]]["doc_text"] or r["doc_title"] != items[r["item_id"]]["doc_title"]]
check("blind audit CSV text matches package", not mism, mism[:3])
check("blind audit no provenance leaked", all("dataset" not in r and "roles" not in r and "primary_cause" not in r for r in rows_a + rows_b))

report = (ROOT / "docs/DEPTH_CALIBRATION_EXTERNAL_20261213.md").read_text(encoding="utf-8")
paper = (ROOT / "docs/PAPER_DRAFT_DEPTH_20261213.md").read_text(encoding="utf-8")
for name in ("blind_audit_package_20261215.json.gz", "blind_audit_sheets_20261215.zip",
             "blind_audit_package.py", "test_blind_audit_package.py",
             "189 unique disputed", "not a completed double-blind audit"):
    check(f"report names blind audit: {name}", name in report)
for name in ("blinded audit package", "189 disputed", "not completed"):
    check(f"paper names blind audit status: {name}", name in paper)

payload = {
    "status": "passed" if not failures else "failed",
    "n_checks": len(checks), "n_failures": len(failures),
    "checks": checks, "failures": failures,
    "metric": "blind audit package structure; no human labels",
}
(ANALYSIS / "test_blind_audit_20261215.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps({k: payload[k] for k in ("status", "n_checks", "n_failures")}, indent=2))
if failures:
    print(json.dumps(failures, ensure_ascii=False, indent=2))
    raise SystemExit(1)
