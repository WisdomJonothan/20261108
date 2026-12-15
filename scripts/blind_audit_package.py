#!/usr/bin/env python3
"""Prepare a blinded two-annotator relevance audit package for disputed entrants/leavers.

The E4 diagnostic identifies 189 unique query-document pairs that either left a
relevant top-10 set after the two-stage swap or entered above such a leaver.
This script extracts full query and document text, hides the role and method
provenance from the annotator sheets, independently shuffles the two sheets,
and writes a separate key for later adjudication.

It prepares the audit only. It does not create human labels and must not be
reported as a completed double-blind adjudication until two humans fill the
sheets and disagreements are adjudicated.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import os
import random
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ("fiqa", "nfcorpus", "scifact")
DATA_ROOT = Path(os.environ.get("RETECO_DATA_ROOT", "D:/RETECO"))
CORPUS_PATHS = {
    "fiqa": (DATA_ROOT / "data/fiqa/corpus.jsonl", DATA_ROOT / "data/fiqa/queries.jsonl"),
    "nfcorpus": (DATA_ROOT / "experiments/_official_nfcorpus_work/nfcorpus/corpus.jsonl",
                 DATA_ROOT / "experiments/_official_nfcorpus_work/nfcorpus/queries.jsonl"),
    "scifact": (DATA_ROOT / "experiments/_official_scifact_work/scifact/corpus.jsonl",
                DATA_ROOT / "experiments/_official_scifact_work/scifact/queries.jsonl"),
}
SEED_ASSIGN = 20261215
SEED_A = 20261216
SEED_B = 20261217
MAX_TEXT_CHARS = 6000

README = """# Blinded relevance audit (two independent annotators)

This package contains **two independent annotation sheets** (annotator A and
annotator B) for the same disputed query-document pairs. Each sheet is in a
different random order. Do not look at the other annotator's sheet or at any
method/rank information until both sheets are complete.

For each row, read the query and the document title/text and fill `grade`:
- 0 = not relevant
- 1 = partially relevant (contains some useful information but does not directly answer)
- 2 = relevant (directly addresses the query)

Judge only the document against the query. Do not use the document's dataset,
rank, method, or any external labels. Leave `grade` blank for any item you
cannot judge and note it in your return message.

Required fields to return: the same CSV with `grade` filled. Keep `item_id`
unchanged. A separate adjudication key maps item IDs to dataset/query/document
and disputed-document provenance; it must not be given to annotators, and it
is not inside this zip.

This is a prepared package, not a completed human audit. No human labels are
present in the sheets. The 189 disputed pairs cover only 63 independent
queries and were selected as targeted disputes (not a random sample), so they
can support case-level review but cannot estimate a dataset- or corpus-level
false-negative/unjudged rate.
"""


def load_jsonl(path, wanted_ids=None):
    rows = {}
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            obj = json.loads(line)
            key = str(obj.get("_id"))
            if wanted_ids is None or key in wanted_ids:
                rows[key] = obj
    return rows


def load_e4():
    with gzip.open(ROOT / "results/analysis/shared_ranking_causes_20261215.json.gz", "rt", encoding="utf-8") as f:
        return json.load(f)


def collect_disputes(e4):
    items = {}
    for ds in DATASETS:
        for rr, cell in e4["datasets"][ds].items():
            for qid, query in cell.get("per_query", {}).items():
                qid = str(qid)
                for leaver in query.get("leavers", []):
                    def touch(doc_id, role, event):
                        key = (ds, qid, str(doc_id))
                        item = items.setdefault(key, {
                            "dataset": ds, "qid": qid, "doc_id": str(doc_id),
                            "roles": set(), "events": [],
                        })
                        item["roles"].add(role)
                        item["events"].append(event)
                    touch(leaver["doc"], f"leaver_{rr}", {
                        "reranker": rr, "role": "leaver",
                        "base_rank": leaver.get("base_rank"),
                        "two_stage_rank": leaver.get("two_stage_rank"),
                        "change_contrib": leaver.get("change_contrib"),
                        "primary_cause": leaver.get("primary_cause"),
                        "normalization_induced_drop": leaver.get("normalization_induced_drop"),
                    })
                    for entrant in leaver.get("above_entrants", []):
                        touch(entrant["doc"], f"entrant_{rr}", {
                            "reranker": rr, "role": "entrant",
                            "membership": entrant.get("membership"),
                            "qrel_class": entrant.get("qrel_class"),
                            "base_rank": entrant.get("base_rank"),
                            "two_stage_rank": entrant.get("two_stage_rank"),
                            "leaver_doc": str(leaver["doc"]),
                            "primary_cause": leaver.get("primary_cause"),
                        })
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=Path(os.environ.get("RETECO_OFFLOAD_TMP", ROOT / ".cache")))
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    e4 = load_e4()
    items = collect_disputes(e4)

    # Fetch query and document text. The corpus scan is per dataset and only keeps wanted docs.
    for ds in DATASETS:
        wanted_docs = {doc_id for (d, q, doc_id) in items if d == ds}
        wanted_qids = {qid for (d, qid, doc_id) in items if d == ds}
        corpus_path, queries_path = CORPUS_PATHS[ds]
        queries = load_jsonl(queries_path, wanted_qids)
        docs = load_jsonl(corpus_path, wanted_docs)
        for (d, qid, doc_id), item in items.items():
            if d != ds:
                continue
            q = queries.get(qid)
            doc = docs.get(doc_id)
            if q is None or doc is None:
                raise SystemExit(f"missing text for {d}/{qid}/{doc_id}: query={q is not None} doc={doc is not None}")
            item["query"] = str(q.get("text", "")).strip()
            item["title"] = str(doc.get("title", "") or "").strip()
            text = str(doc.get("text", "") or "").strip()
            if len(text) > MAX_TEXT_CHARS:
                text = text[:MAX_TEXT_CHARS] + " …[truncated]"
            item["text"] = text

    # Deterministic item IDs, independent of dataset/method ordering.
    keys = sorted(items)
    rng = random.Random(SEED_ASSIGN)
    order_for_ids = list(keys)
    rng.shuffle(order_for_ids)
    item_by_id = {}
    id_by_key = {}
    for i, key in enumerate(order_for_ids, 1):
        iid = f"BA-{i:04d}"
        id_by_key[key] = iid
        item = items[key]
        item_by_id[iid] = {
            "item_id": iid,
            "dataset": item["dataset"],
            "qid": item["qid"],
            "doc_id": item["doc_id"],
            "query": item["query"],
            "doc_title": item["title"],
            "doc_text": item["text"],
            "roles": sorted(item["roles"]),
            "events": item["events"],
        }

    sheet_items = []
    for iid, item in item_by_id.items():
        sheet_items.append({
            "item_id": iid,
            "query": item["query"],
            "doc_title": item["doc_title"],
            "doc_text": item["doc_text"],
        })

    def write_csv(rows):
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=["item_id", "query", "doc_title", "doc_text", "grade"],
                                quoting=csv.QUOTE_ALL, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            out = dict(row)
            out["grade"] = ""
            writer.writerow(out)
        return buf.getvalue()

    order_a = list(sheet_items)
    order_b = list(sheet_items)
    random.Random(SEED_A).shuffle(order_a)
    random.Random(SEED_B).shuffle(order_b)
    csv_a = write_csv(order_a)
    csv_b = write_csv(order_b)

    package_name = "blind_audit_package_20261215.json.gz"
    package_path = args.out_dir / package_name
    payload = {
        "protocol": {
            "name": "blinded disputed-document relevance audit package",
            "status": "prepared_not_human_adjudicated",
            "n_items": len(item_by_id),
            "datasets": list(DATASETS),
            "source": "E4 shared_ranking_causes_20261215 disputed leavers and above-entrants (unique dataset/query/doc pairs)",
            "roles_blinded_from_annotators": True,
            "sheets": ["A", "B"],
            "annotator_grade": {"0": "not relevant", "1": "partially relevant", "2": "relevant"},
            "seed_assign": SEED_ASSIGN, "seed_A": SEED_A, "seed_B": SEED_B,
            "warning": "No human labels exist in this package; do not report it as completed double-blind adjudication. The 189 disputed pairs cover only 63 independent queries and are a targeted dispute set, not a random sample; they cannot estimate a dataset-level false-negative rate.",
            "items": "see key mapping; annotator sheets are in blind_audit_sheets_20261215.zip (README + A/B CSV, no key)",
        },
        "summary": {
            "n_items": len(item_by_id),
            "by_dataset": {ds: sum(1 for v in item_by_id.values() if v["dataset"] == ds) for ds in DATASETS},
            "leaver_role_items": sum(1 for v in item_by_id.values() if any(r.startswith("leaver_") for r in v["roles"])),
            "entrant_role_items": sum(1 for v in item_by_id.values() if any(r.startswith("entrant_") for r in v["roles"])),
            "n_independent_queries": len({(v["dataset"], v["qid"]) for v in item_by_id.values()}),
            "independent_query_note": "targeted dispute set, not a random sample; 189 pairs cover only 63 dataset-query pairs and cannot estimate a dataset-level false-negative rate",
        },
        "key": {iid: {k: v for k, v in item.items() if k not in ("query", "doc_title", "doc_text")}
                for iid, item in item_by_id.items()},
        "items": item_by_id,
    }
    with gzip.open(package_path, "wt", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False)

    zip_name = "blind_audit_sheets_20261215.zip"
    zip_path = args.out_dir / zip_name
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("README.md", README)
        zf.writestr("blind_audit_A_20261215.csv", csv_a.encode("utf-8"))
        zf.writestr("blind_audit_B_20261215.csv", csv_b.encode("utf-8"))

    readme_path = args.out_dir / "blind_audit_README_20261215.md"
    readme_path.write_text(README, encoding="utf-8")

    # Machine-readable summary for tests and report.
    checksum = hashlib.sha256(package_path.read_bytes()).hexdigest()
    print(json.dumps({
        "package": str(package_path), "package_bytes": package_path.stat().st_size,
        "zip": str(zip_path), "zip_bytes": zip_path.stat().st_size,
        "n_items": len(item_by_id), "summary": payload["summary"],
        "sha256": checksum, "sheets": {"A_rows": len(order_a), "B_rows": len(order_b)},
        "order_differs": [r["item_id"] for r in order_a] != [r["item_id"] for r in order_b],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
