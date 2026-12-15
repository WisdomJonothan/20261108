"""Audit unjudged competitors that displace relevant documents (E5).

The official test qrels of FiQA, NFCorpus and SciFact contain only positive
relevance grades.  A document that enters the top-10 is therefore either
qrel-relevant or *unjudged*; it cannot be labelled explicitly non-relevant.
This script extracts the unjudged entrants behind the E4 "new_unjudged"
leavers, measures how much top-10 loss they account for, and records a small
manual content audit of the highest-loss cases.

The manual labels are a provisional qualitative audit by the assistant, not
human adjudication.  The sample is selected by estimated loss, not randomly,
so its class proportions must not be presented as population estimates.
"""
from __future__ import annotations

import argparse
import collections
import gzip
import json
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ROOT = Path(__file__).resolve().parents[1]
OFFLOAD = Path(os.environ.get("RETECO_OFFLOAD_TMP", ROOT / ".cache"))
DATA_ROOT = Path(os.environ.get("RETECO_DATA_ROOT", "D:/RETECO"))
E4_PATH = ROOT / "results/analysis/shared_ranking_causes_20261215.json.gz"
DATASETS = ("fiqa", "nfcorpus", "scifact")
RERANKERS = ("bge", "qwen")

CORPUS_PATHS = {
    "fiqa": (
        DATA_ROOT / "data/fiqa/corpus.jsonl",
        DATA_ROOT / "data/fiqa/queries.jsonl",
    ),
    "nfcorpus": (
        DATA_ROOT / "experiments/_official_nfcorpus_work/nfcorpus/corpus.jsonl",
        DATA_ROOT / "experiments/_official_nfcorpus_work/nfcorpus/queries.jsonl",
    ),
    "scifact": (
        DATA_ROOT / "experiments/_official_scifact_work/scifact/corpus.jsonl",
        DATA_ROOT / "experiments/_official_scifact_work/scifact/queries.jsonl",
    ),
}

# Provisional content audit of the highest-loss unjudged entrants (all
# datasets, up to 8 per dataset; SciFact has only 6 unique such pairs).
# Categories: relevant / partially_relevant / not_relevant.
MANUAL_LABELS = {
    ("fiqa", "2070", "550303"): "relevant",
    ("fiqa", "1391", "156405"): "relevant",
    ("fiqa", "2334", "507903"): "partially_relevant",
    ("fiqa", "42", "513362"): "relevant",
    ("fiqa", "3934", "439617"): "relevant",
    ("fiqa", "4188", "153265"): "relevant",
    ("fiqa", "4188", "451759"): "relevant",
    ("fiqa", "4188", "563416"): "partially_relevant",
    ("nfcorpus", "PLAIN-1635", "MED-904"): "relevant",
    ("nfcorpus", "PLAIN-1419", "MED-4179"): "not_relevant",
    ("nfcorpus", "PLAIN-806", "MED-1617"): "relevant",
    ("nfcorpus", "PLAIN-850", "MED-4466"): "not_relevant",
    ("nfcorpus", "PLAIN-892", "MED-4510"): "relevant",
    ("nfcorpus", "PLAIN-2071", "MED-3658"): "relevant",
    ("nfcorpus", "PLAIN-2102", "MED-759"): "relevant",
    ("nfcorpus", "PLAIN-2790", "MED-1582"): "partially_relevant",
    ("nfcorpus", "PLAIN-3201", "MED-3856"): "partially_relevant",
    ("scifact", "421", "23576165"): "not_relevant",
    ("scifact", "1", "21456232"): "partially_relevant",
    ("scifact", "1", "40212412"): "not_relevant",
    ("scifact", "820", "5116145"): "partially_relevant",
    ("scifact", "820", "8712839"): "partially_relevant",
    ("scifact", "820", "9169645"): "not_relevant",
}


def _load_json_gz(path):
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return json.load(handle)


def _load_texts(dataset):
    corpus_path, queries_path = CORPUS_PATHS[dataset]
    queries = {}
    with open(queries_path, encoding="utf-8") as handle:
        for line in handle:
            obj = json.loads(line)
            queries[str(obj["_id"])] = obj.get("text", "")
    return queries, corpus_path


def _read_docs(corpus_path, wanted):
    docs = {}
    with open(corpus_path, encoding="utf-8") as handle:
        for line in handle:
            obj = json.loads(line)
            did = str(obj.get("_id"))
            if did in wanted:
                docs[did] = {
                    "title": obj.get("title", "") or "",
                    "text": obj.get("text", "") or "",
                }
    return docs


def collect_candidates(e4):
    """Return unique (dataset, qid, doc) unjudged competitors and events."""
    candidates = {}
    leaver_events = collections.Counter()
    for ds in DATASETS:
        for rr in RERANKERS:
            cell = e4["datasets"][ds][rr]
            for qid, query in cell["per_query"].items():
                for leaver in query["leavers"]:
                    if leaver["primary_cause"] != "new_unjudged":
                        continue
                    leaver_events[(ds, rr)] += 1
                    entrants = [
                        entrant
                        for entrant in leaver["above_entrants"]
                        if entrant["membership"] == "new"
                        and entrant["qrel_class"] == "unjudged"
                    ]
                    if not entrants:
                        continue
                    # Attribute the (positive) loss equally to the above
                    # unjudged entrants as an estimated contribution.
                    share = max(0.0, -float(leaver["change_contrib"])) / len(entrants)
                    for entrant in entrants:
                        key = (ds, str(qid), str(entrant["doc"]))
                        item = candidates.setdefault(
                            key,
                            {
                                "dataset": ds,
                                "qid": str(qid),
                                "doc": str(entrant["doc"]),
                                "estimated_loss_share": 0.0,
                                "rerankers": [],
                                "base_rank": 10**9,
                                "two_stage_rank": 10**9,
                                "leaver_docs": [],
                            },
                        )
                        item["estimated_loss_share"] = max(
                            item["estimated_loss_share"], share
                        )
                        if rr not in item["rerankers"]:
                            item["rerankers"].append(rr)
                        item["base_rank"] = min(
                            item["base_rank"], int(entrant["base_rank"])
                        )
                        item["two_stage_rank"] = min(
                            item["two_stage_rank"], int(entrant["two_stage_rank"])
                        )
                        if str(leaver["doc"]) not in item["leaver_docs"]:
                            item["leaver_docs"].append(str(leaver["doc"]))
    return candidates, leaver_events


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--e4", type=Path, default=E4_PATH)
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "results/analysis/unjudged_doc_audit_20261215.json.gz",
    )
    parser.add_argument("--snippet-chars", type=int, default=420)
    args = parser.parse_args()

    e4 = _load_json_gz(args.e4)
    candidates, leaver_events = collect_candidates(e4)

    by_dataset = collections.defaultdict(list)
    for item in candidates.values():
        by_dataset[item["dataset"]].append(item)

    per_dataset = {}
    review = []
    label_counts = collections.Counter()
    for ds in DATASETS:
        queries, corpus_path = _load_texts(ds)
        wanted = {item["doc"] for item in by_dataset[ds]}
        docs = _read_docs(corpus_path, wanted)
        items = sorted(
            by_dataset[ds], key=lambda item: (-item["estimated_loss_share"], item["qid"], item["doc"])
        )
        # Audit sample: highest-loss unjudged competitors, up to 8/dataset,
        # plus any additionally reviewed pair just outside that cutoff.
        for item in items:
            key = (ds, item["qid"], item["doc"])
            in_top = item in items[:8]
            if key not in MANUAL_LABELS:
                if in_top:
                    raise ValueError(f"missing manual label for top candidate: {key}")
                continue
            doc = docs.get(item["doc"], {"title": "", "text": ""})
            label = MANUAL_LABELS[key]
            label_counts[label] += 1
            review.append(
                {
                    **item,
                    "query": queries.get(item["qid"], ""),
                    "title": doc["title"],
                    "text_snippet": re.sub(r"\s+", " ", doc["text"])[: args.snippet_chars],
                    "provisional_label": label,
                }
            )
        per_dataset[ds] = {
            "unique_unjudged_pairs": len(items),
            "leaver_events_bge_plus_qwen": int(
                leaver_events[(ds, "bge")] + leaver_events[(ds, "qwen")]
            ),
            "leaver_events": {
                rr: int(leaver_events[(ds, rr)]) for rr in RERANKERS
            },
            "top_estimated_loss": [
                {
                    "qid": item["qid"],
                    "doc": item["doc"],
                    "estimated_loss_share": round(item["estimated_loss_share"], 6),
                    "rerankers": item["rerankers"],
                    "base_rank": item["base_rank"],
                    "two_stage_rank": item["two_stage_rank"],
                    "manual_label": MANUAL_LABELS.get(
                        (ds, item["qid"], item["doc"])
                    ),
                }
                for item in items[:12]
            ],
        }

    unseen = [key for key in MANUAL_LABELS if key not in candidates]
    if unseen:
        raise ValueError(f"manual labels missing from E4 candidates: {unseen}")

    out = {
        "protocol": {
            "source": "E4 shared_ranking_causes_20261215 (two-way RRF top-15 baseline, exact two-stage K15)",
            "event": "leaver primary_cause == new_unjudged; above_entrants membership == new and qrel_class == unjudged",
            "category_limitation": (
                "Official test qrels contain only positive relevance grades; no "
                "explicit grade-0 documents exist. Unjudged is not equivalent to "
                "non-relevant. Manual labels are a provisional assistant content "
                "audit, not human adjudication, and the sample is selected by "
                "estimated loss rather than at random."
            ),
            "loss_attribution": "positive leaver loss split equally among above unjudged entrants; max over BGE/Qwen",
            "sample": "highest-loss unique (query,doc) unjudged entrants, up to 8 per dataset, plus one additionally reviewed pair",
        },
        "dataset_summary": per_dataset,
        "manual_audit": {
            "reviewed_pairs": len(review),
            "label_counts": dict(label_counts),
            "labels": review,
        },
        "checked_unseen_labels": False,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.out, "wt", encoding="utf-8") as handle:
        json.dump(out, handle, ensure_ascii=False, separators=(",", ":"))

    print(
        json.dumps(
            {
                "reviewed_pairs": len(review),
                "label_counts": dict(label_counts),
                "datasets": {
                    ds: per_dataset[ds]["unique_unjudged_pairs"] for ds in DATASETS
                },
                "out": str(args.out),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
