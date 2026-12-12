"""Verify the manually recorded source spans and official relevance provenance."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from official.scorer import load_qrels


def digest(content):
    data = content.encode("utf-8") if isinstance(content,str) else content
    return hashlib.sha256(data).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source","labels","data"):
        parser.add_argument("--"+name,type=Path,required=True)
    args = parser.parse_args()
    payload = args.source.read_bytes()
    source = json.loads(payload)["pairs"]
    labels = json.loads(args.labels.read_text(encoding="utf-8"))
    if digest(payload) != labels["source_sha256"] or len(source) != 39:
        raise ValueError("The original source-grounded review sample changed")
    if ([r["source_index"] for r in labels["rows"]] != list(range(0,39,3))
            or len({r["domain"] for r in labels["rows"]}) != 13):
        raise ValueError("The review must contain the first record from each original domain")
    counts = Counter()
    spans = 0
    for row in labels["rows"]:
        origin = source[row["source_index"]]
        content = origin["normalized_document"]
        keys = ("domain","qid","docid")
        if ([origin[k] for k in keys] != [row[k] for k in keys]
                or digest(content) != row["document_sha256"]
                or digest(origin["query"]) != row["query_sha256"]):
            raise ValueError("A reviewed passage or query no longer matches its source")
        qrels = load_qrels(args.data/row["domain"]/"qrels_train.txt")
        if row["docid"] not in qrels[row["qid"]]:
            raise ValueError("The benchmark judgment is not an official TRAIN positive")
        for segment in row["evidence_spans"]:
            start,end = segment["start"],segment["end"]
            if not 0 <= start < end <= len(content):
                raise ValueError("A reviewed span is out of bounds")
            text = content[start:end]
            if digest(text) != segment["sha256"] or content.count(text) != segment["occurrences"]:
                raise ValueError("A reviewed span changed")
            spans += 1
        counts[row["role"]] += 1
    if dict(counts) != labels["roles"]:
        raise ValueError("The role count disagrees with the adjudication records")
    print(f"Verified 13 official TRAIN positives and {spans} source spans.")


if __name__ == "__main__":
    main()
