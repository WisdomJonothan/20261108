"""Locate judged positives in raw and semantic challenger shortlists."""

import argparse
from collections import Counter
from pathlib import Path
from statistics import mean

from conditional_residual_retrieval import file_sha, load, save
from cross_source_rank_roles import key
from eval_train_deep_candidate_compression import ideal
from official.scorer import load_qrels
from score_query_fusion_ce import digest


WIDTHS = (1, 3, 5, 10, 20, 50, 100, 200)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "predictions", "measured", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a fresh output path")
    predicted, measured = map(load, (args.predictions,args.measured))
    if (predicted["sha256"] != digest(predicted["rows"]) or measured["rows_sha256"] != digest(measured["rows"])
            or predicted["measurement_sha256"] != file_sha(args.measured)):
        raise ValueError("Measured and frozen input lineage differs")
    bank = {key(row): row for row in measured["rows"]}
    edited = [r for r in predicted["rows"] if r["choices"]]
    if len(edited) != 126 or set(bank) != {key(r) for r in edited}:
        raise ValueError("Expected the exact original 126 edited topics")
    paths = {d: args.data / d / "qrels_train.txt" for d in predicted["judges"]}
    if {d: file_sha(p) for d, p in paths.items()} != predicted["judges"]:
        raise ValueError("Original official TRAIN judgments changed")
    labels = {d: load_qrels(path) for d,path in paths.items()}
    denominators = Counter(r["domain"] for r in predicted["rows"])
    records = []
    for row in edited:
        d,q = key(row)
        logits = bank[d,q]["logits"]
        incumbent, *deep = list(logits)
        if len(deep) != 200 or row["docs"][29:] != [incumbent,*deep]:
            raise ValueError("The ordered set of deep candidates changed")
        gold = labels[d][q]
        old = sum(doc in gold for doc in row["docs"][:30])
        benefit = max(0., ideal(old + int(incumbent not in gold), len(gold)) - ideal(old,len(gold)))
        ordered = sorted(deep,key=lambda doc:-logits[doc])
        first = {name: next((i for i,doc in enumerate(seq,1) if doc in gold),201)
                 for name,seq in (("raw",deep),("semantic",ordered))}
        records.append(dict(domain=d,qid=q,first=first,useful_admission_gain=benefit))
    summary = {}
    for name in ("raw", "semantic"):
        summary[name] = {}
        for width in WIDTHS:
            reachable = [r for r in records if r["first"][name] <= width]
            gain = mean(sum(r["useful_admission_gain"] for r in reachable if r["domain"] == d)/size
                        for d,size in denominators.items())
            summary[name][width] = dict(topics_with_positive=len(reachable),oracle_gain_if_retain_allowed=gain)
    save(args.output, dict(rows=records,summary=summary,predictions_sha256=file_sha(args.predictions),
                          measured_sha256=file_sha(args.measured)))
    print(summary)


if __name__ == "__main__":
    main()
