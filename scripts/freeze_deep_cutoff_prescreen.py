"""Freeze an equal-width lexical shortlist for the deep semantic reader."""

import argparse
from collections import defaultdict
from math import isclose
from pathlib import Path
from time import perf_counter

from threadpoolctl import threadpool_limits

from conditional_residual_retrieval import file_sha, load, save
from cross_source_rank_roles import key
from eval_deep_cutoff_exchange import HEAD, candidate_values, fit
from official.scorer import load_qrels
from score_query_fusion_ce import digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "features", "source", "lock", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a fresh output path")
    start = perf_counter()
    features, source, lock = map(load, (args.features, args.source, args.lock))
    if (file_sha(args.features) != source["feature_sha256"] or file_sha(args.source) != lock["source_sha256"]
            or digest(features["rows"]) != features["sha256"]):
        raise ValueError("Original fitting features or frozen topic allocation changed")
    paths = {d: args.data / d / "qrels_train.txt" for d in source["judges"]}
    if {d: file_sha(p) for d, p in paths.items()} != source["judges"]:
        raise ValueError("Original TRAIN judgments changed")
    gold = {d: load_qrels(p) for d, p in paths.items()}
    frozen = {key(r): r for r in source["rows"]}
    selected = {key(r): r["documents"] for r in lock["datasets"]["reteco"]}
    by_fold = defaultdict(list)
    for row in features["rows"]:
        by_fold[row["fold"]].append(row)
    output = []
    with threadpool_limits(limits=2):
        for fold, group in by_fold.items():
            fitting = [r for f, items in by_fold.items() if f != fold for r in items]
            if {r["component"] for r in group} & {r["component"] for r in fitting}:
                raise ValueError("Held-out questions share a component with training")
            pointwise = fit(0, fitting, gold)
            for row in group:
                d, q = key(row)
                if (d,q) not in selected:
                    continue
                candidates = row["docs"][HEAD+1:]
                if row["docs"][HEAD:] != selected[d,q]:
                    raise ValueError("Matched reader candidate order changed")
                values = candidate_values(0, pointwise, row)
                indices = sorted(range(len(candidates)), key=lambda i: -values[i])[:50]
                winner, probability = frozen[d,q]["proposals"]["pointwise"]
                if candidates[indices[0]] != winner or not isclose(values[indices[0]], probability, abs_tol=1e-11):
                    raise ValueError("The original pointwise selector failed to replay")
                output.append(dict(domain=d, qid=q, documents=[candidates[i] for i in indices]))
    if len(output) != 126 or {key(r) for r in output} != set(selected):
        raise ValueError("The added comparison changed the edit mask or budget")
    save(args.output, dict(rows=output, sha256=digest(output), lock_sha256=file_sha(args.lock),
                          feature_sha256=file_sha(args.features), elapsed_seconds=perf_counter()-start))
    print(f"Frozen {len(output)} questions at 50 shortlisted challengers each.", flush=True)


if __name__ == "__main__":
    main()
