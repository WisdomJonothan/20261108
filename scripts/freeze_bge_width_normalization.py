"""Cross candidate width with the pool used to standardize fusion scores."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from conditional_residual_retrieval import file_sha, load, save
from cross_source_rank_roles import key
from eval_deep_cutoff_bge import indexed
from score_query_fusion_ce import digest


def reorder(documents, dense, ce, width, normalizer):
    fused = np.zeros(width)
    for scores in (dense, ce):
        reference = scores[:normalizer]
        scale = reference.std()
        if scale > 1e-12:
            fused += (scores[:width] - reference.mean()) / scale
    return [documents[i] for i in np.argsort(-fused, kind="stable")[:10]]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "archive", "crossfit", "output"):
        cli.add_argument("--"+name, type=Path, required=True)
    args = cli.parse_args()
    if args.output.exists():
        cli.error("Use a fresh output path")
    start = perf_counter()
    baseline = load(args.baseline)
    if digest(baseline["rows"]) != baseline["sha256"] or len(baseline["rows"]) != 1211:
        raise ValueError("Original held-out shortlist records changed")
    banks = {}
    for fold, expected in baseline["folds"].items():
        ce_path = args.archive / f"native_crossfit_fold{fold}_tuned_scores_20261203.json.gz"
        dense_path = args.crossfit / f"fold{fold}" / "held-retrieval.json.gz"
        if file_sha(ce_path) != expected["archive"] or file_sha(dense_path) != expected["retrieval"]:
            raise ValueError("Reuse the exact frozen score banks")
        banks[fold] = [indexed(load(path)["rows"]) for path in (ce_path, dense_path)]
    rows = []
    for row in baseline["rows"]:
        ce, dense = (bank[key(row)] for bank in banks[str(row["fold"])])
        docs = dense["docs"]
        if docs != ce["docs"] or docs[:30] != row["docs"]:
            raise ValueError("Inconsistent candidate lists")
        values = np.array(dense["dense"]), np.array([p["score"] for p in ce["documents"]])
        for depth in (30, 100):
            if reorder(docs, *values, depth, depth) != row["ranks"][f"raw{depth}_fusion"]:
                raise ValueError("A standard fusion control failed to reconstruct")
        ranks = row["ranks"] | {
            "pool30_calibrate100_fusion": reorder(docs, *values, 30, 100),
            "pool100_calibrate30_fusion": reorder(docs, *values, 100, 30),
        }
        rows.append({k: row[k] for k in ("domain", "qid", "fold", "component", "logical_inputs")} | dict(ranks=ranks))
    save(args.output, dict(rows=rows, sha256=digest(rows), judges=baseline["judges"],
                          baseline_sha256=file_sha(args.baseline), wall_seconds=perf_counter()-start))


if __name__ == "__main__":
    main()
