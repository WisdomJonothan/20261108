"""Keep 100 CE scores and vary only the dense score normalization width."""

import argparse
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np

from conditional_residual_retrieval import file_sha, load, save
from cross_source_rank_roles import key
from eval_deep_cutoff_bge import indexed, z
from eval_train_deep_candidate_compression import read_ranks
from score_query_fusion_ce import digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "baseline", "runs", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a fresh output path")
    start = perf_counter()
    base = load(args.baseline)
    if digest(base["rows"]) != base["sha256"]:
        raise ValueError("Frozen held-out baseline changed")
    banks = {}
    for fold, params in base["folds"].items():
        path = args.archive / f"native_crossfit_fold{fold}_tuned_scores_20261203.json.gz"
        if file_sha(path) != params["archive"]:
            raise ValueError("Use the original held-out CE observations")
        banks[fold] = indexed(load(path)["rows"])
    rows, fingerprints = [], {}
    groups = defaultdict(list)
    for row in base["rows"]:
        groups[row["domain"]].append(row)
    for domain, group in groups.items():
        file = args.runs / f"dense_mxbai_{domain}_train.trec"
        source = read_ranks(file, {str(r["qid"]) for r in group})
        fingerprints[domain] = file_sha(file)
        for r in group:
            ce = banks[str(r["fold"])][key(r)]
            raw = source[str(r["qid"])]
            dense = np.array([score for _, score, _ in raw])
            if len(raw) < 1000 or ce["docs"] != [doc for _, _, doc in raw[:100]]:
                raise ValueError("The full search or top-100 rerank list changed")
            ce_z = z([doc["score"] for doc in ce["documents"]])
            ranks = r["ranks"].copy()
            for w in (100, 300, 1000):
                mixed = z(dense[:w])[:100] + ce_z
                ordered = [ce["docs"][i] for i in np.argsort(-mixed, kind="stable")[:10]]
                if w == 100:
                    if ordered != ranks["raw100_fusion"]:
                        raise ValueError("The existing 100-document fusion failed to reconstruct")
                else:
                    ranks[f"pool100_dense{w}_fusion"] = ordered
            rows.append({k: r[k] for k in ("domain", "qid", "fold", "component", "logical_inputs")}
                        | dict(ranks=ranks))
    save(args.output, dict(rows=rows, sha256=digest(rows), judges=base["judges"], ranks=fingerprints,
                          baseline_sha256=file_sha(args.baseline), wall_seconds=perf_counter()-start))


if __name__ == "__main__":
    main()
