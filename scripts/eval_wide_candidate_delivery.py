"""Measure how a fixed supplement to the raw top 100 changes the final ranking."""

import argparse
from collections import defaultdict
from pathlib import Path
from time import perf_counter

from conditional_residual_retrieval import file_sha, load, save
from cross_source_rank_roles import key
from eval_deep_cutoff_bge import indexed, write_inputs
from eval_train_deep_candidate_compression import VIEWS, read_ranks
from score_query_fusion_ce import digest


EXTRA = 30
SOURCES = ("raw", "guided")


def prepare(args):
    start = perf_counter()
    base, subset, guidance = map(load, (args.baseline, args.subset, args.guidance))
    if digest(base["rows"]) != base["sha256"] or len(base["rows"]) != 1211:
        raise ValueError("Use the complete original BGE baseline")
    originals = indexed(base["rows"])
    guidance_rows = indexed(guidance["rows"])
    if set(guidance_rows) != set(originals):
        raise ValueError("The original guidance bank does not cover the BGE roster")
    groups = defaultdict(list)
    subset_rows = indexed(subset["rows"])
    for topic, row in subset_rows.items():
        if row["split"] != "train" or topic not in originals:
            raise ValueError("Expected held-out official TRAIN studies")
        groups[topic[0]].append(originals[topic])
    if len(subset_rows) != 183 or set(groups) != set(base["judges"]):
        raise ValueError("Use the existing 183-topic confirmation roster")

    panels, run_hashes = defaultdict(list), {}
    view_names = VIEWS[1:]
    for domain, rows in sorted(groups.items()):
        run = args.runs/f"dense_mxbai_{domain}_train.trec"
        bank = read_ranks(run, {key(row)[1] for row in rows})
        run_hashes[domain] = file_sha(run)
        for row in rows:
            d, qid = key(row)
            head = bank[qid][:100]
            tail = bank[qid][100:300]
            if [doc for _, _, doc in head[:30]] != row["docs"] or len(tail) != 200:
                raise ValueError("The original raw candidate list changed")
            views = guidance_rows[d, qid]["source_ranks"]

            def guide_rank(candidate):
                position, _, doc = candidate
                credit = sum(1/(60+views[view][doc]) for view in view_names if doc in views[view])
                return -(1/(60+position) + credit/len(view_names))

            shortlists = {"raw": [doc for _, _, doc in tail[:EXTRA]],
                          "guided": [doc for _, _, doc in sorted(tail, key=guide_rank)[:EXTRA]]}
            bridge = head[29][2]
            docs = list(dict.fromkeys([bridge, *shortlists["raw"], *shortlists["guided"]]))
            selected = set(docs)
            panels[row["fold"]].append(dict(domain=d, qid=qid, bridge=bridge,
                                            document_ids=docs, shortlists=shortlists,
                                            dense={doc: value for _, value, doc in head+tail if doc in selected}))
    input_hashes = write_inputs(args, originals, panels)
    save(args.output, dict(panels=panels, sha256=digest(panels), input_hashes=input_hashes,
                          baseline_sha256=file_sha(args.baseline), subset_sha256=file_sha(args.subset),
                          guidance_sha256=file_sha(args.guidance), rank_hashes=run_hashes,
                          view_names=view_names, extra_documents=EXTRA, wall_seconds=perf_counter()-start))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "subset", "guidance", "runs", "crossfit", "work", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a fresh output path")
    prepare(args)


if __name__ == "__main__":
    main()
