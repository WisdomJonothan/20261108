"""Measure the final ranking cost of the same candidate cutoff on BRIGHT."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np

from analyze_bright_boundary_transfer import paired_intervals
from conditional_residual_retrieval import file_sha, load, save
from cross_source_rank_roles import bright_labels, key
from eval_deep_cutoff_bge import rank
from eval_train_deep_candidate_compression import ideal
from ir_metrics import ndcg_at_k
from prepare_bright_full_pipeline import DOMAINS
from score_query_fusion_ce import digest


def freeze(args):
    start = perf_counter()
    rows, sources = [], {}
    for d in DOMAINS:
        folder = args.work / d
        original = args.archive / f"bright_full_pipeline_{d}_rankings_20261202.json.gz"
        retrieval, published = load(folder / "retrieval.json.gz"), load(original)
        if (not published["no_gold_read"] or published["sha256"] != digest(published["rows"])
                or retrieval["sha256"] != digest(retrieval["rows"])
                or retrieval["sha256"] != published["retrieval_sha256"]):
            raise ValueError(f"{d} original rank bank changed")
        banks = {a: load(folder / f"ce-{a}.private.json.gz") for a in ("zero", "tuned")}
        for arm, bank in banks.items():
            if (digest(bank["rows"]) != published["score_sha256"][arm]
                    or bank["model_sha256"] != published["model_sha256"][arm]):
                raise ValueError(f"{d} {arm} model measurement changed")
        for original_row, raw, zero, tuned in zip(published["rows"], retrieval["rows"],
                                                 banks["zero"]["rows"], banks["tuned"]["rows"], strict=True):
            if len({key(r) for r in (original_row, raw, zero, tuned)}) != 1:
                raise ValueError("A BRIGHT topic changed score banks")
            docs = raw["pools"]["frozen"]
            dense = dict(zip(raw["docs"], raw["dense"]["frozen"], strict=True))
            record = dict(domain=d, qid=raw["qid"], corpus_sha256=retrieval["corpus_sha256"],
                          docs=docs, rankings={}, costs={})
            for arm, bank in (("zero", zero), ("tuned", tuned)):
                ledger = dict(zip(bank["docs"], bank["documents"], strict=True))
                logits = {doc: ledger[doc]["score"] for doc in docs}
                for width in (30, 100):
                    pool = docs[:width]
                    name = f"{arm}{width}"
                    ranked = rank(pool, logits, dense, True)
                    if width == 100 and ranked != original_row["ranks"][f"frozen/{arm}_fusion"]:
                        raise ValueError("The published BRIGHT order failed to replay")
                    record["rankings"][name] = ranked[:10]
                    record["costs"][name] = [sum(ledger[doc][field] for doc in pool)
                                             for field in ("model_inputs", "input_tokens")]
            rows.append(record)
        sources[d] = file_sha(original)
    if len(rows) != 1384 or len({key(r) for r in rows}) != 1384:
        raise ValueError("The complete independent BRIGHT roster is required")
    save(args.output, dict(rows=rows, sha256=digest(rows), sources=sources, wall_seconds=perf_counter()-start))


def score(args):
    from pytrec_eval import RelevanceEvaluator

    start = perf_counter()
    p = load(args.predictions)
    if digest(p["rows"]) != p["sha256"]:
        raise ValueError("Frozen rankings changed")
    gold, exclusions, overlap = bright_labels(args.work, args.archive, DOMAINS)
    by_domain = defaultdict(list)
    rows = []
    for r in p["rows"]:
        d,q = key(r)
        positive = gold[d][q]
        if not positive or set(r["docs"]) & exclusions[d][q]:
            raise ValueError("Invalid BRIGHT retrieval pool")
        scores = {arm: ndcg_at_k(ranking, positive) for arm, ranking in r["rankings"].items()}
        scores.update({f"oracle{w}": ideal(sum(doc in positive for doc in r["docs"][:w]), len(positive))
                       for w in (30,100)})
        by_domain[d].append(len(rows))
        rows.append(dict(domain=d, qid=q, corpus_sha256=r["corpus_sha256"], positive_ids=sorted(positive),
                         scores=scores))
    verified = 0
    for d, indices in by_domain.items():
        truth = {rows[i]["qid"]: dict.fromkeys(rows[i]["positive_ids"], 1) for i in indices}
        evaluator = RelevanceEvaluator(truth, {"ndcg_cut.10"})
        for arm in p["rows"][indices[0]]["rankings"]:
            run = {rows[i]["qid"]: {doc: 10-j for j, doc in enumerate(p["rows"][i]["rankings"][arm])}
                   for i in indices}
            reference = evaluator.evaluate(run)
            if set(reference) != set(run) or any(abs(reference[rows[i]["qid"]]["ndcg_cut_10"]
                                                    - rows[i]["scores"][arm]) > 1e-12 for i in indices):
                raise ValueError("Independent BRIGHT score mismatch")
            verified += len(indices)
    panels = {}
    for panel, include in (("all", lambda r: True), ("known_query_overlap_removed", lambda r: key(r) not in overlap)):
        chosen = [r for r in rows if include(r)]
        groups = [np.array([i for i,r in enumerate(chosen) if r["domain"] == d]) for d in DOMAINS]
        scores = np.array([[r["scores"][arm] for arm in ("zero30","tuned30","zero100","tuned100","oracle30","oracle100")]
                           for r in chosen])
        zero30,tuned30,zero100,tuned100,oracle30,oracle100 = scores.T
        paired = paired_intervals(chosen, groups, np.column_stack([tuned100-tuned30, (tuned100-zero100)
                                  -(tuned30-zero30), oracle100-oracle30]), DOMAINS,
                                  ["tuned_100_vs_30", "adaptation_difference", "oracle_100_vs_30"])
        macros = {arm: mean(mean(chosen[i]["scores"][arm] for i in g) for g in groups)
                  for arm in chosen[0]["scores"]}
        panels[panel] = dict(queries=len(chosen), macros=macros, paired=paired)
    costs = {arm: [sum(row["costs"][arm][i] for row in p["rows"]) for i in range(2)]
             for arm in p["rows"][0]["costs"]}
    save(args.output, dict(rows=rows, panels=panels, independent_check=verified, logical_cost=costs,
                          predictions_sha256=file_sha(args.predictions), wall_seconds=perf_counter()-start,
                          new_gpu_calls=0, paid_api_calls=0))
    print(panels["all"]["macros"])


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    stages = cli.add_subparsers(dest="stage", required=True)
    for stage in ("freeze", "score"):
        parser = stages.add_parser(stage)
        for name in ("archive", "work", "output"):
            parser.add_argument("--"+name, type=Path, required=True)
        if stage == "score":
            parser.add_argument("--predictions", type=Path, required=True)
    args = cli.parse_args()
    if args.output.exists():
        cli.error("Use a new output path")
    {"freeze": freeze, "score": score}[args.stage](args)


if __name__ == "__main__":
    main()
