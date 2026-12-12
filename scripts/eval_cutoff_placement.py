"""Freeze a matched-placement comparison for admitted cutoff candidates."""
import argparse
import json
from collections import Counter, defaultdict
from math import log2, isclose
from pathlib import Path
from statistics import mean
from time import perf_counter, process_time

import numpy as np

from analyze_bright_boundary_transfer import paired_intervals
from conditional_residual_retrieval import file_sha, load, save
from coverage_cf_bound import read_steps
from cross_source_rank_roles import bright, key, native
from eval_cutoff_provenance_reader import judgments
from eval_novel_displacement import features
from eval_source_rank_fusion import RRF_K
from ir_metrics import ndcg_at_k
from score_query_fusion_ce import digest


ARMS = ("tenth", "ce", "source", "mean", "agreement", "agreement_swap")
REFERENCE = "allocated_mixed_yuanbao"
DISCOUNTS = [1 / log2(i + 2) for i in range(10)]
NAMES = {"reteco": 1022, "bright": 1384}


def rankings(survivors, entrant, index):
    return survivors[:index] + [entrant] + survivors[index:]


def position_scores(ranks, entrant, survivors):
    contributions = [1 / (RRF_K + ranks[doc]) for doc in survivors + [entrant]]
    changes = [0.] * 10
    for i in reversed(range(9)):
        changes[i] = changes[i + 1] + (DISCOUNTS[i] - DISCOUNTS[i + 1]) * (
            contributions[-1] - contributions[i])
    return changes


def positions(row, full, entrant):
    if entrant is None:
        return dict.fromkeys(ARMS, 9)
    survivors = row["base"][:9]
    ce = {d: i for i, d in enumerate(full["docs"], 1)}
    source = dict(zip(full["docs"], full["retrieval"], strict=True))
    c, s = [position_scores(ranks, entrant, survivors) for ranks in (ce, source)]

    def best(values):
        return max(range(10), key=lambda i: (values[i], i))

    agreement = best([min(a, b) for a, b in zip(c, s, strict=True)])
    return dict(tenth=9, ce=best(c), source=best(s),
                mean=best([a+b for a, b in zip(c, s, strict=True)]),
                agreement=agreement, agreement_swap=agreement)


def freeze(args):
    start, cpu = perf_counter(), process_time()
    root = args.archive
    path = root / "cutoff_provenance_reader_predictions_20261212.json.gz"
    cutoff = load(path)["datasets"]
    n_path = root / "source_rank_fusion_confirmation_predictions_20261212.json.gz"
    b_path = root / "bright_source_rank_fusion_predictions_20261212.json.gz"
    assignment_path = root / "native_crossfit_assignment_20261203.json"
    history_path = root / "evidence_cohort_overlap_20261211.json.gz"
    assignment = json.loads(assignment_path.read_text(encoding="utf-8"))
    if digest(assignment["rows"]) != assignment["sha256"]:
        raise ValueError("The native assignment hash changed")
    used = {key(row) for row in cutoff["reteco"]["rows"]}
    by_component = {key(row): row["component"] for row in assignment["rows"]}
    components = {by_component[k] for k in used}
    history = {key(row): row["panel"] for row in load(history_path)["rows"]}
    reserve = [{"domain": d, "qid": q, "component": by_component[d, q],
                "previous_evidence_panel": history.get((d, q))}
               for d, q in sorted(set(by_component) - used) if by_component[d, q] not in components]
    upstream = {
        "reteco": native(argparse.Namespace(work=args.native_work), load(n_path), features),
        "bright": bright(argparse.Namespace(work=args.bright_work), load(b_path), features),
    }
    panels = {}
    for name, rows in upstream.items():
        source = cutoff[name]
        bank = {key(row): row for row in rows}
        if len(bank) != NAMES[name] or digest(source["rows"]) != source["rows_sha256"]:
            raise ValueError("The reference roster changed")
        out = []
        for row in source["rows"]:
            full = bank[key(row)]
            entrant = row["edits"][REFERENCE]
            slate = row["slates"]["mixed"]
            if (row["base"] != full["base"] or not set(slate) <= set(full["docs"]) - set(row["base"])
                or any(full["docs"][rank - 1] != doc for doc, rank in row["ce"].items())):
                raise ValueError("The original ranking and read slate must match")
            if entrant is not None and entrant not in slate:
                raise ValueError("The incumbent or entrant changed")
            out.append({k: row[k] for k in ("domain", "qid", "base", "component", "corpus_sha256")} |
                       dict(entrant=entrant, slate=slate, positions=positions(row, full, entrant)))
        if len({key(row) for row in out}) != len(bank):
            raise ValueError("Incomplete or repeated predictions")
        panels[name] = out
    save(args.output, dict(panels=panels, panels_sha256=digest(panels), reserve=reserve,
                           sources={p.name: file_sha(p) for p in (path, n_path, b_path, assignment_path, history_path)},
                           cost=dict(wall_seconds=perf_counter()-start, cpu_seconds=process_time()-cpu)))


def score_row(row, gold, steps):
    base = row["base"]
    entrant = row["entrant"]
    orders = dict.fromkeys(ARMS, base)
    if entrant is not None:
        orders = {arm: rankings(base[:9], entrant, row["positions"][arm]) for arm in ARMS}
        swap = orders["tenth"].copy()
        index = row["positions"]["agreement"]
        swap[index], swap[9] = swap[9], swap[index]
        orders["agreement_swap"] = swap
    scores = {a: ndcg_at_k(order, gold) for a, order in orders.items()}
    for order in orders.values():
        if len(set(order)) != 10 or set(order) != set(orders["tenth"]):
            raise ValueError("A placement policy changed the membership")
    exact_bound = shortlist_bound = scores["tenth"]
    entrant_gain = survivor_gain = 0.
    if entrant is not None:
        exact_bound = max(ndcg_at_k(rankings(base[:9], entrant, i), gold) for i in range(10))
        shortlist_bound = max(ndcg_at_k(rankings(base[:9], doc, i), gold)
                              for doc in row["slate"] for i in range(10))
        ideal_dcg = sum(DISCOUNTS[:min(10, len(gold))]) or 1.
        index = row["positions"]["agreement"]
        entrant_gain = (DISCOUNTS[index] - DISCOUNTS[9]) * (entrant in gold) / ideal_dcg
        survivor_gain = sum((DISCOUNTS[i + 1] - DISCOUNTS[i]) * (base[i] in gold)
                            for i in range(index, 9)) / ideal_dcg
        if not isclose(scores["agreement"] - scores["tenth"], entrant_gain + survivor_gain, abs_tol=1e-12):
            raise ValueError("Placement contributions do not sum")
    prefix = None
    if steps:
        prefix = {}
        for k in (3, 5, 10):
            prior = {s for s, docs in steps.items() if docs.intersection(orders["tenth"][:k])}
            after = {s for s, docs in steps.items() if docs.intersection(orders["agreement"][:k])}
            if k == 10 and prior != after:
                raise ValueError("Identical membership changed full coverage")
            prefix[str(k)] = [len(after - prior), len(prior - after), (len(after) - len(prior)) / len(steps)]
    return dict(domain=row["domain"], qid=row["qid"], scores=scores | {"base": ndcg_at_k(base, gold)},
                prefix=prefix, edited=entrant is not None, positions=row["positions"], exact_bound=exact_bound,
                shortlist_bound=shortlist_bound, entrant_gain=entrant_gain, survivor_gain=survivor_gain)


def summary(rows, support, components):
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[row["domain"]].append(i)

    def macro(values):
        return mean(mean(values[i] for i in ids) for ids in groups.values())

    scores = {a: macro([r["scores"][a] for r in rows]) for a in (*ARMS, "base")}
    contrasts = [(a, "tenth") for a in ARMS[1:]] + [("agreement", "agreement_swap"), ("agreement", "mean")]
    values = np.asarray([[r["scores"][a] - r["scores"][b] for a, b in contrasts] for r in rows])
    result = paired_intervals(support, [np.asarray(ids) for ids in groups.values()], values, list(groups),
                              [f"{a}_vs_{b}" for a, b in contrasts], components)
    edited = [r for r in rows if r["edited"]]
    annotated = defaultdict(list)
    for row in rows:
        if row["prefix"] is not None:
            annotated[row["domain"]].append(row["prefix"])
    prefixes = {k: dict(gained=sum(v[k][0] for records in annotated.values() for v in records),
                        lost=sum(v[k][1] for records in annotated.values() for v in records),
                        delta=mean(mean(v[k][2] for v in records) for records in annotated.values()))
                for k in ("3", "5", "10")} if annotated else {}
    return dict(n=len(rows), scores=scores, comparisons=result, edits=len(edited), prefix_steps=prefixes,
                positions={a: dict(sorted(Counter(r["positions"][a]+1 for r in edited).items())) for a in ARMS},
                oracle={k: macro([r[k] - r["scores"]["tenth"] for r in rows])
                        for k in ("exact_bound", "shortlist_bound")},
                movements={k: macro([r[k] for r in rows]) for k in ("entrant_gain", "survivor_gain")})


def score(args):
    start, cpu = perf_counter(), process_time()
    frozen = load(args.predictions)
    if digest(frozen["panels"]) != frozen["panels_sha256"]:
        raise ValueError("The placement decisions changed")
    output = {}
    for name, panel in frozen["panels"].items():
        gold, exclusions, flagged = judgments(args, name, panel)
        steps = ({d: read_steps(args.native_data/d/"qrels_steps_train.txt") for d in gold}
                 if name == "reteco" else {})
        graded, support = [], []
        for row in panel:
            d, q = key(row)
            if exclusions and exclusions[d][q].intersection(row["base"] + row["slate"]):
                raise ValueError("An excluded BRIGHT document entered the study")
            label = gold[d][q]
            graded.append(score_row(row, label, steps.get(d, {}).get(q)))
            support.append(dict(corpus_sha256=row["corpus_sha256"], positive_ids=sorted(label)))
        result = summary(graded, support, [r["component"] for r in panel] if name == "reteco" else None)
        if flagged:
            clean = [i for i, row in enumerate(panel) if key(row) not in flagged]
            if len(clean) != 1377:
                raise ValueError("BRIGHT sensitivity roster changed")
            result["overlap_removed"] = summary([graded[i] for i in clean], [support[i] for i in clean], None)
        output[name] = result | {"rows": graded}
        print(name, result["scores"], result["oracle"], result["movements"], flush=True)
    save(args.output, dict(datasets=output, predictions_sha256=file_sha(args.predictions),
                           cost=dict(wall_seconds=perf_counter()-start, cpu_seconds=process_time()-cpu,
                                     model_calls=0, prompt_tokens=0, gpu_seconds=0, api_cost=0)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    for name, inputs in (("freeze", ("native-work", "bright-work")),
                         ("score", ("predictions", "native-data", "bright-work"))):
        sub = stages.add_parser(name)
        for descriptor in ("archive", "output", *inputs):
            sub.add_argument("--"+descriptor, type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a fresh output path")
    (freeze if args.stage == "freeze" else score)(args)


if __name__ == "__main__":
    main()
