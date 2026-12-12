"""Evaluate the independently read, fixed-size nomination slates."""

import argparse
from collections import defaultdict
from math import isfinite, log, log2
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np

from analyze_bright_boundary_transfer import paired_intervals
from conditional_residual_retrieval import file_sha, load, save
from cross_source_rank_roles import bright_labels, key
from eval_novel_displacement import labels
from ir_metrics import ndcg_at_k
from score_cutoff_provenance_reader import MODEL_SHA, SLATES, TOKENIZER_SHA
from score_query_fusion_ce import digest


READERS = ("bge", "yuanbao")
ARMS = tuple(f"{mode}_{slate}_{reader}" for mode in ("fixed", "allocated")
             for slate in SLATES for reader in READERS)
CONTRASTS = tuple((f"{mode}_{slate}_yuanbao", f"{mode}_{slate}_bge")
                  for mode in ("fixed", "allocated") for slate in SLATES)
CONTRASTS += tuple((f"{mode}_mixed_{reader}", f"{mode}_newcomer_priority_{reader}")
                   for mode in ("fixed", "allocated") for reader in READERS)
CONTRASTS += tuple((f"{mode}_mixed_yuanbao", "base") for mode in ("fixed", "allocated"))
REFERENCE_RANK = 9
DISCOUNT = 1 / log2(REFERENCE_RANK + 2)


def row_options(row, logits):
    score = {"bge": {d:-log(v) for d,v in row["ce"].items()}, "yuanbao": logits}
    incumbent = row["base"][REFERENCE_RANK]
    options = {}
    for slate in SLATES:
        candidates = row["slates"][slate]
        for reader in READERS:
            values = score[reader]
            doc = min(candidates, key=lambda d:(-values[d], row["ce"][d]))
            options[slate, reader] = (doc, values[doc]-values[incumbent])
    return options


def freeze(args):
    start = perf_counter()
    lock, measured = load(args.lock), load(args.measured)
    if (measured["identity"]["lock"] != file_sha(args.lock)
        or measured["identity"]["model"] != MODEL_SHA or measured["identity"]["tokenizer"] != TOKENIZER_SHA
        or digest(lock["datasets"]) != lock["rows_sha256"] or digest(measured["rows"]) != measured["rows_sha256"]):
        raise ValueError("The score bank differs from the original nominated inputs")
    scores = {(r["dataset"],*key(r)):r for r in measured["rows"]}
    if len(scores) != len(measured["rows"]) or len(scores) != sum(map(len,lock["datasets"].values())):
        raise ValueError("Duplicate or missing physical score rows")
    costs = defaultdict(list)
    for r in measured["costs"]:
        costs[r["dataset"]].append(r)
    output = {}
    for dataset, rows in lock["datasets"].items():
        groups = defaultdict(list)
        logical_tokens = dict.fromkeys(SLATES, 0)
        physical_calls = physical_tokens = 0
        for row in rows:
            category = row["domain"]
            measured_row = scores[dataset,*key(row)]
            logits, tokens = measured_row["logits"], measured_row["tokens"]
            doc_ids = set(row["documents"])
            if set(logits) != doc_ids or set(tokens) != doc_ids or not all(map(isfinite, logits.values())):
                raise ValueError("The independent reader must score each selected candidate exactly once")
            physical_calls += len(logits)
            physical_tokens += sum(tokens.values())
            for slate in SLATES:
                logical_tokens[slate] += tokens[row["base"][REFERENCE_RANK]] + sum(tokens[d] for d in row["slates"][slate])
            groups[category].append((row,row_options(row,logits)))
        cost = costs[dataset]
        if physical_calls != sum(r["calls"] for r in cost) or physical_tokens != sum(r["tokens"] for r in cost):
            raise ValueError("Measured document counts and token ledger disagree")
        predicted = []
        for group in groups.values():
            budget = sum(row["fixed_edit"] for row,_ in group)
            options = [(s,r) for s in SLATES for r in READERS]
            winners = {a:set(sorted(range(len(group)), key=lambda i:(-group[i][1][a][1], group[i][0]["qid"]))[:budget])
                       for a in options}
            for i,(row,choices) in enumerate(group):
                edits = {}
                for a in options:
                    name = "_".join(a)
                    doc = choices[a][0]
                    edits["fixed_"+name] = doc if row["fixed_edit"] else None
                    edits["allocated_"+name] = doc if i in winners[a] else None
                predicted.append(row | dict(edits=edits))
        output[dataset] = dict(rows=predicted, rows_sha256=digest(predicted), logical_tokens=logical_tokens,
                               physical_costs=cost)
    save(args.output, dict(datasets=output, measurement_sha256=file_sha(args.measured), lock_sha256=file_sha(args.lock),
                          score_wall_seconds=measured["wall_seconds"], prepare_seconds=lock["elapsed_seconds"],
                          decision_seconds=perf_counter()-start))


def judgments(args, dataset, rows):
    if dataset=="reteco":
        return labels(rows,args.native_data), {}, set()
    return bright_labels(args.bright_work,args.archive,{r["domain"] for r in rows})


def grade(row, gold):
    base = row["base"]
    score = ndcg_at_k(base,gold)
    ideal = sum(1/log2(i+2) for i in range(min(len(gold),10))) or 1.
    discount = DISCOUNT/ideal
    index = int(base[REFERENCE_RANK] in gold)
    novelty = set(row["novel"])
    openings = {s:(int(bool(gold.intersection(docs)))-index)*discount
                for s,docs in (row["slates"] | {"all_outsiders":row["outsiders"]}).items()}
    effects = {}
    for arm,doc in row.get("edits",{}).items():
        if doc is not None:
            slate = next(s for s in SLATES if f"_{s}_" in arm)
            if doc not in row["slates"][slate]:
                raise ValueError("A document outside the fixed reading slate entered")
        relevant = int(doc in gold) if doc is not None else 0
        displaced = index if doc is not None else 0
        effects[arm] = dict(edit=doc is not None, relevant=relevant, displaced=displaced, novel=int(relevant and doc in novelty),
                            gain=(relevant-displaced)*discount, cost=displaced*discount)
    types = {s:sum(d in novelty for d in row["slates"][s]) for s in SLATES}
    return dict(base=score, upper=openings, outcomes=effects, fixed_edit=row["fixed_edit"], novel_slots=types)


def summary(rows, native_task, fixed_only=False, audit=False):
    groups = defaultdict(list)
    for i,r in enumerate(rows):
        groups[r["domain"]].append(i)
    scopes = (*SLATES, "all_outsiders")
    quotas = {d:sum(rows[i]["fixed_edit"] for i in ids) for d,ids in groups.items()}

    def macro(seq):
        return mean(mean(seq[i] for i in ids) for ids in groups.values())

    baseline = macro([r["base"] for r in rows])
    bound = {name:dict(fixed=macro([r["upper"][name]*r["fixed_edit"] for r in rows]),
                       allocated=mean(sum(sorted((rows[i]["upper"][name] for i in ids),
                                                 reverse=True)[:quotas[d]])/len(ids) for d,ids in groups.items()))
             for name in scopes}
    out = dict(n=len(rows), quotas=quotas, baseline=baseline, oracle=bound,
               actual_novel_counts={s:sum(r["novel_slots"][s] for r in rows) for s in SLATES},
               provenance_shortfalls={s:sum(r["novel_slots"][s] != limit for r in rows)
                                      for s,limit in zip(SLATES,(4,2),strict=True)})
    if audit:
        return out
    choices = [a for a in ARMS if not fixed_only or a.startswith("fixed_")]
    contrasts = [(a,b) for a,b in CONTRASTS if a in choices]
    all_gains = {a:[r["outcomes"][a]["gain"] for r in rows] for a in choices} | {"base":[0.0]*len(rows)}
    measured = {}
    for a in choices:
        if any(sum(rows[i]["outcomes"][a]["edit"] for i in ids) != quotas[d] for d,ids in groups.items()):
            raise ValueError("A reader exceeded or did not meet the original domain edit budget")
        evidence = [r["outcomes"][a] for r in rows]
        removal = macro([r["cost"] for r in evidence])
        measured[a] = dict(score=baseline+macro(all_gains[a]), admitted=sum(r["relevant"] for r in evidence),
                           lost=sum(r["displaced"] for r in evidence), relevant_newcomers=sum(r["novel"] for r in evidence),
                           gain_from_entries=macro(all_gains[a])+removal, loss_from_removals=removal)
    deltas = np.column_stack([np.asarray(all_gains[a])-np.asarray(all_gains[b]) for a,b in contrasts])
    out.update(scores=measured, intervals=paired_intervals(
        rows, [np.asarray(v) for v in groups.values()], deltas, list(groups), [f"{a}_vs_{b}" for a,b in contrasts],
        [r["component"] for r in rows] if native_task else None))
    return out


def evaluate(args, audit):
    start = perf_counter()
    packet = load(args.source)
    if audit:
        if digest(packet["datasets"]) != packet["rows_sha256"]:
            raise ValueError("Frozen slate roster changed")
        panels = packet["datasets"]
    else:
        panels = {}
        for name,b in packet["datasets"].items():
            if digest(b["rows"]) != b["rows_sha256"]:
                raise ValueError("Frozen cutoff actions changed")
            panels[name] = b["rows"]
    reports = {}
    for name,rows in panels.items():
        gold, exclusions, overlap = judgments(args,name,rows)
        graded = []
        for row in rows:
            d,q = key(row)
            if name == "bright" and exclusions[d][q].intersection(row["base"] + row["outsiders"]):
                raise ValueError("An excluded BRIGHT document entered the fixed pool")
            positive = gold[d][q]
            lineage = dict(component=row["component"]) if name=="reteco" else dict(
                corpus_sha256=row["corpus_sha256"], positive_ids=sorted(positive))
            graded.append(dict(domain=d, qid=q,overlap=(d,q) in overlap) | lineage | grade(row,positive))
        full = summary(graded,name=="reteco",audit=audit)
        clean = None
        if name=="bright":
            matched = [r for r in graded if not r["overlap"]]
            if len(matched) != 1377:
                raise ValueError("Unexpected BRIGHT overlap sensitivity size")
            clean = summary(matched,False,fixed_only=True,audit=audit)
        reports[name] = dict(full=full, overlap_removed_fixed=clean,
                             rows=[{k:v for k,v in r.items() if k!="positive_ids"} for r in graded])
        print(name,full["oracle"] if audit else full["scores"],flush=True)
    out = dict(results=reports,source_sha256=file_sha(args.source),analysis_seconds=perf_counter()-start)
    if not audit:
        out.update(costs={name:{k:b[k] for k in ("logical_tokens","physical_costs")} for name,b in packet["datasets"].items()},
                   wall_seconds=packet["score_wall_seconds"],decision_seconds=packet["decision_seconds"])
    save(args.output,out)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="stage",required=True)
    for stage, names in (("freeze",("lock","measured")),("oracle",("source","native-data","bright-work","archive")),
                         ("score",("source","native-data","bright-work","archive"))):
        p = sub.add_parser(stage)
        for f in (*names,"output"):
            p.add_argument("--"+f,type=Path,required=True)
    args=cli.parse_args()
    if args.output.exists():
        cli.error("Use a fresh output path")
    if args.stage=="freeze":
        freeze(args)
    else:
        evaluate(args,args.stage=="oracle")


if __name__=="__main__":
    main()
