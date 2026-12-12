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
from coverage_cf_bound import read_steps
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
    panels = lock["datasets"] if args.dataset is None else {args.dataset:lock["datasets"][args.dataset]}
    scores = {(r["dataset"],*key(r)):r for r in measured["rows"]}
    if len(scores) != len(measured["rows"]) or len(scores) != sum(map(len,panels.values())):
        raise ValueError("Duplicate or missing physical score rows")
    costs = defaultdict(list)
    for r in measured["costs"]:
        costs[r["dataset"]].append(r)
    output = {}
    for dataset, rows in panels.items():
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


def step_movements(root, rows):
    paths = {d:root/d/"qrels_steps_train.txt" for d in {r["domain"] for r in rows}}
    steps = {d:read_steps(path) for d,path in paths.items()}
    totals = defaultdict(list)
    components = defaultdict(list)
    for row in rows:
        d,q = key(row)
        annotation = steps[d].get(q)
        if not annotation:
            continue
        first_nine = set(row["base"][:REFERENCE_RANK])
        unfilled = {s for s,documents in annotation.items() if not first_nine.intersection(documents)}
        incumbent = row["base"][REFERENCE_RANK]
        covered = {s for s in unfilled if incumbent in annotation[s]}
        scores = {}
        for arm,doc in row["edits"].items():
            incoming = {s for s in unfilled if doc in annotation[s]} if doc is not None else covered
            scores[arm] = (len(incoming-covered),len(covered-incoming))
        totals[d].append((len(annotation),len(annotation)-len(unfilled)+len(covered),scores))
        components[d].append(row["component"])
    baseline = mean(mean(base/n for n,base,_ in group) for group in totals.values())
    outcome = {}
    for arm in ARMS:
        gains = [v[2][arm] for group in totals.values() for v in group]
        delta = mean(mean((r[arm][0]-r[arm][1])/n for n,_,r in group) for group in totals.values())
        outcome[arm] = dict(new_steps=sum(a for a,b in gains), lost_steps=sum(b for a,b in gains),
                            macro_coverage=baseline+delta, macro_change=delta)
    contrasts = (("allocated_mixed_yuanbao","allocated_mixed_bge"),
                 ("allocated_mixed_yuanbao","allocated_newcomer_priority_yuanbao"))
    values, groups, source_components = [], [], []
    for domain, group in totals.items():
        groups.append(np.arange(len(values),len(values)+len(group)))
        for n,_,scores in group:
            values.append([(scores[a][0]-scores[a][1]-scores[b][0]+scores[b][1])/n for a,b in contrasts])
        source_components.extend(components[domain])
    intervals = paired_intervals([{}]*len(values),groups,np.asarray(values),list(totals),
                                 [f"{a}_vs_{b}" for a,b in contrasts],source_components)
    return dict(annotated_queries=sum(map(len,totals.values())), baseline=baseline, arms=outcome,
                intervals=intervals, source_sha256={d:file_sha(path) for d,path in paths.items()})


def step_oracle(args):
    packet = load(args.source)
    if digest(packet["datasets"]) != packet["rows_sha256"]:
        raise ValueError("Frozen slate roster changed")
    rows = packet["datasets"]["reteco"]
    gold = labels(rows,args.native_data)
    paths = {d:args.native_data/d/"qrels_steps_train.txt" for d in gold}
    steps = {d:read_steps(p) for d,p in paths.items()}
    by = defaultdict(list)
    for row in rows:
        domain,qid = key(row)
        annotation = steps[domain].get(qid,{})
        first_nine = set(row["base"][:REFERENCE_RANK])
        incumbent = row["base"][REFERENCE_RANK]
        unique = [docs for docs in annotation.values() if incumbent in docs and not docs.intersection(first_nine)]
        relevant = gold[domain][qid]
        ideal = sum(1/log2(i+2) for i in range(min(len(relevant),10))) or 1.
        prior = int(incumbent in relevant)
        slates = {}
        for slate, docs in (row["slates"] | {"all_outsiders":row["outsiders"]}).items():
            allowed = [d for d in docs if all(d in step for step in unique)]
            score = (int(bool(relevant.intersection(docs)))-prior)*DISCOUNT/ideal
            best = (int(bool(relevant.intersection(allowed)))-prior)*DISCOUNT/ideal if allowed else None
            slates[slate] = dict(unrestricted=score, step_preserving=best)
        by[domain].append(dict(qid=qid, annotated=bool(annotation), stages_to_preserve=len(unique),
                               fixed=row["fixed_edit"], slates=slates))
    summary_by = {}
    for slate in (*SLATES,"all_outsiders"):
        unrestricted, protected = [], []
        shortfalls = {}
        excluded_fixed = 0
        for d, group in by.items():
            quota = sum(r["fixed"] for r in group)
            values = [r["slates"][slate] for r in group]
            safe = sorted((v["step_preserving"] for v in values if v["step_preserving"] is not None),reverse=True)
            unrestricted.append(sum(sorted((v["unrestricted"] for v in values),reverse=True)[:quota])/len(group))
            if len(safe)<quota:
                shortfalls[d] = quota-len(safe)
            else:
                protected.append(sum(safe[:quota])/len(group))
            excluded_fixed += sum(r["fixed"] and r["slates"][slate]["step_preserving"] is None for r in group)
        summary_by[slate] = dict(unrestricted=mean(unrestricted), safe=mean(protected) if not shortfalls else None,
                                 quota_shortfalls=shortfalls, fixed_edits_with_no_safe_candidate=excluded_fixed)
    save(args.output,dict(n=len(rows), annotated=sum(r["annotated"] for group in by.values() for r in group),
                          queries_with_unique_incumbent_step=sum(bool(r["stages_to_preserve"]) for g in by.values() for r in g),
                          oracle=summary_by, rows=dict(by), source_sha256=file_sha(args.source),
                          step_sha256={d:file_sha(p) for d,p in paths.items()},
                          model_calls=0, prompt_tokens=0, gpu_seconds=0, paid_api_calls=0))
    print(summary_by,flush=True)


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
        if name=="reteco" and not audit:
            reports[name]["step_coverage"] = step_movements(args.native_data,rows)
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
                         ("step-oracle",("source","native-data")),
                         ("score",("source","native-data","bright-work","archive"))):
        p = sub.add_parser(stage)
        for f in (*names,"output"):
            p.add_argument("--"+f,type=Path,required=True)
        if stage=="freeze":
            p.add_argument("--dataset",choices=("reteco","bright"))
    args=cli.parse_args()
    if args.output.exists():
        cli.error("Use a fresh output path")
    if args.stage=="freeze":
        freeze(args)
    elif args.stage=="step-oracle":
        step_oracle(args)
    else:
        evaluate(args,args.stage=="oracle")


if __name__=="__main__":
    main()
