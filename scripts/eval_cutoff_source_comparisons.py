"""Apply paired cutoff scores without changing the edited questions or tenth slots."""
import argparse
from collections import defaultdict
from math import isfinite, isclose
from pathlib import Path
from statistics import mean
from time import perf_counter, process_time

import numpy as np

from analyze_bright_boundary_transfer import paired_intervals
from conditional_residual_retrieval import file_sha, load, save
from coverage_cf_bound import read_steps
from cross_source_rank_roles import key
from eval_cutoff_provenance_reader import judgments
from ir_metrics import ndcg_at_k
from measure_cutoff_source_comparisons import ARMS, EDITED_COUNTS
from score_query_fusion_ce import digest


REFERENCE = "pointwise"
CONTRASTS = (("same_source","cross_source"), ("same_source",REFERENCE), ("cross_source",REFERENCE))


def verify_measurement(lock, bank, summaries):
    rows = {(p["dataset"],*key(p)):p for group in lock["groups"].values() for p in group}
    if set(rows) != set(bank) or len(rows) != sum(EDITED_COUNTS.values()):
        raise ValueError("The scoring bank must contain all originally edited topics")
    costs = {(c["group"],c["arm"]):c for c in summaries}
    if len(costs) != len(lock["groups"])*len(ARMS):
        raise ValueError("The inference ledger lost or repeated a group")
    for group, local in lock["groups"].items():
        for a in ARMS:
            ledger = costs[group,a]
            lengths = [length for p in local for length in p["lengths"][a]]
            if (ledger["queries"] != len(local) or ledger["calls"] != 4*len(local)
                or ledger["tokens"] != sum(lengths) or ledger["max_tokens"] != max(lengths)):
                raise ValueError("Input ledger and the frozen tokens disagree")
    for q, row in rows.items():
        scores = bank[q]["scores"]
        if set(scores)!=set(ARMS) or any(
            set(scores[a])!={d for d,_ in row["pairs"][a]} or not all(map(isfinite,scores[a].values())) for a in ARMS
        ):
            raise ValueError("The scores do not cover both paired directions for every candidate")


def freeze(args):
    start = perf_counter()
    m = load(args.measured)
    lock = load(args.input_lock)
    original = load(args.selection)
    prior = load(args.prior)
    cutoff = load(args.cutoff)
    if (m["rows_sha256"] != digest(m["rows"]) or m["identity"]["lock"] != file_sha(args.input_lock)
        or lock["roster_sha256"] != digest(lock["groups"])
        or original["panels_sha256"] != digest(original["panels"])
        or lock["selection_sha256"] != file_sha(args.selection) or lock["cutoff_sha256"] != file_sha(args.cutoff)
        or original["sources"][args.prior.name] != file_sha(args.prior)):
        raise ValueError("A prior prediction or paired inference input changed")
    observed = {(r["dataset"],*key(r)):r for r in m["rows"]}
    if len(observed) != len(m["rows"]):
        raise ValueError("Repeated paired comparison score records")
    verify_measurement(lock, observed, m["costs"])
    original_scores = {(r["dataset"],*key(r)):r["logits"] for r in prior["rows"]}
    if prior["rows_sha256"] != digest(prior["rows"]):
        raise ValueError("The reference pointwise scores changed")
    panels = {}
    for name,rows in original["panels"].items():
        out = []
        source = cutoff["datasets"][name]
        if source["rows_sha256"] != digest(source["rows"]):
            raise ValueError("The saved CE preferences changed")
        ce = {key(r):r["ce"] for r in source["rows"]}
        for row in rows:
            rec = {k:row[k] for k in ("domain","qid","component","base","corpus_sha256","edited","pairs")}
            q = (name,*key(row))
            choices = {REFERENCE:row["edits"]["yuanbao_then_yuanbao"]}
            winners = {REFERENCE:row["winners"]["yuanbao"]}
            if row["edited"]:
                margins = observed[q]["scores"]
                reference = original_scores[q]
                rank = ce[key(row)]
                for arm in ARMS:
                    winners[arm] = [min(pair,key=lambda d:(-margins[arm][d],-reference[d],rank[d]))
                                    for pair in row["pairs"]]
                    choices[arm] = min(winners[arm],key=lambda d:(-reference[d],rank[d]))
            else:
                if q in observed:
                    raise ValueError("A question outside the original edit mask was read")
                choices.update(dict.fromkeys(ARMS))
            out.append(rec | dict(choices=choices,winners=winners))
        panels[name] = out
    save(args.output,dict(panels=panels,panels_sha256=digest(panels),costs=m["costs"],scoring_wall=m["wall_seconds"],
                          measurement_sha256=file_sha(args.measured), freeze_seconds=perf_counter()-start))


def grade(row, gold, steps):
    base = row["base"]
    scores = {"original":ndcg_at_k(base,gold)}
    evidence, changed, accuracy = {}, {}, {}
    step_delta = {}
    old = row["choices"][REFERENCE]
    for a,doc in row["choices"].items():
        if (doc is not None) != row["edited"] or doc is not None and doc not in row["pairs"][0]+row["pairs"][1]:
            raise ValueError("Invalid nomination or edit mask")
        final = base if doc is None else base[:9]+[doc]
        scores[a] = ndcg_at_k(final,gold)
        changed[a] = doc != old
        evidence[a] = int(doc is not None and doc in gold)
        if row["edited"]:
            accuracy[a] = [int(winner in gold) for winner,pair in zip(row["winners"][a],row["pairs"],strict=True)
                           if sum(d in gold for d in pair)==1]
        if steps:
            old_steps = {s for s,docs in steps.items() if docs.intersection(base)}
            new_steps = {s for s,docs in steps.items() if docs.intersection(final)}
            step_delta[a] = (len(new_steps-old_steps),len(old_steps-new_steps),(len(new_steps)-len(old_steps))/len(steps))
    return dict(domain=row["domain"],qid=row["qid"],scores=scores,changed=changed,evidence=evidence,
                informative_pairs=accuracy,steps=step_delta,edited=row["edited"],
                lost=int(row["edited"] and base[9] in gold))


def summarize(rows, support, clusters, arms=ARMS, contrasts=CONTRASTS, interaction=None):
    groups = defaultdict(list)
    for i,row in enumerate(rows):
        groups[row["domain"]].append(i)

    def macro(values):
        return mean(mean(values[i] for i in ids) for ids in groups.values())

    scores = {a:macro([r["scores"][a] for r in rows]) for a in (REFERENCE,*arms,"original")}
    data = np.asarray([[r["scores"][a]-r["scores"][b] for a,b in contrasts] for r in rows])
    labels = [f"{a}_vs_{b}" for a,b in contrasts]
    if interaction is not None:
        a,b,c,d = interaction
        effects = [r["scores"][a]-r["scores"][b]-r["scores"][c]+r["scores"][d] for r in rows]
        data = np.column_stack((data,effects))
        labels.append("source_by_position")
    intervals = paired_intervals(support,[np.asarray(ids) for ids in groups.values()],data,list(groups),labels,clusters)
    annotations = [[i for i in g if rows[i]["steps"]] for g in groups.values()]
    step = {a:dict(gained=sum(r["steps"][a][0] for r in rows if r["steps"]),
                   lost=sum(r["steps"][a][1] for r in rows if r["steps"]),
                   change=mean(mean(rows[i]["steps"][a][2] for i in g) for g in annotations if g))
            for a in (REFERENCE,*arms)} if any(annotations) else {}
    acc = {a:[v for r in rows for v in r["informative_pairs"].get(a,[])] for a in (REFERENCE,*arms)}
    return dict(queries=len(rows),edits=sum(r["edited"] for r in rows),scores=scores,paired=intervals,
                admissions={a:sum(r["evidence"][a] for r in rows) for a in (REFERENCE,*arms)},
                changed={a:sum(r["changed"][a] for r in rows) for a in arms},
                losses=sum(r["lost"] for r in rows),steps=step,
                within_source={a:dict(correct=sum(v), informative=len(v)) for a,v in acc.items()})


def score(args):
    start, cpu = perf_counter(),process_time()
    packet = load(args.predictions)
    old = load(args.archive/"cutoff_provenance_reader_results_20261212.json.gz")
    if packet["panels_sha256"] != digest(packet["panels"]):
        raise ValueError("Frozen choices changed")
    out = {}
    arms = packet.get("arms", ARMS)
    contrasts = packet.get("contrasts", CONTRASTS)
    interaction = packet.get("interaction")
    old_pair = load(args.archive/"cutoff_source_comparison_results_20261212.json.gz") if "arms" in packet else None
    for name,panel in packet["panels"].items():
        gold,exclusions,flags = judgments(args,name,panel)
        previous = {key(r):r for r in old["results"][name]["rows"]}
        paired_prior = {key(r):r["scores"] for r in old_pair["datasets"][name]["rows"]} if old_pair else {}
        step_labels = {d:read_steps(args.native_data/d/"qrels_steps_train.txt") for d in gold} if name=="reteco" else {}
        graded, support = [], []
        for row in panel:
            d,q = key(row)
            g = gold[d][q]
            if exclusions and exclusions[d][q].intersection(row["base"]+row["pairs"][0]+row["pairs"][1]):
                raise ValueError("A BRIGHT exclusion entered the frozen candidate set")
            result = grade(row,g,step_labels.get(d,{}).get(q))
            archive = previous[d,q]
            hist = archive["outcomes"]["allocated_mixed_yuanbao"]
            if hist["edit"] != row["edited"] or not isclose(archive["base"]+hist["gain"],
                                                            result["scores"][REFERENCE],abs_tol=1e-12):
                raise ValueError("Archived pointwise reference was not reproduced")
            if paired_prior and any(result["scores"][f"{arm}_first"] != paired_prior[d,q][arm] for arm in ARMS):
                raise ValueError("The target-first ranking did not match the original paired experiment")
            graded.append(result)
            support.append(dict(corpus_sha256=row["corpus_sha256"],positive_ids=sorted(g)))
        summary = summarize(graded,support,[r["component"] for r in panel] if name=="reteco" else None,arms,contrasts,interaction)
        if flags:
            keep = [i for i,r in enumerate(panel) if key(r) not in flags]
            if len(keep)!=1377:
                raise ValueError("BRIGHT overlap roster drifted")
            summary["overlap_removed"] = summarize([graded[i] for i in keep],[support[i] for i in keep],None,arms,contrasts,interaction)
        out[name] = summary | {"rows":graded}
        print(name,summary["scores"],summary["within_source"],flush=True)
    save(args.output,dict(datasets=out, costs=packet["costs"], scoring_wall=packet["scoring_wall"],
                          predictions_sha256=file_sha(args.predictions),
                          evaluation_seconds=perf_counter()-start,cpu_seconds=process_time()-cpu,
                          position_audit=packet.get("position_audit")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage",required=True)
    definitions = {"freeze":("input-lock","measured","selection","prior","cutoff"),
                   "score":("archive","predictions","native-data","bright-work")}
    for stage,keys in definitions.items():
        sub = stages.add_parser(stage)
        for name in (*keys,"output"):
            sub.add_argument("--"+name,type=Path,required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a fresh output path")
    (freeze if args.stage=="freeze" else score)(args)


if __name__=="__main__":
    main()
