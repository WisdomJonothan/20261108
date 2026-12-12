"""Cross nomination within candidate sources with selection between sources."""
import argparse
from collections import Counter, defaultdict
import json
from math import isfinite, log
from pathlib import Path
from statistics import mean
from time import perf_counter, process_time

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from analyze_bright_boundary_transfer import paired_intervals
from conditional_residual_retrieval import file_sha, load, save
from coverage_cf_bound import read_steps
from cross_source_rank_roles import key
from eval_cutoff_provenance_reader import judgments
from eval_novel_displacement import labels
from ir_metrics import ndcg_at_k
from score_query_fusion_ce import digest


READERS = ("bge", "yuanbao")
CROSSED = tuple(f"{first}_then_{second}" for first in READERS for second in READERS)
ARMS = (*CROSSED, "calibrated", "sibling_margin", "base")
REF = "yuanbao_then_yuanbao"
CONTRASTS = (("yuanbao_then_bge", REF), ("bge_then_yuanbao", REF),
             ("bge_then_bge", REF), ("calibrated", REF), ("sibling_margin", REF),
             ("sibling_margin", "calibrated"), ("bge_then_bge", "bge_then_yuanbao"))
SOURCE_REF = "allocated_mixed_yuanbao"


def winner_features(row, winners):
    shared, novel = winners["yuanbao"]
    shared_other, novel_other = (next(d for d in pair if d != winner)
                                  for pair, winner in zip(row["pairs"], (shared, novel), strict=True))
    y = row["logits"]
    return [y[shared] - y[novel], log(row["ce"][novel] / row["ce"][shared]),
            (y[shared] - y[shared_other]) - (y[novel] - y[novel_other])]


def prepare(row, logits):
    ce = row["ce"]
    slate = row["slates"]["mixed"]
    new = set(row["novel"])
    pairs = [[d for d in slate if (d in new) == wanted] for wanted in (False, True)]
    if [len(pair) for pair in pairs] != [2, 2] or len(set(slate)) != 4:
        raise ValueError("The intervention requires two different candidates from each source")
    if any(not isfinite(logits[d]) for d in slate):
        raise ValueError("Invalid archived model score")
    priorities = {"bge": lambda d: (ce[d],), "yuanbao": lambda d: (-logits[d], ce[d])}
    winners = {a: [min(pair, key=k) for pair in pairs] for a, k in priorities.items()}
    choices = {f"{a}_then_{b}": min(winners[a], key=priorities[b])
               for a in READERS for b in READERS}
    reference = row["edits"][SOURCE_REF]
    if reference is not None and choices[REF] != reference:
        raise ValueError("The Yuanbao admission reference failed to replay")
    record = {k: row[k] for k in ("domain", "qid", "component", "corpus_sha256", "base")}
    record.update(pairs=pairs, winners=winners, choices=choices, edited=reference is not None,
                  logits={d: logits[d] for d in slate}, ce={d: ce[d] for d in slate})
    return record | {"features": winner_features(record, winners)}


def fit(rows, gold):
    design, y, domains = [], [], []
    for row in rows:
        d, q = key(row)
        shared, novel = row["winners"]["yuanbao"]
        a, b = shared in gold[d][q], novel in gold[d][q]
        if a == b:
            continue
        design.append(row["features"])
        y.append(a)
        domains.append(d)
    domain_counts = Counter(domains)
    weights = np.array([1/domain_counts[d] for d in domains])
    weights /= weights.mean()
    x = np.asarray(design)
    models, info = {}, {}
    for arm, width in (("calibrated", 2), ("sibling_margin", 3)):
        features = x[:, :width]
        transform = StandardScaler().fit(features, sample_weight=weights)
        model = LogisticRegression(C=1, max_iter=200).fit(transform.transform(features), y, sample_weight=weights)
        models[arm] = width, transform, model
        info[arm] = dict(center=transform.mean_.tolist(), scale=transform.scale_.tolist(),
                         coefficients=model.coef_[0].tolist(), intercept=float(model.intercept_[0]))
    return models, dict(fitting_queries=len(rows), informative_pairs=len(y), shared_wins=sum(y),
                        informative_domains=dict(domain_counts), parameters=info)


def predict(rows, models):
    x = np.asarray([r["features"] for r in rows])
    choose = {arm: model.decision_function(transform.transform(x[:, :width])) > 0
              for arm, (width, transform, model) in models.items()}
    out = []
    for i, row in enumerate(rows):
        shared, novel = row["winners"]["yuanbao"]
        choices = row["choices"] | {a: shared if decisions[i] else novel for a, decisions in choose.items()}
        out.append({k: row[k] for k in ("domain", "qid", "base", "pairs", "winners", "component", "corpus_sha256", "edited")}
                   | {"offers": choices, "edits": {a: doc if row["edited"] else None for a, doc in choices.items()}})
    return out


def freeze(args):
    start, cpu = perf_counter(), process_time()
    root = args.archive
    prev_path = root/"cutoff_provenance_reader_predictions_20261212.json.gz"
    measured_path = root/"cutoff_provenance_reader_measurement_20261212.json.gz"
    folds_path = root/"native_crossfit_assignment_20261203.json"
    previous, measured = load(prev_path), load(measured_path)
    assignment = json.loads(folds_path.read_text(encoding="utf-8"))
    if (previous["measurement_sha256"] != file_sha(measured_path)
        or measured["rows_sha256"] != digest(measured["rows"])
        or assignment["sha256"] != digest(assignment["rows"])):
        raise ValueError("Frozen inputs changed")
    fold_map = {key(r): r for r in assignment["rows"]}
    bank = {(r["dataset"], *key(r)): r["logits"] for r in measured["rows"]}
    panels = {}
    for name,bundle in previous["datasets"].items():
        rows = bundle["rows"]
        if digest(rows) != bundle["rows_sha256"]:
            raise ValueError("Frozen cutoff decisions changed")
        panels[name] = [prepare(r, bank[name,*key(r)]) for r in rows]
    native = panels["reteco"]
    groups = defaultdict(list)
    for r in native:
        item = fold_map[key(r)]
        if item["component"] != r["component"]:
            raise ValueError("The shared-support identity changed")
        groups[item["fold"]].append(r)
    gold = labels(native, args.native_data)
    output, training = {"reteco": []}, {}
    native_components = {f: {r["component"] for r in rows} for f, rows in groups.items()}
    with threadpool_limits(limits=2):
        for fold, held in sorted(groups.items()):
            paired = [r for f, rows in groups.items() if f != fold for r in rows]
            if native_components[fold].intersection(r["component"] for r in paired):
                raise ValueError("Fit and evaluation share a component")
            model, record = fit(paired, gold)
            training[str(fold)] = record | {"held_queries": len(held)}
            output["reteco"].extend(predict(held, model))
        model, training["bright_native_only"] = fit(native, gold)
        output["bright"] = predict(panels["bright"], model)
    save(args.output, dict(panels=output, panels_sha256=digest(output), training=training,
                           sources={p.name:file_sha(p) for p in (prev_path, measured_path, folds_path)},
                           cost=dict(wall_seconds=perf_counter()-start, cpu_seconds=process_time()-cpu)))


def grade(row, gold, steps):
    domain, qid = key(row)
    base = row["base"]
    current = base[9]
    if len({*base, *row["pairs"][0], *row["pairs"][1]}) != 14:
        raise ValueError("The exact slate and ten must be disjoint")
    scores, entered, lost, covered = {}, {}, {}, {}
    for arm in ARMS:
        entrant = row["edits"].get(arm)
        order = base
        if entrant is not None:
            if entrant not in row["pairs"][0] + row["pairs"][1]:
                raise ValueError("A rule used a document outside the four candidates")
            order = base[:9] + [entrant]
        scores[arm] = ndcg_at_k(order, gold)
        entered[arm] = int(entrant is not None and entrant in gold)
        lost[arm] = int(entrant is not None and current in gold)
        if steps:
            original = {s for s, docs in steps.items() if docs.intersection(base)}
            final = {s for s,docs in steps.items() if docs.intersection(order)}
            covered[arm] = (len(final-original), len(original-final), (len(final)-len(original))/len(steps))
    oracle = {}
    if row["edited"]:
        for name, winners in (*row["winners"].items(), ("all_four", row["pairs"][0] + row["pairs"][1])):
            oracle[name] = max(ndcg_at_k(base[:9]+[candidate],gold) for candidate in winners)-scores[REF]
    source = {a: int(d in row["pairs"][1]) for a,d in row["offers"].items()} if row["edited"] else {}
    return dict(domain=domain, qid=qid, scores=scores, entered=entered, removed=lost, steps=covered,
                oracle=oracle, novel_source=source,
                changes={a: row["edits"].get(a)!=row["edits"][REF] for a in ARMS})


def report(rows, support, clusters):
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[row["domain"]].append(i)

    def macro(values):
        return mean(mean(values[i] for i in subset) for subset in groups.values())

    annotated_groups = [[i for i in subset if rows[i]["steps"]] for subset in groups.values()]
    annotated_groups = [subset for subset in annotated_groups if subset]
    steps = {a: dict(gained=sum(r["steps"][a][0] for r in rows if r["steps"]),
                     lost=sum(r["steps"][a][1] for r in rows if r["steps"]),
                     change=mean(mean(rows[i]["steps"][a][2] for i in subset) for subset in annotated_groups))
             for a in ARMS} if annotated_groups else {}
    errors = np.array([[r["scores"][a] - r["scores"][b] for a,b in CONTRASTS] for r in rows])
    return dict(queries=len(rows), edits=sum(bool(r["novel_source"]) for r in rows),
                scores={a:macro([r["scores"][a] for r in rows]) for a in ARMS},
                entries={a:sum(r["entered"][a] for r in rows) for a in ARMS},
                losses={a:sum(r["removed"][a] for r in rows) for a in ARMS},
                changed_entrant={a:sum(r["changes"][a] for r in rows) for a in ARMS if a!="base"},
                novel_source={a:sum(r["novel_source"].get(a,0) for r in rows) for a in ARMS if a!="base"},
                oracle={a:macro([r["oracle"].get(a,0.) for r in rows]) for a in (*READERS,"all_four")},
                steps=steps, contrasts=paired_intervals(support, [np.asarray(s) for s in groups.values()],
                    errors, list(groups), [f"{a}_vs_{b}" for a,b in CONTRASTS], clusters))


def score(args):
    start, cpu = perf_counter(), process_time()
    packet = load(args.predictions)
    if digest(packet["panels"]) != packet["panels_sha256"]:
        raise ValueError("The frozen candidate choices changed")
    out = {}
    for name, panel in packet["panels"].items():
        gold, exclusions, flagged = judgments(args, name, panel)
        steps = {d:read_steps(args.native_data/d/"qrels_steps_train.txt") for d in gold} if name=="reteco" else {}
        graded, support = [], []
        for row in panel:
            d,q = key(row)
            if exclusions and exclusions[d][q].intersection(row["base"] + row["pairs"][0] + row["pairs"][1]):
                raise ValueError("A BRIGHT exclusion entered the experiment")
            positive = gold[d][q]
            graded.append(grade(row,positive,steps.get(d,{}).get(q)))
            support.append(dict(corpus_sha256=row["corpus_sha256"],positive_ids=sorted(positive)))
        summary = report(graded,support,[r["component"] for r in panel] if name=="reteco" else None)
        if flagged:
            keep = [i for i,r in enumerate(panel) if key(r) not in flagged]
            if len(keep) != 1377:
                raise ValueError("The overlap sensitivity roster changed")
            summary["overlap_removed"] = report([graded[i] for i in keep],[support[i] for i in keep],None)
        out[name] = summary | {"rows": graded}
        print(name,summary["scores"],summary["oracle"],flush=True)
    save(args.output,dict(datasets=out, predictions_sha256=file_sha(args.predictions),
                          cost=dict(wall_seconds=perf_counter()-start,cpu_seconds=process_time()-cpu,
                                    model_calls=0,prompt_tokens=0,gpu_seconds=0,api_cost=0)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    for stage, inputs in (("freeze",()),("score",("predictions","bright-work"))):
        sub = stages.add_parser(stage)
        for descriptor in ("archive","output","native-data",*inputs):
            sub.add_argument("--"+descriptor,type=Path,required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a fresh output path")
    (freeze if args.stage=="freeze" else score)(args)


if __name__=="__main__":
    main()
