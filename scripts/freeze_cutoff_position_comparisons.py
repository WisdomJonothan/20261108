"""Freeze the paired passage-position factorial on the original edited questions."""
import argparse
from collections import Counter, defaultdict
from math import isfinite
from pathlib import Path
from time import perf_counter

from conditional_residual_retrieval import file_sha, load, save
from cross_source_rank_roles import key
from eval_cutoff_source_comparisons import verify_measurement
from measure_cutoff_source_comparisons import ARMS
from resume_cutoff_provenance_reader import batches
from score_query_fusion_ce import digest


LAYOUTS = ("first","matched_first","last","average")
POLICIES = tuple(f"{a}_{p}" for a in ARMS for p in LAYOUTS)
CONTRASTS = (("same_source_last","same_source_matched_first"),
             ("cross_source_last","cross_source_matched_first"),
             ("same_source_last","pointwise"), ("cross_source_last","pointwise"),
             ("same_source_average","cross_source_average"),
             ("same_source_average","pointwise"), ("cross_source_average","pointwise"),
             ("same_source_matched_first","same_source_first"),
             ("cross_source_matched_first","cross_source_first"))
INTERACTION = ("same_source_last","same_source_matched_first","cross_source_last","cross_source_matched_first")


def indexed(packet):
    rows = packet["rows"]
    if packet["rows_sha256"] != digest(rows):
        raise ValueError("A frozen score bank changed")
    bank = {(r["dataset"],*key(r)):r for r in rows}
    if len(bank) != len(rows):
        raise ValueError("Repeated score-bank question")
    return bank


def verify_schedule(first_lock, last_lock, last, first, matched):
    if set(first_lock["groups"]) != set(last_lock["groups"]):
        raise ValueError("Position swap changed the question groups")
    expected, dimensions = {}, Counter()
    for group, earlier in first_lock["groups"].items():
        later = last_lock["groups"][group]
        for r,s in zip(earlier,later,strict=True):
            if key(r)!=key(s) or r["pairs"]!=s["pairs"]:
                raise ValueError("A paragraph switched role or document identity")
        for arm in ARMS:
            m = [n for r in earlier for n in r["lengths"][arm]]
            n = [v for r in later for v in r["lengths"][arm]]
            for ids in batches(m,24,6144):
                max_a, max_b = [max(p[i] for i in ids) for p in (m,n)]
                dimensions["total_batches"]+=1
                dimensions["last_padded_to_first"]+=max_a > max_b
                if max_b <= max_a:
                    for i in ids:
                        q,j=divmod(i,4)
                        row=earlier[q]
                        k=(row["dataset"],*key(row))
                        doc=row["pairs"][arm][j][0]
                        if first[k]["scores"][arm][doc] != matched[k]["matched_first"][arm][doc]:
                            raise ValueError("An identical-shaped original control was changed")
                    continue
                budget = expected.setdefault((group,arm),[0,0,0])
                budget[0] += len(ids)
                budget[1] += sum(m[i] for i in ids)
                budget[2] += 1
    actual = {(r["group"],r["arm"].removesuffix("_matched_first_replay")):
              [r["calls"],r["tokens"],r["batches"]] for r in last["costs"] if r["arm"].endswith("_matched_first_replay")}
    if expected != actual:
        raise ValueError("The distinct-padding control calls do not match the frozen batch shapes")
    dimensions.update({"first_replayed_batches":sum(v[2] for v in actual.values()),
                       "first_replayed_inputs":sum(v[0] for v in actual.values()),
                       "first_replayed_tokens":sum(v[1] for v in actual.values())})
    return dict(dimensions)


def directional(early,late,reference,parts):
    stats = Counter()
    for a,b in parts:
        x,y,z=early[a]-early[b],late[a]-late[b],reference[a]-reference[b]
        stats["within_pairs"]+=1
        stats["first_ties"]+=x==0
        stats["last_ties"]+=y==0
        stats["strict_reversal"]+=x*y<0
        stats["strict_agreement"]+=x*y>0
        stats["first_agrees_pointwise"]+=x*z>0
        stats["last_agrees_pointwise"]+=y*z>0
        stats["average_agrees_pointwise"]+=(x+y)*z>0
    return stats


def choose(scores, parts, reference, ranks):
    winners=[min(p,key=lambda d:(-scores[d],-reference[d],ranks[d])) for p in parts]
    return winners,min(winners,key=lambda d:(-reference[d],ranks[d]))


def freeze(args):
    start=perf_counter()
    archive=args.archive
    first_lock_path=archive/"cutoff_source_comparison_lock_20261212.json.gz"
    first_path=archive/"cutoff_source_comparison_measurement_20261212.json.gz"
    prior=load(archive/"cutoff_source_comparison_predictions_20261212.json.gz")
    cutoff=load(archive/"cutoff_provenance_reader_predictions_20261212.json.gz")
    pointwise=load(archive/"cutoff_provenance_reader_measurement_20261212.json.gz")
    first_lock,last_lock=load(first_lock_path),load(args.input_lock)
    original,new=load(first_path),load(args.measured)
    first,matched=indexed(original),indexed(new)
    reference=indexed(pointwise)
    if (first_lock["roster_sha256"]!=digest(first_lock["groups"])
        or last_lock["roster_sha256"]!=digest(last_lock["groups"])
        or prior["panels_sha256"]!=digest(prior["panels"])
        or prior["measurement_sha256"]!=file_sha(first_path)
        or new["identity"]["baseline_measurement"]!=file_sha(first_path)
        or new["identity"]["lock"]!=file_sha(args.input_lock)
        or last_lock["baseline_lock_sha256"]!=file_sha(first_lock_path)
        or new["identity"]["target_position"]!="last"):
        raise ValueError("The position and reference score banks are out of alignment")
    if any(original["identity"][k]!=new["identity"][k] for k in
           ("cap","budget","torch","transformers","dtype","gpu","model","tokenizer")):
        raise ValueError("The matched comparison requires the original inference environment")
    verify_measurement(last_lock,matched,[r for r in new["costs"] if r["arm"] in ARMS])
    plan = verify_schedule(first_lock,last_lock,new,first,matched)
    output, stats = {}, {}
    for name,panel in prior["panels"].items():
        orig = cutoff["datasets"][name]
        if orig["rows_sha256"] != digest(orig["rows"]):
            raise ValueError("The reference CE ranks changed")
        ranks = {key(r):r["ce"] for r in orig["rows"]}
        out, audit = [], {a:Counter() for a in ARMS}
        for row in panel:
            record = {k:v for k,v in row.items() if k not in ("choices","winners")}
            choices = {"pointwise":row["choices"]["pointwise"]} | dict.fromkeys(POLICIES)
            winners = {"pointwise":row["winners"]["pointwise"]}
            if row["edited"]:
                q=(name,*key(row))
                point=reference[q]["logits"]
                rr=ranks[key(row)]
                for arm in ARMS:
                    a,b,c=first[q]["scores"][arm],matched[q]["matched_first"][arm],matched[q]["scores"][arm]
                    d={document:(b[document]+c[document])/2 for document in b}
                    for name_,scores in zip(LAYOUTS,(a,b,c,d),strict=True):
                        if set(scores)!=set(d) or not all(map(isfinite,scores.values())):
                            raise ValueError("Incomplete or invalid directional scores")
                        policy=f"{arm}_{name_}"
                        winners[policy],choices[policy]=choose(scores,row["pairs"],point,rr)
                    if choices[f"{arm}_first"]!=row["choices"][arm]:
                        raise ValueError("The archived paired choice did not replay")
                    audit[arm].update(directional(b,c,point,row["pairs"]))
            out.append(record | dict(choices=choices,winners=winners))
        output[name] = out
        stats[name] = {a:dict(v) for a,v in audit.items()}
    save(args.output,dict(panels=output,panels_sha256=digest(output), arms=POLICIES,contrasts=CONTRASTS,
                          interaction=INTERACTION,position_audit=dict(directional_counts=stats,matched_schedule=plan),
                          costs=new["costs"],scoring_wall=new["wall_seconds"],prior_costs=original["costs"],
                          measurement_sha256=file_sha(args.measured),freeze_seconds=perf_counter()-start))
    print(plan,stats,flush=True)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ("archive","input-lock","measured","output"):
        cli.add_argument("--"+name,type=Path,required=True)
    args=cli.parse_args()
    if args.output.exists():
        cli.error("Use a fresh output path")
    freeze(args)


if __name__=="__main__":
    main()
