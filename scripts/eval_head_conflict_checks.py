"""Test the incremental value of temporal conflict at an equal reading budget."""

import argparse
from collections import Counter,defaultdict
from pathlib import Path
from time import perf_counter

from conditional_residual_retrieval import file_sha,load,save
from eval_head_action_access import choices,evaluations,training_examples,two_candidates
from eval_head_pair_consistency import keys
from eval_head_query_gate import NATIVE,fit_model,read_native_domain,verify_isolation
from score_head_conflict_checks import INSTRUCTIONS
from score_query_fusion_ce import digest


FEATURES = {
    "support":("support",),
    "time_conflict":("support","time_conflict"),
    "entity_conflict":("support","entity_conflict"),
}
ARMS=("prior",*FEATURES)
CONTRASTS=(("time_conflict","entity_conflict"),("time_conflict","prior"),("time_conflict","base"),
           ("time_conflict","support"),("support","prior"),("entity_conflict","prior"))


def inputs(args, instructions=INSTRUCTIONS):
    source,previous,reference,measured=(load(getattr(args,k)) for k in ("pair_scores","prior_gate","prior_action","measured"))
    if (digest(source["rows"])!=source["rows_sha256"] or digest(previous["rows"])!=previous["rows_sha256"]
        or reference["digest"]!=digest([reference["runs"][k] for k in ("panel_holdout","unseen_domain")])
        or reference["source_sha256"]!=file_sha(args.pair_scores) or reference["previous_sha256"]!=file_sha(args.prior_gate)):
        raise ValueError("The baseline must be the frozen two-candidate action experiment")
    if (digest(measured["rows"])!=measured["rows_sha256"] or
        measured["lock_sha256"]!=source["identity"]["lock_sha256"]):
        raise ValueError("The measured conflict inputs must use the original reader fixture")
    if len(measured["rows"])!=659 or len(source["rows"])!=659:
        raise ValueError("Expected all 659 measured topics")
    book={keys(r):r for r in measured["rows"]}
    if len(book)!=659:
        raise ValueError("Repeated measured query")
    for row in source["rows"]:
        observed=book[keys(row)]
        if observed["docs"]!=row["base"][:3] or set(observed["logits"])!=set(instructions):
            raise ValueError("A measured document or judgment role changed")
        if any(len(v)!=3 for v in observed["logits"].values()):
            raise ValueError("A head document lacks a score")
    counts=Counter()
    for c in measured["costs"]:
        if set(c["by_arm"])!=set(instructions) or any(
            a["calls"]!=3*c["queries"] for a in c["by_arm"].values()):
            raise ValueError("Unexpected number of physical judgments per role")
        counts[c["panel"]]+=c["queries"]
    if counts!=Counter(r["panel"] for r in source["rows"]):
        raise ValueError("Per-query ledger and inference roster do not match")
    return source,reference,measured,two_candidates(args.archive,source,previous["rows"]),book


def add_features(row,book,names):
    scores=book[keys(row)]["logits"]
    features={}
    for i,x in row["features"].items():
        gaps=[]
        for name in names:
            a,b=scores[name][0],scores[name][i]
            gaps.append(b-a if name=="support" else a-b)
        features[i]=[*x,*gaps]
    return row | {"features":features}


def freeze(args):
    started=perf_counter()
    source,old,measured,rows,book=inputs(args)
    arms={arm:[add_features(r,book,names) for r in rows] for arm,names in FEATURES.items()}
    results,fits,audit=fit_policies(args,old,rows,arms)
    save(args.output,dict(runs=results,rows_sha256=digest(results),fit=fits,manifests=source["manifests"],
                          measured_sha256=file_sha(args.measured),original_action_sha256=file_sha(args.prior_action),
                          support_audit_sha256=audit,measurement_costs=measured["costs"],
                          freeze_seconds=perf_counter()-started))
    print("Frozen all support and conflict policies",flush=True)


def fit_policies(args,old,rows,arms):
    audit=verify_isolation(args,rows)
    gold={}
    for d in {r["domain"] for r in rows if r["panel"] in NATIVE}:
        gold |= {(d,str(q)):labels for q,labels in read_native_domain(args.data_root,d).items()}
    routing={NATIVE[0]:NATIVE[1],NATIVE[1]:NATIVE[0],"musique":"pooled_train","multihop_news":"pooled_train"}
    results={}
    fits={}
    for mode in ("panel_holdout","unseen_domain"):
        original={keys(r):r for r in old["runs"][mode]}
        out={keys(r):{k:r[k] for k in ("domain","qid","panel","base","quota")} |
             dict(slots={"prior":original[keys(r)]["slots"]["all_both"]}) for r in rows}
        for arm,shaped in arms.items():
            groups=defaultdict(list)
            for r in shaped:
                groups[r["panel"],r["domain"]].append(r)
            train={p:training_examples([r for r in shaped if r["panel"]==p]) for p in NATIVE}
            train["pooled_train"]=train[NATIVE[0]]+train[NATIVE[1]]
            by_fit={}
            for (panel,domain),local in groups.items():
                training=routing[panel]
                excluded=domain if mode=="unseen_domain" and panel in NATIVE else None
                identity=(training,excluded)
                if identity not in by_fit:
                    population=[r for r in train[training] if r["domain"]!=excluded]
                    by_fit[identity]=fit_model(population,gold)
                for decision in choices(local,by_fit[identity]):
                    out[keys(decision)]["slots"][arm]=decision["slots"]["all_both"]
            fits[f"{mode}/{arm}"]={f"{p}/{d}":f[3] for (p,d),f in by_fit.items()}
        checks=defaultdict(Counter)
        records=list(out.values())
        for r in records:
            c=checks[r["panel"],r["domain"]]
            c["quota"]+=r["quota"]
            for a,i in r["slots"].items():
                c[a]+=bool(i)
        if any(any(v!=c["quota"] for v in c.values()) for c in checks.values()):
            raise ValueError("Reading variants changed the domain edit counts")
        results[mode]=records
    return results,fits,audit


def measurement_ledger(rows,roles=INSTRUCTIONS):
    output={}
    for role in roles:
        costs=[r["by_arm"][role] for r in rows]
        questions=sum(r["queries"] for r in rows)
        seconds=sum(a["seconds"] for a in costs)
        tokens=sum(a["tokens"] for a in costs)
        output[role]=dict(queries=questions,model_calls=sum(a["calls"] for a in costs),prompt_tokens=tokens,
                          seconds=seconds,seconds_per_query=seconds/questions,tokens_per_query=tokens/questions,
                          throughput=questions/seconds,gpu_hours_per_1000=seconds/questions/3.6,
                          peak_allocated=max(a["peak_allocated_mib"] for a in costs),
                          peak_reserved=max(a["peak_reserved_mib"] for a in costs))
    return output


def score(args):
    start=perf_counter()
    packet=load(args.predictions)
    if digest(packet["runs"])!=packet["rows_sha256"]:
        raise ValueError("The frozen alternative head judgments changed")
    out=evaluate_policies(args,packet,ARMS,CONTRASTS)
    costs=defaultdict(list)
    for r in packet["measurement_costs"]:
        costs[r["panel"]].append(r)
    save(args.output,dict(results=out,cost={p:measurement_ledger(r) for p,r in costs.items()},
                          prediction_sha256=file_sha(args.predictions),trial_wall_seconds=perf_counter()-start,
                          freeze_seconds=packet["freeze_seconds"],paid_api_calls=0))


def evaluate_policies(args,packet,arms,contrasts):
    out={}
    for mode,rows in packet["runs"].items():
        by=defaultdict(list)
        for r in rows:
            by[r["panel"]].append(r)
        out[mode]={}
        for p,bucket in by.items():
            if mode=="unseen_domain" and p not in NATIVE:
                out[mode][p]=out["panel_holdout"][p]
            else:
                out[mode][p]=evaluations(bucket,packet["manifests"][p],args,arms=arms,contrasts=contrasts)
            print(mode,p,out[mode][p]["scores"],flush=True)
    return out


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    sub=cli.add_subparsers(dest="stage",required=True)
    for mode,run,paths in (
        ("freeze",freeze,("pair-scores","prior-gate","prior-action","measured","archive","data-root")),
        ("score",score,("predictions","archive","data-root","external")),
    ):
        p=sub.add_parser(mode)
        for f in (*paths,"output"):
            p.add_argument("--"+f,type=Path,required=True)
        p.set_defaults(run=run)
    args=cli.parse_args()
    if args.output.exists():
        cli.error("Use a fresh result path")
    args.run(args)


if __name__=="__main__":
    main()
