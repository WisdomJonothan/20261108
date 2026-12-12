"""Cross which queries can be edited with which top-three challenger can win."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np

from analyze_bright_boundary_transfer import paired_intervals
from conditional_residual_retrieval import file_sha, load, save
from eval_full_head_evidence_budget import evaluation_labels
from eval_head_pair_consistency import evidence, keys
from eval_head_query_gate import (
    NATIVE, candidate_features, fit_model, rank_discount, read_native_domain, reader_locks, verify_isolation,
)
from ir_metrics import ndcg_at_k
from score_query_fusion_ce import digest


ARMS = ("direct","previous_gate","fixed","same_queries_both","eligible_both","all_both","all_pointwise")
CONTRASTS = (
    ("all_both","fixed"), ("all_both","base"), ("all_both","direct"), ("all_both","eligible_both"),
    ("eligible_both","fixed"), ("same_queries_both","fixed"), ("all_both","previous_gate"),
)


def two_candidates(archive,packet,previous):
    locks=reader_locks(archive,packet)
    previous_by={keys(r):r for r in previous}
    rows=[]
    for r in packet["rows"]:
        q=keys(r)
        old=previous_by[q]
        if r["base"]!=old["base"] or r["slots"]["direct"]!=old["slot"]:
            raise ValueError("The older fixed-entrant gate must use the same source scores")
        features={i:candidate_features(r,locks[q],i,evidence(r["probabilities"])) for i in (1,2)}
        rows.append({k:r[k] for k in ("panel","domain","qid","base")} |
                    dict(old=old["slot"],quota=old["linked"],features=features,
                         control=(old["actions"]["mean_layout"],old["actions"]["calibrated"])))
    return rows


def training_examples(rows):
    return [{k:r[k] for k in ("domain","qid","base")} | dict(slot=i,x=r["features"][i])
            for r in rows for i in (1,2)]


def pick(allowed,utility,quota):
    best=sorted(allowed,key=lambda i:(-utility[i][1],i))[:quota]
    if len(best)!=quota:
        raise ValueError("The decision rule cannot fill the fixed quota")
    return {i:utility[i][0] for i in best}


def choices(rows,fit):
    scale,full,_,_ = fit
    matrix=np.asarray([r["features"][i] for r in rows for i in (1,2)])
    values=((full.predict_proba(scale.transform(matrix))@full.classes_).reshape(-1,2)
            * np.asarray([rank_discount(i) for i in (1,2)]))
    best=np.argmax(values,axis=1)
    both={i:(int(j+1),float(values[i,j])) for i,j in enumerate(best)}
    eligible=[i for i,r in enumerate(rows) if r["old"]]
    fixed={i:(rows[i]["old"],float(values[i,rows[i]["old"]-1])) for i in eligible}
    quota=sum(r["quota"] for r in rows)
    fixed_chosen=pick(eligible,fixed,quota)
    point=np.asarray([[r["features"][j][3]*rank_discount(j) for j in (1,2)] for r in rows])
    strongest=np.argmax(point,axis=1)
    pointwise={i:(int(j+1),float(point[i,j])) for i,j in enumerate(strongest)}
    decisions=dict(fixed=fixed_chosen,same_queries_both={i:both[i][0] for i in fixed_chosen},
                   eligible_both=pick(eligible,both,quota),all_both=pick(range(len(rows)),both,quota),
                   all_pointwise=pick(range(len(rows)),pointwise,quota),
                   direct={i:r["old"] for i,r in enumerate(rows) if r["control"][0]},
                   previous_gate={i:r["old"] for i,r in enumerate(rows) if r["control"][1]})
    if any(len(d)!=quota for d in decisions.values()):
        raise ValueError("Precise domain edit counts differed")
    output=[]
    for i,r in enumerate(rows):
        output.append({k:r[k] for k in ("domain","qid","panel","base","old","quota")} |
                      dict(slots={a:v.get(i,0) for a,v in decisions.items()}))
    return output


def freeze(args):
    start=perf_counter()
    packet,old=(load(p) for p in (args.source,args.previous))
    if (len(packet["rows"])!=659 or digest(packet["rows"])!=packet["rows_sha256"]
        or digest(old["rows"])!=old["rows_sha256"] or old["source_sha256"]!=file_sha(args.source)
        or old.get("unseen_domain")):
        raise ValueError("Require the complete prior source and the original version of the fixed gate")
    rows=two_candidates(args.archive,packet,old["rows"])
    audit=verify_isolation(args,rows)
    panels=defaultdict(list)
    for r in rows:
        panels[r["panel"]].append(r)
    labels={}
    for d in {r["domain"] for p in NATIVE for r in panels[p]}:
        labels |= {(d,str(q)):gold for q,gold in read_native_domain(args.data_root,d).items()}
    train={p:training_examples(panels[p]) for p in NATIVE}
    train["pooled_train"]=train[NATIVE[0]]+train[NATIVE[1]]
    fit={p:fit_model(r,labels) for p,r in train.items()}
    routing={NATIVE[0]:NATIVE[1],NATIVE[1]:NATIVE[0],"musique":"pooled_train","multihop_news":"pooled_train"}
    full,domain_unseen=[],[]
    for p,bucket in panels.items():
        domains=defaultdict(list)
        for r in bucket:
            domains[r["domain"]].append(r)
        for d,local in domains.items():
            shared=choices(local,fit[routing[p]])
            full.extend(shared)
            if p in NATIVE:
                key=f"{routing[p]}/without-{d}"
                fit[key]=fit_model([r for r in train[routing[p]] if r["domain"]!=d],labels)
                domain_unseen.extend(choices(local,fit[key]))
            else:
                domain_unseen.extend(shared)
    save(args.output,dict(runs={"panel_holdout":full,"unseen_domain":domain_unseen},
                          digest=digest([full,domain_unseen]),fit={k:v[3] for k,v in fit.items()},
                          source_sha256=file_sha(args.source),previous_sha256=file_sha(args.previous),
                          support_audit_sha256=audit,manifests=packet["manifests"],freeze_seconds=perf_counter()-start))
    print("Frozen expanded choices on",len(full),"queries under both training restrictions",flush=True)


def evaluations(rows,meta,args,arms=ARMS,contrasts=CONTRASTS):
    panel=rows[0]["panel"]
    label= evaluation_labels(dict(panel=panel, rows=rows,rows_sha256=digest(rows),**meta),
                             argparse.Namespace(archive=args.archive,data_root=args.data_root if panel in NATIVE else args.external))
    outcomes,by,support=[],defaultdict(list),[]
    for r in rows:
        d,q=r["domain"],str(r["qid"])
        gold=label[d,q]
        base=r["base"]
        rankings={"base":base}
        for a,i in r["slots"].items():
            new=base.copy()
            if i not in (0,1,2):
                raise ValueError("Only positions two or three can challenge the first result")
            new[0],new[i]=new[i],new[0]
            rankings[a]=new
        point={a:ndcg_at_k(order,gold) for a,order in rankings.items()}
        outcome={a:int(order[0] in gold)-int(base[0] in gold) for a,order in rankings.items()}
        doc_keys=["doc:"+x for x in sorted(gold)]
        if panel in NATIVE:
            doc_keys.append("family:"+q.rsplit("_",1)[0])
        support.append(dict(corpus_sha256=meta["corpus_sha256"] or d,positive_ids=doc_keys))
        by[d].append(len(outcomes))
        outcomes.append(dict(domain=d,qid=q,scores=point,first=outcome,slots=r["slots"]))
    groups=[np.asarray(v) for v in by.values()]
    names=[f"{a}_vs_{b}" for a,b in contrasts]
    delta=np.asarray([[r["scores"][a]-r["scores"][b] for a,b in contrasts] for r in outcomes])
    intervals=paired_intervals(support,groups,delta,list(by),names)
    scores={a:mean(mean(outcomes[i]["scores"][a] for i in g) for g in groups) for a in ("base",*arms)}
    counts={a:dict(edits=sum(bool(r["slots"][a]) for r in outcomes),
                   correct=sum(r["first"][a]>0 for r in outcomes),
                   harmful=sum(r["first"][a]<0 for r in outcomes)) for a in arms}
    return dict(n=len(outcomes),scores=scores,intervals=intervals,counts=counts,rows=outcomes)


def score(args):
    start=perf_counter()
    packet=load(args.predictions)
    if digest([packet["runs"][k] for k in ("panel_holdout","unseen_domain")])!=packet["digest"]:
        raise ValueError("Frozen two-candidate policies changed")
    out={}
    for arm, rows in packet["runs"].items():
        by=defaultdict(list)
        for r in rows:
            by[r["panel"]].append(r)
        out[arm]={}
        for p,bucket in by.items():
            if arm=="unseen_domain" and p not in NATIVE:
                out[arm][p]=out["panel_holdout"][p]
            else:
                out[arm][p]=evaluations(bucket,packet["manifests"][p],args)
            print(arm,p,out[arm][p]["scores"],flush=True)
    save(args.output,dict(results=out,prediction_sha256=file_sha(args.predictions),
                          cost=dict(freeze_seconds=packet["freeze_seconds"],score_seconds=perf_counter()-start,
                                    model_calls=0,prompt_tokens=0,gpu_seconds=0,paid_api_calls=0)))


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    sub=cli.add_subparsers(dest="stage",required=True)
    for stage,run,paths in (
        ("freeze",freeze,("source","previous","archive","data-root")),
        ("score",score,("predictions","archive","data-root","external")),
    ):
        p=sub.add_parser(stage)
        for f in (*paths,"output"):
            p.add_argument("--"+f,type=Path,required=True)
        p.set_defaults(run=run)
    args=cli.parse_args()
    if args.output.exists():
        cli.error("Use a new output file")
    args.run(args)


if __name__=="__main__":
    main()
