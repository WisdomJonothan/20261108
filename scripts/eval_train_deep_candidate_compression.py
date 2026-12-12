"""Measure and compress deeper mxbai candidates with held-out evidence folds."""
import argparse
from collections import Counter, defaultdict
import json
from math import log2
from pathlib import Path
from statistics import mean
from time import perf_counter, process_time

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from analyze_bright_boundary_transfer import paired_intervals
from conditional_residual_retrieval import DOMAINS, file_sha, load, save
from cross_source_rank_roles import key
from ir_metrics import ndcg_at_k
from official.scorer import load_qrels
from score_query_fusion_ce import digest


VIEWS = ("matched_question", "time_suffix", "plan_suffix", "both_suffix", "both_prefix")
DEPTHS = (10, 30, 60, 100, 150, 200, 300, 1000)
READ = 60
PRIMARY_DEPTH = 30
WEIGHTS = [1/log2(i+2) for i in range(10)]


def read_ranks(path, allowed):
    by = defaultdict(list)
    with path.open(encoding="utf-8") as f:
        for line in f:
            q, _, d, rank, score, _ = line.split()
            if q in allowed:
                by[q].append((int(rank),float(score),d))
    if set(by)!=allowed:
        raise ValueError(f"Missing official train topics in {path.name}")
    for row in by.values():
        row.sort()
        if [r for r,_,_ in row]!=list(range(1,len(row)+1)) or len({d for _,_,d in row})!=len(row):
            raise ValueError(f"Noncontiguous positions or repeated documents in {path.name}")
    return by


def features(long, evidence):
    ids = [d for _,_,d in long[:300]]
    values = np.asarray([s for _,s,_ in long[:300]])
    dense = [np.log((len(long)+2)/np.arange(1,301)), (values-values.mean())/max(values.std(),1e-8)]
    for name in VIEWS:
        rank = evidence[name]
        dense.extend(([float(d in rank) for d in ids],
                      [np.log(201/rank[d]) if d in rank else 0. for d in ids]))
    return np.asarray(dense).T


def baseline_scores(ranking, evidence):
    return np.asarray([1/(60+r)+mean(1/(60+evidence[a][d]) if d in evidence[a] else 0. for a in VIEWS)
                       for r,_,d in ranking[:300]])


def ordered(ranking, scores, depth):
    return [ranking[i] for i in np.argsort(-scores[:depth],kind="stable")[:READ]]


def prepare(args):
    start,cpu = perf_counter(),process_time()
    fold_file = args.archive/"native_crossfit_assignment_20261203.json"
    assignment=json.loads(fold_file.read_text(encoding="utf-8"))
    if assignment["sha256"]!=digest(assignment["rows"]):
        raise ValueError("The official train fold manifest changed")
    guidance_path = args.archive/"official_query_guidance_factorial_predictions_20261212.json.gz"
    views = {key(r):r["source_ranks"] for r in load(guidance_path)["rows"]}
    if set(views)!={key(r) for r in assignment["rows"]}:
        raise ValueError("The full official guidance roster does not match")
    entries, paths = [], {guidance_path.name:file_sha(guidance_path)}
    by = defaultdict(list)
    for r in assignment["rows"]:
        by[r["domain"]].append(r)
    if set(by)!=set(DOMAINS) or len(assignment["rows"])!=1211:
        raise ValueError("Invalid official train population")
    judgments={}
    for domain, group in by.items():
        qids={r["qid"] for r in group}
        rank_path = args.runs/f"dense_mxbai_{domain}_train.trec"
        bank = read_ranks(rank_path,qids)
        paths[rank_path.name] = file_sha(rank_path)
        path=args.data/domain/"qrels_train.txt"
        judgments[domain]=load_qrels(path)
        paths[f"{domain}/{path.name}"]=file_sha(path)
        for r in group:
            q=r["qid"]
            rows=bank[q]
            if len(rows)<max(DEPTHS):
                raise ValueError("Expected the archived thousand-candidate retrieval")
            indices=[p for p,_,_ in rows]
            if indices[:300]!=list(range(1,301)):
                raise ValueError("Original depth differs")
            shortlist=[d for _,_,d in rows[:300]]
            event_views=views[key(r)]
            x=features(rows,event_views)
            base=baseline_scores(rows,event_views)
            entries.append((r,shortlist,x,base))
    out, fits = [], {}
    with threadpool_limits(limits=2):
        for fold in (0,1,2):
            train=[item for item in entries if item[0]["fold"]!=fold]
            held=[item for item in entries if item[0]["fold"]==fold]
            if {r["component"] for r,*_ in train} & {r["component"] for r,*_ in held}:
                raise ValueError("Shared evidence crosses the fit and held folds")
            count=Counter(r["domain"] for r,*_ in train)
            weights=np.repeat([1/count[r["domain"]] for r,*_ in train],300)
            weights/=weights.mean()
            values=np.concatenate([x for _,_,x,_ in train])
            targets=[d in judgments[r["domain"]][r["qid"]] for r,docs,*_ in train for d in docs]
            norm=StandardScaler().fit(values,sample_weight=weights)
            classifier=LogisticRegression(C=1,max_iter=300).fit(norm.transform(values),targets,sample_weight=weights)
            fits[fold]=dict(training_queries=len(train),held_queries=len(held),judged_positives=int(sum(targets)),
                            mean=norm.mean_.tolist(),scale=norm.scale_.tolist(),coefficients=classifier.coef_[0].tolist(),
                            intercept=float(classifier.intercept_[0]))
            held_values=np.concatenate([x for _,_,x,_ in held])
            predictions=classifier.decision_function(norm.transform(held_values)).reshape(len(held),300)
            for (row,docs,_,rrf),learned in zip(held,predictions,strict=True):
                policies={"dense":docs[:READ]}
                for depth in (100,300):
                    policies[f"rrf{depth}"]=ordered(docs,rrf,depth)
                    policies[f"fit{depth}"]=ordered(docs,learned,depth)
                    policies[f"protected{depth}"]=docs[:10]+[d for d in ordered(docs,learned,depth) if d not in docs[:10]][:READ-10]
                out.append(row | dict(ranks=policies))
    save(args.output,dict(rows=out,sha256=digest(out),assignment_sha256=file_sha(fold_file),
                          sources=paths,fits=fits,wall_seconds=perf_counter()-start,cpu_seconds=process_time()-cpu))


def ideal(count, size):
    return sum(WEIGHTS[:min(count,10)])/sum(WEIGHTS[:min(size,10)]) if size else 0.


def score(args):
    start=perf_counter()
    packet=load(args.predictions)
    if digest(packet["rows"])!=packet["sha256"]:
        raise ValueError("Frozen compressed candidates changed")
    by=defaultdict(list)
    for r in packet["rows"]:
        by[r["domain"]].append(r)
    graded=[]
    for domain,group in by.items():
        gold_path=args.data/domain/"qrels_train.txt"
        run_path=args.runs/f"dense_mxbai_{domain}_train.trec"
        if (file_sha(gold_path)!=packet["sources"][f"{domain}/{gold_path.name}"]
            or file_sha(run_path)!=packet["sources"][run_path.name]):
            raise ValueError("Original rank or judge identity changed")
        gold=load_qrels(gold_path)
        original=read_ranks(run_path,{r["qid"] for r in group})
        for row in group:
            q=row["qid"]
            relevant=gold[q]
            if not relevant:
                raise ValueError("Every official train topic must have a released positive")
            dense=[d for _,_,d in original[q]]
            positives = [i for i,d in enumerate(dense,1) if d in relevant]
            counts={str(k):sum(i<=k for i in positives) for k in DEPTHS}
            arms={}
            for a,ranked in row["ranks"].items():
                if len(set(ranked))!=READ or not set(ranked).issubset(dense[:300]):
                    raise ValueError("A compressed ranking changed the selected budget or added a source document")
                found={k:len(set(ranked[:k]).intersection(relevant)) for k in (30,60)}
                arms[a]={str(k):dict(recall=found[k]/len(relevant),oracle=ideal(found[k],len(relevant)),
                                    deep_hits=len(set(ranked[:k]).intersection(relevant).difference(dense[:100])),
                                    hit=bool(found[k])) for k in (30,60)}
                arms[a]["actual10"]=ndcg_at_k(ranked,relevant)
            graded.append(dict(domain=domain,qid=q,component=row["component"],positives=len(relevant),
                               ranks=positives,counts=counts,policies=arms))
    groups={d:np.asarray([i for i,r in enumerate(graded) if r["domain"]==d]) for d in DOMAINS}

    def macro(values):
        a=np.asarray(values)
        return float(np.mean([a[g].mean() for g in groups.values()]))

    depth={str(k):dict(recall=macro([r["counts"][str(k)]/r["positives"] for r in graded]),
                       oracle=macro([ideal(r["counts"][str(k)],r["positives"]) for r in graded]),
                       zero=sum(r["counts"][str(k)]==0 for r in graded),
                       added=int(sum(r["counts"][str(k)] for r in graded))) for k in DEPTHS}
    for d in depth:
        depth[d]["exact_first_positive_queries"]=sum(bool(r["ranks"]) and r["ranks"][0]<=int(d) for r in graded)
    arms=next(iter(packet["rows"]))["ranks"]
    metrics={a:{k:{m:macro([r["policies"][a][k][m] for r in graded]) for m in ("recall","oracle","hit","deep_hits")}
                for k in ("30","60")} | {"actual10":macro([r["policies"][a]["actual10"] for r in graded])} for a in arms}
    pairs=[(a,b,m) for a,b in (("fit300","fit100"),("fit300","rrf300"),("rrf300","rrf100"),
                              ("protected300","dense"),("fit300","dense")) for m in ("recall","oracle")]
    col=str(PRIMARY_DEPTH)
    values=np.asarray([[r["policies"][a][col][m]-r["policies"][b][col][m] for a,b,m in pairs] for r in graded])
    stats=paired_intervals(graded,list(groups.values()),values,list(groups),
                           [f"{a}_vs_{b}/{m}" for a,b,m in pairs],[r["component"] for r in graded])
    save(args.output,dict(depth=depth,policies=metrics,paired=stats,rows=graded,
                          predictions_sha256=file_sha(args.predictions),wall_seconds=perf_counter()-start,
                          calls=0,prompt_tokens=0,gpu_seconds=0,api_cost=0))
    print(depth,metrics,flush=True)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    stages=cli.add_subparsers(dest="stage",required=True)
    for name,extras in (("prepare",("archive",)),("score",("predictions",))):
        sub=stages.add_parser(name)
        for k in ("runs","data","output",*extras):
            sub.add_argument("--"+k,type=Path,required=True)
    args=cli.parse_args()
    if args.output.exists():
        cli.error("Use a fresh output path")
    (prepare if args.stage=="prepare" else score)(args)


if __name__=="__main__":
    main()
