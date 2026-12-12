"""Measure whether semantic nomination recovers deep evidence at an unchanged edit quota."""
import argparse
from collections import defaultdict
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np

from analyze_bright_boundary_transfer import paired_intervals
from build_maintained_shortlists import read_text
from conditional_residual_retrieval import file_sha, load, save
from cross_source_rank_roles import key
from eval_deep_cutoff_exchange import HEAD
from eval_train_deep_candidate_compression import ideal
from lib_reteco import load_examples
from official.scorer import load_qrels
from score_query_fusion_ce import digest


ARMS = ("pointwise", "semantic50", "semantic200")
PRESCREEN = "lexical50_then_semantic"


def prepare(args):
    start=perf_counter()
    src=load(args.source)
    if digest(src["rows"])!=src["sha256"] or len(src["rows"])!=1211:
        raise ValueError("Invalid frozen TRAIN experiment")
    groups=defaultdict(list)
    for row in src["rows"]:
        if row["edits"]["context_swap"] is not None:
            groups[row["domain"]].append(row)
    documents, fixtures, corpus_hashes, topic_hashes = [], [], {}, {}
    for domain,rows in groups.items():
        name=f"train-{domain}"
        domain_root=args.data/domain
        source=domain_root/"documents.jsonl"
        ids,queries=load_examples(domain_root,"train")
        qtext=dict(zip(map(str,ids),queries,strict=True))
        needed={d for r in rows for d in r["docs"][HEAD:]}
        text=read_text(source,needed)
        folder=args.fixture.parent/"corpus"/name
        folder.mkdir(parents=True,exist_ok=True)
        staged=folder/"documents.jsonl"
        with staged.open("x",encoding="utf-8") as f:
            for d in sorted(text):
                f.write(json.dumps(dict(id=d,content=text[d]),ensure_ascii=False)+"\n")
        corpus_hashes[name]=file_sha(staged)
        topic_hashes[name]=file_sha(domain_root/"examples_train.jsonl")
        for r in rows:
            d,q=key(r)
            docs=r["docs"][HEAD:]
            if len(set(docs))!=201:
                raise ValueError("Each selected query requires 200 challengers and its incumbent")
            documents.append(dict(domain=d,qid=q,documents=docs))
            fixtures.append(dict(dataset="reteco",domain=d,qid=q,group=name,docs=docs,query=qtext[q]))
        print(domain,len(fixtures),flush=True)
    if len(fixtures)!=126:
        raise ValueError("Original edit mask has changed")
    save(args.fixture,dict(rows=fixtures))
    datasets={"reteco":documents}
    save(args.output,dict(datasets=datasets,rows_sha256=digest(datasets),fixture_sha256=file_sha(args.fixture),
                          corpus=corpus_hashes,topics=topic_hashes,elapsed_seconds=perf_counter()-start,
                          source_sha256=file_sha(args.source)))


def freeze(args):
    start=perf_counter()
    original, lock, measured=(load(p) for p in (args.source,args.lock,args.measured))
    for p,rows in ((original,"rows"),(lock,"datasets"),(measured,"rows")):
        if digest(p[rows]) != p.get("rows_sha256",p.get("sha256")):
            raise ValueError("A frozen prediction or measurement packet changed")
    if lock["source_sha256"]!=file_sha(args.source) or measured["identity"]["lock"]!=file_sha(args.lock):
        raise ValueError("Candidate or model identity is inconsistent")
    stats=measured["costs"]
    costs=sum(r["calls"] for r in stats)
    observed={(r["domain"],r["qid"]):r for r in measured["rows"]}
    fixed={key(r):r["documents"] for r in lock["datasets"]["reteco"]}
    if set(observed)!=set(fixed) or len(observed)!=126 or costs!=126*201:
        raise ValueError("Missing measured challengers or incumbents")
    prescreen = {}
    if args.prescreen:
        packet = load(args.prescreen)
        if packet["lock_sha256"] != file_sha(args.lock) or packet["sha256"] != digest(packet["rows"]):
            raise ValueError("The frozen matched prescreen changed")
        prescreen = {key(row): set(row["documents"]) for row in packet["rows"]}
        if set(prescreen) != set(fixed) or len(packet["rows"]) != len(fixed):
            raise ValueError("The prescreen changed the edit mask")
    token_counts = defaultdict(int)
    out=[]
    for r in original["rows"]:
        d,q=key(r)
        scores={}
        if (d,q) in fixed:
            m=observed[d,q]
            docs=fixed[d,q]
            logits=m["logits"]
            if list(logits)!=docs or set(m["tokens"])!=set(docs) or not all(map(isfinite,logits.values())):
                raise ValueError("Mismatch in the ordered semantic score bank")
            if docs!=r["docs"][HEAD:] or r["edits"]["pointwise_same_queries"] is None:
                raise ValueError("The previously selected questions or candidate order changed")
            scores["pointwise"]=r["edits"]["pointwise_same_queries"]
            scores["semantic50"]=max(docs[1:51],key=logits.__getitem__)
            scores["semantic200"]=max(docs[1:],key=logits.__getitem__)
            token_counts["semantic50"] += sum(m["tokens"][doc] for doc in docs[1:51])
            token_counts["semantic200"] += sum(m["tokens"][doc] for doc in docs[1:])
            if prescreen:
                shortlist = prescreen[d,q]
                if len(shortlist) != 50 or not shortlist.issubset(docs[1:]):
                    raise ValueError("The prescreen changed the challenger budget")
                scores[PRESCREEN] = max((doc for doc in docs[1:] if doc in shortlist), key=logits.__getitem__)
                token_counts[PRESCREEN] += sum(m["tokens"][doc] for doc in shortlist)
        out.append(dict(domain=d,qid=q,component=r["component"],fold=r["fold"],
                        docs=r["docs"],choices=scores))
    save(args.output,dict(rows=out,sha256=digest(out),measurement_sha256=file_sha(args.measured),
                          source_sha256=file_sha(args.source),judges=original["judges"],cost=stats,
                          scoring_wall=measured["wall_seconds"],prepare_seconds=lock["elapsed_seconds"],
                          freeze_seconds=perf_counter()-start, logical_tokens=dict(token_counts),
                          prescreen_sha256=file_sha(args.prescreen) if args.prescreen else None))


def score(args):
    start=perf_counter()
    p=load(args.predictions)
    original=load(args.previous)
    if p["sha256"]!=digest(p["rows"]) or p["source_sha256"]!=original["predictions_sha256"]:
        raise ValueError("The inference or original experiment changed")
    arms = (*ARMS, PRESCREEN) if p["prescreen_sha256"] else ARMS
    exact={key(r):r for r in original["rows"]}
    groups=defaultdict(list)
    for r in p["rows"]:
        groups[r["domain"]].append(r)
    graded, labels=[],[]
    domains={}
    for domain,rows in groups.items():
        path=args.data/domain/"qrels_train.txt"
        if file_sha(path)!=p["judges"][domain]:
            raise ValueError("Original TRAIN judgments changed")
        gold=load_qrels(path)
        domains[domain]=[]
        for r in rows:
            d,q=key(r)
            relevant=gold[q]
            docs=r["docs"]
            old=sum(x in relevant for x in docs[:30])
            victim=docs[HEAD] in relevant
            base=ideal(old,len(relevant))
            stored=exact[d,q]
            if not isclose(base,stored["baseline"],abs_tol=1e-12) or bool(r["choices"])!=stored["values"]["context_swap"]["edit"]:
                raise ValueError("Baseline or fixed question allocation drifted")
            v={}
            for arm in arms:
                choice=r["choices"].get(arm)
                hit=choice in relevant
                dropped=bool(choice) and victim
                v[arm]=dict(delta=ideal(old+int(hit)-int(dropped),len(relevant))-base,
                            admitted=int(hit),lost=int(dropped))
            if not isclose(stored["values"]["pointwise_same_queries"]["delta"],v["pointwise"]["delta"],abs_tol=1e-12):
                raise ValueError("The lexical nomination control failed to replay")
            domains[domain].append(len(graded))
            graded.append(dict(domain=d,qid=q,baseline=base,edited=bool(r["choices"]),arms=v))
            labels.append(r["component"])
    def macro(values):
        return mean(mean(values[i] for i in group) for group in domains.values())
    scores={a:np.asarray([r["arms"][a]["delta"] for r in graded]) for a in arms}
    contrast=[("semantic200","pointwise"),("semantic50","pointwise"),("semantic200","semantic50")]
    if p["prescreen_sha256"]:
        contrast.extend(((PRESCREEN, "semantic50"), (PRESCREEN, "semantic200")))
    values=np.column_stack([*(scores[a]-scores[b] for a,b in contrast),*(scores[a] for a in arms)])
    paired=paired_intervals(graded,[np.asarray(x) for x in domains.values()],values,list(domains),
                           [*(f"{a}_vs_{b}" for a,b in contrast),*(f"{a}_vs_unchanged" for a in arms)],labels)
    base=macro([r["baseline"] for r in graded])
    summary={a:dict(oracle30=base+macro(scores[a]),delta=macro(scores[a]),
                    admitted=sum(r["arms"][a]["admitted"] for r in graded),
                    lost=sum(r["arms"][a]["lost"] for r in graded)) for a in arms}
    save(args.output,dict(baseline=base,summary=summary,paired=paired,rows=graded,
                          predictions_sha256=file_sha(args.predictions),cost=p["cost"],scoring_wall=p["scoring_wall"],
                          prepare_seconds=p["prepare_seconds"],logical_tokens=p["logical_tokens"],
                          evaluation_seconds=perf_counter()-start))
    print(base,summary,flush=True)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    stages=cli.add_subparsers(dest="stage",required=True)
    paths = {"prepare":("data","source","fixture"),"freeze":("source","measured","lock"),"score":("data","predictions","previous")}
    for stage,fields in paths.items():
        p = stages.add_parser(stage)
        for k in (*fields,"output"):
            p.add_argument("--"+k,type=Path,required=True)
        if stage == "freeze":
            p.add_argument("--prescreen", type=Path)
    args=cli.parse_args()
    if args.output.exists() or args.stage=="prepare" and args.fixture.exists():
        cli.error("Use fresh output paths")
    {"prepare":prepare,"freeze":freeze,"score":score}[args.stage](args)


if __name__=="__main__":
    main()
