"""Compare matched true, neutral, and exchanged antecedents on frozen MuSiQue panels."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from confirm_reference_scale import file_hash, load
from confirm_ordinary_nominations import launch
from score_query_fusion_ce import digest
from test_deep_nominations import save
from test_support_anchors import bootstrap
from trace_external_evidence_chain import support_roles


REFERENCE = re.compile(r"#(\d+)")
ARMS = ("neutral","resolved","placebo","append_true","append_placebo")


def normalize(text):
    return " ".join(re.findall(r"\w+",text.casefold()))


def questions(root):
    repo = Path(__file__).resolve().parents[1]
    archive = load(repo/"results/analysis/two_probe_external_pools_20261202.json.gz")
    assert digest(archive["rows"]) == archive["sha256"]
    selected = {r["qid"]:r for r in archive["rows"]
                if r["dataset"]=="musique" and r["domain"] in ("2-hop","3-hop")}
    assert len(selected)==315
    rows, skipped = [], {}
    with (root/"data/external_evidence_20261129/musique-dev.jsonl").open(encoding="utf-8") as f:
        for line in f:
            raw = json.loads(line)
            qid = raw["id"]
            if qid not in selected:
                continue
            record = selected[qid]
            steps = raw["question_decomposition"]
            refs = [list(dict.fromkeys(int(s) for s in REFERENCE.findall(step["question"]))) for step in steps]
            assert all(0<j<i for i,group in enumerate(refs,1) for j in group)
            parents = {j for group in refs for j in group}
            sinks = [i for i in range(1,1+len(steps)) if i not in parents]
            if len(sinks)!=1 or not refs[sinks[0]-1]:
                skipped[qid]="unsupported terminal structure"
                continue
            sink = sinks[0]-1
            slots = refs[sink]
            answers = [steps[j-1]["answer"] for j in slots]
            if not all(normalize(v) for v in answers):
                skipped[qid]="empty antecedent"
                continue
            rows.append(dict(qid=qid,domain=record["domain"],cohort=record["cohort"],raw=raw,
                             slots=slots,answers=answers,template=steps[sink]["question"],
                             base=record["pools"]["base"]))
    lookup, inputs = {}, []
    for r in rows:
        true = r["answers"]
        true_set = set(map(normalize,true))
        others = [t for t in rows if t["cohort"]==r["cohort"] and t["domain"]==r["domain"] and
                  len(t["slots"])==len(true) and true_set.isdisjoint(map(normalize,t["answers"]))]
        if not others:
            skipped[r["qid"]]="no matched donor"
            continue
        def donor_key(t):
            return (abs(sum(map(len,t["answers"]))-sum(map(len,true))),digest([r["qid"],t["qid"]]))
        donor = min(others,key=donor_key)
        def fill(values):
            subs=dict(zip(r["slots"],values,strict=True))
            return REFERENCE.sub(lambda m:subs[int(m[1])],r["template"])
        original=r["raw"]["question"]
        text = dict(neutral=fill(["the referenced entity"]*len(true)),resolved=fill(true),
                    placebo=fill(donor["answers"]),append_true=original+"\n"+" | ".join(true),
                    append_placebo=original+"\n"+" | ".join(donor["answers"]))
        lookup[r["qid"]]=dict(r,text=text,donor=donor["qid"])
        for arm in ARMS:
            inputs.append(dict(qid=r["qid"]+"::"+arm,query=text[arm],domain=r["domain"],
                               dataset="musique",size="external"))
    assert len(lookup)+len(skipped)==315
    return lookup, inputs, skipped


def predict(root,work,out):
    work.mkdir(exist_ok=True)
    lookup, rows, skipped = questions(root)
    lock = digest(rows)
    ipath=work/"queries.private.json.gz"
    if ipath.exists():
        assert load(ipath)["query_sha256"]==lock
    else:
        save(ipath,dict(rows=rows,query_sha256=lock))
    encoder=work/"encoder"
    checkpoint=root/"experiments/query-data-coverage-20261130/seed431/large-transfer-e8.pt"
    if not (encoder/"summary.json").exists():
        launch("encode_fixed_query_adapters.py","--inputs",ipath,"--model",root/"models/mxbai-embed-large-v1",
               "--output",encoder,"--adapter","adapted="+str(checkpoint),"--gpu-fraction",".24")
    profile=load(encoder/"summary.json")
    assert profile["query_sha256"]==lock and profile["checkpoint_sha256"]["adapted"]==file_hash(checkpoint)
    study=root/"experiments/query-data-coverage-20261130/confirmation/musique"
    path=study/"data/track1_tempo/musique/documents.jsonl"
    assert file_hash(path)==load(study/"transfer-plan.json")["corpus_sha256"]
    with path.open(encoding="utf-8") as f:
        ids=[json.loads(line)["id"] for line in f]
    corpus=np.load(study/f"emb/doc_emb_mxbai_{len(ids)}.npy",mmap_mode="r")
    vecs=np.load(encoder/"vectors-adapted.npy")
    predictions=defaultdict(dict)
    start=perf_counter()
    for i in range(0,len(rows),32):
        orders=np.argsort(-(vecs[i:i+32]@corpus.T),axis=1,kind="stable")[:,:100]
        for r,order in zip(rows[i:i+32],orders,strict=True):
            q,arm=r["qid"].rsplit("::",1)
            predictions[q][arm]=[ids[k] for k in order]
    records=[dict(qid=q,domain=r["domain"],cohort=r["cohort"],donor=r["donor"],
                  ranks={"original":r["base"],**predictions[q]}) for q,r in lookup.items()]
    save(out,dict(rows=records,sha256=digest(records),query_sha256=lock,skipped=skipped,
                  profile=profile["query_profiles"],setup_seconds=profile["setup_seconds"],
                  gpu=profile["gpu"],search_seconds=perf_counter()-start))


def grade(root,frozen,out):
    p=load(frozen)
    assert digest(p["rows"])==p["sha256"]
    refs,inputs,skipped=questions(root)
    assert digest(inputs)==p["query_sha256"] and skipped==p["skipped"]
    groups=defaultdict(lambda:defaultdict(list))
    leaks=Counter()
    for r in p["rows"]:
        q,g,c=r["qid"],r["domain"],r["cohort"]
        ref=refs[q]
        raw=ref["raw"]
        bridge,final=support_roles(raw)
        labels=bridge|final
        assert len(final)==1 and ref["donor"]==r["donor"]
        aliases=[normalize(t) for t in [raw["answer"],*raw["answer_aliases"]] if normalize(t)]
        texts=[normalize(t) for t in [raw["question"],*ref["text"].values()]]
        exposed=any(" "+a+" " in " "+t+" " for a in aliases for t in texts)
        leaks[c]+=int(exposed)
        m={}
        for arm,seq in r["ranks"].items():
            for k in (10,100):
                top=set(seq[:k])
                m[f"{arm}/final{k}"]=len(top&final)/len(final)
                m[f"{arm}/all{k}"]=int(labels<=top)
        for suffix in ("final10","final100","all10","all100"):
            for a in ("neutral","placebo","original"):
                m[f"resolved_minus_{a}/{suffix}"]=m["resolved/"+suffix]-m[a+"/"+suffix]
            m["append_effect/"+suffix]=m["append_true/"+suffix]-m["append_placebo/"+suffix]
            m["interaction/"+suffix]=m["resolved_minus_placebo/"+suffix]-m["append_effect/"+suffix]
        for sub in (["all"] if exposed else ["all","answer_absent"]):
            for key,val in m.items():
                groups[c+"/"+sub][key].append((g,q+"_single",val))
    summary={name:{key:bootstrap(v) for key,v in m.items()} for name,m in groups.items()}
    save(out,dict({k:v for k,v in p.items() if k!="rows"},metrics=summary,answer_visible=leaks))
    for name,m in summary.items():
        print(name,{a:round(m[a+"/final10"]["point"],4) for a in ("original","neutral","resolved","placebo",
                                                                  "append_true","append_placebo")})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("predict","grade"))
    for flag in ("root","work","frozen","output"):
        parser.add_argument("--"+flag,type=Path,required=flag in ("root","frozen"))
    args=parser.parse_args()
    with threadpool_limits(limits=1):
        if args.stage=="predict":
            predict(args.root,args.work,args.frozen)
        else:
            grade(args.root,args.frozen,args.output)
