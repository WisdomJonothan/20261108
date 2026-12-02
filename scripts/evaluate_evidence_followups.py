"""Freeze follow-up retrieval ranks before computing independent evidence metrics."""
import argparse
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from check_head_release import label_bank
from confirm_reference_scale import file_hash, load
from confirm_ordinary_nominations import launch
from ir_metrics import ndcg_at_k
from lib_reteco import load_corpus
from score_query_fusion_ce import digest
from test_deep_nominations import save
from test_support_anchors import bootstrap
from trace_external_evidence_chain import support_roles
import json


ARMS=("query_only","evidence","placebo")


def predict(root,work,out,arms=ARMS):
    inputs=load(work/"inputs.private.json.gz")
    gen=load(work/"generations.private.json.gz")
    assert digest(inputs["rows"])==inputs["sha256"]==gen["input_sha256"]
    expected=len(inputs["rows"])
    assert digest(gen["rows"])==gen["sha256"] and len(gen["rows"])==expected*len(arms)
    mapping={(r["qid"],r["arm"]):r for r in gen["rows"]}
    assert len(mapping)==expected*len(arms)
    rows=[]
    for r in inputs["rows"]:
        for a in arms:
            item=mapping[r["qid"],a]
            assert item["domain"]==r["domain"] and item["cohort"]==r["cohort"]
            rows.append(dict(dataset="musique",domain=r["domain"],qid=r["qid"]+"::"+a,
                             query=r["query"]+("\n"+item["followup"] if item["followup"] else ""),size="external"))
    path=work/"retrieval-inputs.private.json.gz"
    save(path,dict(rows=rows,query_sha256=digest(rows)))
    checkpoint=root/"experiments/query-data-coverage-20261130/seed431/large-transfer-e8.pt"
    folder=work/"encoder"
    if not (folder/"summary.json").exists():
        launch("encode_fixed_query_adapters.py","--inputs",path,"--model",root/"models/mxbai-embed-large-v1",
               "--output",folder,"--adapter","adapted="+str(checkpoint),"--gpu-fraction",".25")
    profile=load(folder/"summary.json")
    assert profile["query_sha256"]==digest(rows)
    assert profile["checkpoint_sha256"]["adapted"]==file_hash(checkpoint)
    vectors=np.load(folder/"vectors-adapted.npy")
    study=root/"experiments/query-data-coverage-20261130/confirmation/musique"
    ids,_=load_corpus(study/"data/track1_tempo/musique")
    corpus=np.load(study/f"emb/doc_emb_mxbai_{len(ids)}.npy",mmap_mode="r")
    pool_path=work/"original-pools.json.gz"
    source=load(pool_path if pool_path.exists() else
                Path(__file__).resolve().parents[1]/"results/analysis/two_probe_external_pools_20261202.json.gz")
    assert digest(source["rows"])==source["sha256"]
    original={r["qid"]:r["pools"]["base"] for r in source["rows"] if r["dataset"]=="musique"}
    results={r["qid"]:dict(qid=r["qid"],domain=r["domain"],cohort=r["cohort"],
                           ranks={"original":original[r["qid"]]}) for r in inputs["rows"]}
    start=perf_counter()
    for offset in range(0,len(rows),32):
        orders=np.argsort(-(vectors[offset:offset+32]@corpus.T),axis=1,kind="stable")[:,:100]
        for r,order in zip(rows[offset:offset+32],orders,strict=True):
            q,a=r["qid"].rsplit("::",1)
            new=[ids[j] for j in order]
            old=original[q]
            scores=defaultdict(float)
            for rank in (old,new):
                for j,d in enumerate(rank,1):
                    scores[d]+=1/(60+j)
            fused=sorted(scores,key=lambda d:-scores[d])[:100]
            results[q]["ranks"].update({a:new,a+"/rrf":fused})
    saved=list(results.values())
    assert len(saved)==expected
    save(out,dict(rows=saved,sha256=digest(saved),generation_sha256=gen["sha256"],
                  search_seconds=perf_counter()-start,encoding=profile))


def grade(root,work,frozen,out,arms=ARMS,controls=("query_only","placebo")):
    p=load(frozen)
    assert digest(p["rows"])==p["sha256"]
    gen=load(work/"generations.private.json.gz")
    assert digest(gen["rows"])==gen["sha256"]==p["generation_sha256"]
    gold=label_bank(p["rows"],None,root/"data/external_evidence_20261129","musique")
    selected={r["qid"] for r in p["rows"]}
    freeform={}
    if "evidence_unverified" in arms:
        previous=load(root/"experiments/evidence-followups-20261202/predictions.json.gz")
        assert digest(previous["rows"])==previous["sha256"]
        freeform={r["qid"]:r for r in previous["rows"]}
        assert set(freeform)==selected
        controls=tuple(controls)+("freeform",)
    roles={}
    with (root/"data/external_evidence_20261129/musique-dev.jsonl").open(encoding="utf-8") as f:
        for line in f:
            r=json.loads(line)
            if r["id"] in selected:
                roles[r["id"]]=support_roles(r)
    groups=defaultdict(lambda:defaultdict(list))
    for r in p["rows"]:
        q,d,c=r["qid"],r["domain"],r["cohort"]
        g=gold[d,q]
        bridge,final=roles[q]
        assert bridge|final==g
        m={}
        ranks=dict(r["ranks"])
        if freeform:
            old=freeform[q]
            assert old["cohort"]==c and old["domain"]==d
            ranks.update(freeform=old["ranks"]["evidence"],
                         **{"freeform/rrf":old["ranks"]["evidence/rrf"]})
        for a,rank in ranks.items():
            assert len(rank)==len(set(rank))==100
            m[a+"/ndcg"]=ndcg_at_k(rank,g,10)
            m[a+"/recall100"]=len(set(rank)&g)/len(g)
            m[a+"/final10"]=len(set(rank[:10])&final)/len(final)
            m[a+"/bridge10"]=len(set(rank[:10])&bridge)/len(bridge)
            m[a+"/all10"]=int(g<=set(rank[:10]))
        for mode in ("","/rrf"):
            for control in ("original",*(a+mode for a in controls)):
                for metric in ("ndcg","recall100","final10","all10"):
                    m["evidence"+mode+"_minus_"+control+"/"+metric]=m["evidence"+mode+"/"+metric]-m[control+"/"+metric]
        for k,v in m.items():
            groups[c][k].append((d,q+"_single",v))
    summary={c:{k:bootstrap(v) for k,v in m.items()} for c,m in groups.items()}
    gates={}
    for mode in ("","/rrf"):
        positive=all(summary[c]["evidence"+mode+"_minus_"+control+mode+"/"+metric]["point"]>0
                     for c in summary for control in controls
                     for metric in ("final10","recall100"))
        retained=all(summary[c]["evidence"+mode+"_minus_original/all10"]["point"]>=0
                     for c in summary)
        gates["appended" if not mode else "rrf"]=positive and retained
    costs={}
    for arm in arms:
        r=[x for x in gen["rows"] if x["arm"]==arm]
        costs[arm]={k:sum(x[k] for x in r) for k in ("prompt_tokens","generated_tokens","seconds")}
        costs[arm].update(calls=sum(x.get("model_calls",1) for x in r),
                          cpu_seconds=sum(x.get("cpu_seconds",0.) for x in r),
                          peak_allocated_mib=max(x["peak_allocated_mib"] for x in r),
                          peak_reserved_mib=max(x["peak_reserved_mib"] for x in r))
    save(out,dict(prediction_sha256=p["sha256"],metrics=summary,costs=costs,gates=gates,
                  preparation=gen.get("preparation"),cost_note=gen.get("cost_note"),
                  search_seconds=p["search_seconds"],encoding=p["encoding"]))
    for c,m in summary.items():
        print(c,{a:round(m[a+"/final10"]["point"],5) for a in ("original",*arms,"evidence/rrf")})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("predict","grade"))
    p.add_argument("--arms",default=",".join(ARMS))
    p.add_argument("--controls",default="query_only,placebo")
    for name in ("root","work","frozen","output"):
        p.add_argument("--"+name,type=Path,required=name!="output")
    a=p.parse_args()
    with threadpool_limits(limits=1):
        if a.stage=="predict":
            predict(a.root,a.work,a.frozen,tuple(a.arms.split(",")))
        else:
            grade(a.root,a.work,a.frozen,a.output,tuple(a.arms.split(",")),tuple(a.controls.split(",")))
