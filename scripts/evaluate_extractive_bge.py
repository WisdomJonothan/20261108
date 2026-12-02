"""Cross frozen entity-expansion pools and scores using a fixed original-query CE."""
import argparse
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from check_head_release import label_bank
from confirm_reference_scale import load
from confirm_ordinary_nominations import launch
from ir_metrics import ndcg_at_k
from lib_reteco import load_corpus
from score_query_fusion_ce import digest
from test_deep_nominations import save
from test_support_anchors import bootstrap
from trace_external_evidence_chain import support_roles
import json


def predict(root,work,frozen,source_work=None,expanded_work=None,original_encoders=None):
    work.mkdir(exist_ok=True)
    parent=source_work or root/"experiments/evidence-followups-20261202"
    expanded_work=expanded_work or parent/"extractive-exact-input"
    source=load(expanded_work/"predictions.json.gz")
    assert source["sha256"]==digest(source["rows"])
    inputs=load(parent/"inputs.private.json.gz")
    assert inputs["sha256"]==digest(inputs["rows"])
    questions={r["qid"]:r["query"] for r in inputs["rows"]}
    vecfolder=expanded_work/"encoder"
    index={r["qid"]:i for i,r in enumerate(load(vecfolder/"summary.json")["queries"])}
    expanded=np.load(vecfolder/"vectors-adapted.npy")
    original={}
    for folder in (original_encoders or (root/"experiments/ordinary-nomination-confirmation-20261201/musique/encoder",
                   root/"experiments/two-probe-external-20261202/encoder")):
        meta=load(folder/"summary.json")["queries"]
        mat=np.load(folder/"vectors-adapted.npy")
        for r,v in zip(meta,mat,strict=True):
            assert r["qid"] not in original
            original[r["qid"]]=v
    study=root/"experiments/query-data-coverage-20261130/confirmation/musique"
    ids,_=load_corpus(study/"data/track1_tempo/musique")
    positions={doc:i for i,doc in enumerate(ids)}
    docs=np.load(study/f"emb/doc_emb_mxbai_{len(ids)}.npy",mmap_mode="r")
    rows,scored=[],[]
    for r in source["rows"]:
        q=r["qid"]
        pools={"original":r["ranks"]["original"],"expanded":r["ranks"]["evidence"]}
        union=list(dict.fromkeys(pools["original"]+pools["expanded"]))
        values=docs[[positions[d] for d in union]]
        scores={"original":(values@original[q]).tolist(),
                "expanded":(values@expanded[index[q+"::evidence"]]).tolist()}
        for a,pool in pools.items():
            lookup=dict(zip(union,scores[a]))
            assert np.max(np.diff([lookup[d] for d in pool]))<.0001
        rows.append(dict(dataset="musique",domain=r["domain"],qid=q,query=questions[q],docs=union))
        scored.append(dict(qid=q,domain=r["domain"],cohort=r["cohort"],docs=union,pools=pools,scores=scores))
    path=work/"inputs.private.json.gz"
    query_sha=digest([{k:r[k] for k in ("dataset","domain","qid","query")} for r in rows])
    save(path,dict(rows=rows,input_sha256=digest(rows),query_sha256=query_sha))
    ce_path=work/"ce.private.json.gz"
    if not ce_path.exists():
        launch("score_query_fusion_ce.py","--inputs",path,"--data-root",study/"data/track1_tempo",
               "--model",root/"results/ce_ft/v2m3_pool8_e2/best","--output",ce_path,
               "--checkpoint",work/"ce-progress.private.json.gz","--gpu-fraction",".55")
    ce=load(ce_path)
    assert ce["input_sha256"]==digest(rows) and ce["row_sha256"]==digest(ce["rows"])
    result=[]
    for r,b in zip(scored,ce["rows"],strict=True):
        assert r["qid"]==b["qid"] and r["docs"]==b["docs"] and r["domain"]==b["domain"]
        logits=np.array([v["score"] for v in b["documents"]])
        ix={d:i for i,d in enumerate(r["docs"])}
        pools={a:np.array([ix[d] for d in pool]) for a,pool in r["pools"].items()}
        ranks,costs={},{}
        def standard(x,pool,reference):
            sd=x[reference].std()
            return (x[pool]-x[reference].mean())/sd if sd>1e-12 else np.zeros(len(pool))
        for a,pool in pools.items():
            ranks[a+"/ce"]=[r["docs"][j] for j in pool[np.argsort(-logits[pool],kind="stable")[:10]]]
            costs[a]={key:sum(b["documents"][i][key] for i in pool) for key in ("model_inputs","input_tokens")}
            for score,values in r["scores"].items():
                dense=np.array(values)
                for norm,reference in (("joint",pool),("fixed",pools["original"])):
                    total=standard(dense,pool,reference)+standard(logits,pool,reference)
                    ranks[a+"/"+score+"/"+norm]=[r["docs"][i] for i in pool[np.argsort(-total,kind="stable")[:10]]]
        result.append({k:r[k] for k in ("qid","domain","cohort","pools")}|dict(ranks=ranks,costs=costs))
    save(frozen,dict(rows=result,sha256=digest(result),source_sha256=source["sha256"],
                     ce_sha256=ce["row_sha256"],cost=ce["new_cost"],recipe=ce["recipe"]))


def grade(root,path,out):
    p=load(path)
    assert digest(p["rows"])==p["sha256"]
    gold=label_bank(p["rows"],None,root/"data/external_evidence_20261129","musique")
    wanted={r["qid"] for r in p["rows"]}
    roles={}
    with (root/"data/external_evidence_20261129/musique-dev.jsonl").open(encoding="utf-8") as f:
        for line in f:
            r=json.loads(line)
            if r["id"] in wanted:
                roles[r["id"]]=support_roles(r)
    groups=defaultdict(lambda:defaultdict(list))
    for r in p["rows"]:
        q,d,c=r["qid"],r["domain"],r["cohort"]
        g=gold[d,q]
        bridge,final=roles[q]
        values={}
        for a,seq in r["ranks"].items():
            values[a+"/ndcg"]=ndcg_at_k(seq,g,10)
            values[a+"/final"]=len(set(seq)&final)/len(final)
            values[a+"/bridge"]=len(set(seq)&bridge)/len(bridge)
            values[a+"/all"]=int(g<=set(seq))
        base=values["original/original/joint/ndcg"]
        new=values["expanded/expanded/joint/ndcg"]
        values["integrated"]=new-base
        values["candidate_only"]=values["expanded/original/joint/ndcg"]-base
        values["score_only"]=values["original/expanded/joint/ndcg"]-base
        values["interaction"]=values["integrated"]-values["candidate_only"]-values["score_only"]
        oldset,newset=map(set,(r["pools"]["original"],r["pools"]["expanded"]))
        denom=sum(1/np.log2(i+2) for i in range(min(10,len(g))))
        def mass(arm, subset):
            return sum(1/np.log2(i+2) for i,doc in enumerate(r["ranks"][arm]) if doc in g&subset)/denom
        fixed="expanded/expanded/fixed"
        start="original/original/joint"
        values["entrants"]=mass(fixed,newset-oldset)
        values["exits"]=-mass(start,oldset-newset)
        values["survivors"]=mass(fixed,oldset&newset)-mass(start,oldset&newset)
        values["normalization"]=new-values[fixed+"/ndcg"]
        assert abs(sum(values[k] for k in ("entrants","exits","survivors","normalization"))-values["integrated"])<1e-9
        for pool,cost in r["costs"].items():
            for key,v in cost.items():
                values[pool+"/"+key]=v
        for k,v in values.items():
            groups[c][k].append((d,q+"_single",v))
    metrics={c:{k:bootstrap(v) for k,v in m.items()} for c,m in groups.items()}
    gain=[m["integrated"]["point"] for m in metrics.values()]
    save(out,dict({k:v for k,v in p.items() if k!="rows"},metrics=metrics,
                  eligible=min(gain)>0 and max(gain)>=.005))
    print({c:m["integrated"]["point"] for c,m in metrics.items()})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("predict","grade"))
    parser.add_argument("--source-work",type=Path)
    parser.add_argument("--expanded-work",type=Path)
    parser.add_argument("--original-encoder",type=Path,action="append")
    for key in ("root","work","frozen","output"):
        parser.add_argument("--"+key,type=Path,required=key in ("root","frozen"))
    a=parser.parse_args()
    with threadpool_limits(limits=1):
        if a.stage=="predict":
            predict(a.root,a.work,a.frozen,a.source_work,a.expanded_work,a.original_encoder)
        else:
            grade(a.root,a.frozen,a.output)
