"""Retrieve and rank native-domain entity expansions with held-domain adapters."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from confirm_reference_scale import load,file_hash
from confirm_ordinary_nominations import launch
from prepare_extractive_queries import filter_phrases
from score_query_fusion_ce import digest
from test_deep_nominations import save
from test_survivor_order import build_orders
from check_head_release import label_bank
from coverage_cf_bound import read_steps
from ir_metrics import ndcg_at_k
from test_support_anchors import bootstrap


DOMAINS=("bitcoin","cardano","economics","genealogy","history","hsm","iota","law",
         "monero","politics","quant","travel","workplace")


def retrieve(root,work):
    from transformers import AutoTokenizer
    from train_step_query_adapter import PREFIX
    raw=load(work/"inputs.private.json.gz")
    gen=load(work/"extractions.private.json.gz")
    assert digest(raw["rows"])==raw["sha256"]==gen["input_sha256"]
    assert digest(gen["rows"])==gen["sha256"] and len(gen["rows"])==len(raw["rows"])==433
    outputs={r["qid"]:r for r in gen["rows"]}
    assert len(outputs)==433
    records,inputs=[],[]
    for r in raw["rows"]:
        g=outputs[r["qid"]]
        assert g["domain"]==r["domain"] and g["cohort"]==r["cohort"] and g["arm"]=="evidence"
        try:
            parsed=json.loads(g["followup"])
        except json.JSONDecodeError:
            parsed=None
        selected=filter_phrases(parsed,r["query"],r["excerpts"],True)
        text=r["retrieval_query"]+("\n"+" | ".join(selected) if selected else "")
        records.append(dict(r,phrases=selected,expanded_query=text,invalid_json=not isinstance(parsed,list)))
        for arm,query in (("original",r["retrieval_query"]),("expanded",text)):
            inputs.append(dict(dataset=r["domain"],domain=r["domain"],qid=r["qid"]+"::"+arm,
                               query=query,size=r["cohort"]))
    ipath=work/"encoding-inputs.private.json.gz"
    save(ipath,dict(rows=inputs,query_sha256=digest(inputs)))
    checkpoint_root=root/"experiments/query-data-coverage-20261130/seed431"
    enc=work/"encoder"
    if not (enc/"summary.json").exists():
        launch("encode_fixed_query_adapters.py","--inputs",ipath,"--model",root/"models/mxbai-embed-large-v1",
               "--output",enc,"--adapter","fold0="+str(checkpoint_root/"large-0-e8.pt"),
               "--adapter","fold1="+str(checkpoint_root/"large-1-e8.pt"),"--gpu-fraction",".25")
    profile=load(enc/"summary.json")
    assert profile["query_sha256"]==digest(inputs)
    for fold in (0,1):
        assert profile["checkpoint_sha256"]["fold"+str(fold)]==file_hash(checkpoint_root/f"large-{fold}-e8.pt")
    lookup={r["qid"]:i for i,r in enumerate(profile["queries"])}
    vecs={f:np.load(enc/f"vectors-fold{f}.npy",mmap_mode="r") for f in (0,1)}
    base=root/"experiments/query-data-coverage-20261130"
    previous=np.load(base/"seed431/vectors-large_e8.npy",mmap_mode="r")
    archive_index={(r["domain"],r["qid"]):i for i,r in enumerate(load(base/"merged-vectors/summary.json")["queries"])
                   if r["dataset"]=="reteco"}
    tok=AutoTokenizer.from_pretrained(root/"models/mxbai-embed-large-v1",local_files_only=True)
    groups=defaultdict(list)
    for r in records:
        groups[r["domain"]].append(r)
    folder=work/"retrieval-by-domain"
    folder.mkdir(exist_ok=True)
    result,costs=[],{}
    for domain,rows in sorted(groups.items()):
        fold=DOMAINS.index(domain)%2
        fit=load(checkpoint_root/f"large-{fold}-e8.json")
        assert domain not in fit["exposure_by_domain"]
        path=folder/(domain+".json.gz")
        signature=digest([raw["sha256"],gen["sha256"],domain,profile["checkpoint_sha256"]["fold"+str(fold)]])
        if not path.exists():
            with (root/"data/track1_tempo"/domain/"documents.jsonl").open(encoding="utf8") as f:
                ids=[json.loads(line)["id"] for line in f]
            index={d:i for i,d in enumerate(ids)}
            corpus=np.load(root/"emb"/f"doc_emb_mxbai_{len(ids)}.npy",mmap_mode="r")
            batch=[]
            audit=[]
            for r in rows:
                original=vecs[fold][lookup[r["qid"]+"::original"]]
                expanded=vecs[fold][lookup[r["qid"]+"::expanded"]]
                old_ids=tok(PREFIX+r["retrieval_query"],truncation=True,max_length=512)["input_ids"]
                new_ids=tok(PREFIX+r["expanded_query"],truncation=True,max_length=512)["input_ids"]
                same=old_ids==new_ids
                if same:
                    expanded=original
                prev=previous[archive_index[domain,r["native_qid"]]]
                cosine=float(np.dot(prev,original)/(np.linalg.norm(prev)*np.linalg.norm(original)))
                assert cosine>.9999
                batch.extend([original,expanded])
                audit.append(dict(original_tokens=len(old_ids),expanded_tokens=len(new_ids),
                                  same_tokens=same,appended_invisible=bool(r["phrases"]) and same,
                                  archived_cosine=cosine))
            start=perf_counter()
            scores=np.array(batch)@corpus.T
            orders=np.argsort(-scores,axis=1,kind="stable")[:,:100]
            seconds=perf_counter()-start
            output=[]
            for i,(r,a) in enumerate(zip(rows,audit,strict=True)):
                old,new=orders[2*i:2*i+2]
                pools={"original":[ids[j] for j in old],"expanded":[ids[j] for j in new]}
                union=list(dict.fromkeys(pools["original"]+pools["expanded"]))
                pos=[index[d] for d in union]
                a.update(original_pool_overlap=len(set(r["base"])&set(pools["original"])),
                         original_first3_match=r["base"][:3]==pools["original"][:3])
                output.append(dict(qid=r["native_qid"],qualified_qid=r["qid"],domain=domain,
                                   cohort=r["cohort"],pools=pools,docs=union,
                                   scores={k:scores[2*i+j,pos].tolist() for j,k in enumerate(("original","expanded"))},
                                   audit=a,phrases=r["phrases"],invalid_json=r["invalid_json"]))
            save(path,dict(rows=output,sha256=digest(output),signature=signature,search_seconds=seconds))
        packet=load(path)
        assert packet["signature"]==signature and digest(packet["rows"])==packet["sha256"]
        result.extend(packet["rows"])
        costs[domain]=packet["search_seconds"]
        print(domain,len(packet["rows"]),"retrieval frozen",flush=True)
    assert len(result)==433
    questions={r["native_qid"]+"::"+r["domain"]:r["retrieval_query"] for r in records}
    ce_inputs=[dict(dataset=r["domain"],domain=r["domain"],qid=r["qid"],
                    query=questions[r["qid"]+"::"+r["domain"]],docs=r["docs"]) for r in result]
    save(work/"ce-inputs.private.json.gz",dict(rows=ce_inputs,input_sha256=digest(ce_inputs),
         query_sha256=digest([{k:r[k] for k in ("dataset","domain","qid","query")} for r in ce_inputs])))
    save(work/"retrieval.json.gz",dict(rows=result,sha256=digest(result),generation_sha256=gen["sha256"],
                                      encoder=profile,search_seconds=costs))


def rerank(root,work,out):
    packet=load(work/"retrieval.json.gz")
    assert digest(packet["rows"])==packet["sha256"]
    ce_path=work/"ce.private.json.gz"
    if not ce_path.exists():
        launch("score_query_fusion_ce.py","--inputs",work/"ce-inputs.private.json.gz",
               "--data-root",root/"data/track1_tempo","--model",root/"results/ce_ft/v2m3_pool8_e2/best",
               "--output",ce_path,"--checkpoint",work/"ce-progress.private.json.gz","--gpu-fraction",".55")
    ce=load(ce_path)
    assert ce["row_sha256"]==digest(ce["rows"])
    assert ce["input_sha256"]==load(work/"ce-inputs.private.json.gz")["input_sha256"]
    rows=[]
    for r,b in zip(packet["rows"],ce["rows"],strict=True):
        assert r["domain"]==b["domain"] and r["qid"]==b["qid"] and r["docs"]==b["docs"]
        docs=r["docs"]
        index={d:i for i,d in enumerate(docs)}
        old,new=(np.array([index[d] for d in r["pools"][k]]) for k in ("original","expanded"))
        d0,d1=(np.array(r["scores"][k]) for k in ("original","expanded"))
        logits=np.array([v["score"] for v in b["documents"]])
        ranks=build_orders(docs,old,new,d0,d1,logits)
        def z(x,ix):
            sd=x[ix].std()
            return (x-x[ix].mean())/sd if sd>1e-12 else x*0
        for name,pool,dense in (("candidate_only",new,d0),("score_only",old,d1)):
            values=z(dense,pool)+z(logits,pool)
            ranks[name]=[docs[i] for i in pool[np.argsort(-values[pool],kind="stable")]]
        for name,pool in (("original_ce",old),("expanded_ce",new)):
            ranks[name]=[docs[i] for i in pool[np.argsort(-logits[pool],kind="stable")]]
        rows.append({k:r[k] for k in ("qid","domain","cohort","pools","audit","phrases","invalid_json")}|
                    dict(ranks=ranks,costs={a:{k:sum(b["documents"][i][k] for i in pool)
                                              for k in ("model_inputs","input_tokens")}
                                         for a,pool in (("original",old),("expanded",new))}))
    save(out,dict(rows=rows,sha256=digest(rows),retrieval_sha256=packet["sha256"],
                  encoder=packet["encoder"],search_seconds=packet["search_seconds"],ce=ce["new_cost"]))


def grade(root,path,out):
    packet=load(path)
    assert digest(packet["rows"])==packet["sha256"]
    gold=label_bank(packet["rows"],root/"data/track1_tempo",None,"reteco")
    steps={d:read_steps(root/"data/track1_tempo"/d/"qrels_steps_train.txt")
           for d in {r["domain"] for r in packet["rows"]}}
    groups=defaultdict(lambda:defaultdict(list))
    audits=defaultdict(lambda:defaultdict(float))
    references={}
    repo=Path(__file__).resolve().parents[1]
    for panel in (242,191):
        bank=load(repo/f"results/analysis/fifth_ranker_{panel}_20261127.json.gz")
        for r in bank["per_query"]:
            references[r["domain"],r["qid"]]=r["current"]
    assert set(references)=={(r["domain"],r["qid"]) for r in packet["rows"]}
    for r in packet["rows"]:
        d,q,c=r["domain"],r["qid"],r["cohort"]
        g=gold[d,q]
        assert g
        values={}
        rankings=dict(r["ranks"],maintained=references[d,q])
        for a,seq in rankings.items():
            top=set(seq[:10])
            values[a+"/ndcg"]=ndcg_at_k(seq,g,10)
            values[a+"/recall10"]=len(top&g)/len(g)
            if a!="maintained":
                values[a+"/recall100"]=len(set(seq)&g)/len(g)
            required=list(steps[d].get(q,{}).values())
            if required:
                covered=sum(bool(top&s) for s in required)
                values[a+"/steps10"]=covered/len(required)
                values[a+"/all_steps10"]=int(covered==len(required))
        for a in ("expanded","restored"):
            for control in ("original","old_ce2","new_ce2","rrf","maintained"):
                values[a+"_minus_"+control]=values[a+"/ndcg"]-values[control+"/ndcg"]
            delta=values[a+"_minus_original"]
            values[a+"/help"]=int(delta>0)
            values[a+"/harm"]=int(delta<0)
        for a,pool in r["pools"].items():
            values[a+"/oracle"]=ndcg_at_k([doc for doc in pool if doc in g],g,10)
        for a,cost in r["costs"].items():
            for key,v in cost.items():
                values[a+"/"+key]=v
        for k,v in values.items():
            groups[c][k].append((d,q,v))
        audits[c]["n"]+=1
        audits[c]["invalid_json"]+=int(r["invalid_json"])
        audits[c]["empty"]+=int(not r["phrases"])
        for key,value in r["audit"].items():
            audits[c][key]+=value
    metrics={c:{k:bootstrap(v) for k,v in m.items()} for c,m in groups.items()}
    eligible={}
    for a in ("expanded","restored"):
        effects=[m[a+"_minus_original"]["point"] for m in metrics.values()]
        eligible[a]=min(effects)>0 and max(effects)>=.005
    save(out,{k:v for k,v in packet.items() if k!="rows"}|dict(panels=metrics,audits=audits,eligible=eligible))
    print({c:{a:round(m[a+"/ndcg"]["point"],5) for a in
              ("original","expanded","restored","old_ce2","new_ce2","rrf")} for c,m in metrics.items()},eligible)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("retrieve","rerank","grade"))
    for k in ("root","work","output"):
        cli.add_argument("--"+k,type=Path,required=k!="output")
    a=cli.parse_args()
    with threadpool_limits(limits=2):
        if a.stage=="retrieve":
            retrieve(a.root,a.work)
        elif a.stage=="grade":
            grade(a.root,a.work/"predictions.json.gz",a.output)
        else:
            rerank(a.root,a.work,a.output)
