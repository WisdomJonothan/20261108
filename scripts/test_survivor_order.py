"""Hold newcomer slots fixed and restore old relative document order."""
import argparse
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from check_head_release import label_bank
from confirm_reference_scale import load
from lib_reteco import load_corpus
from score_query_fusion_ce import digest
from test_deep_nominations import save
from test_support_anchors import bootstrap
from trace_external_evidence_chain import support_roles
import json


def build_orders(docs,old,new,old_dense,new_dense,logits):
    index={d:i for i,d in enumerate(docs)}
    def z(x,ref):
        sd=x[ref].std()
        return (x-x[ref].mean())/sd if sd>1e-12 else np.zeros(len(x))
    def rank(pool,values):
        return [docs[i] for i in pool[np.argsort(-values[pool],kind="stable")]]
    old_order=rank(old,z(old_dense,old)+z(logits,old))
    new_order=rank(new,z(new_dense,new)+z(logits,new))
    oldset=set(old_order)
    def restore(reference):
        existing=iter(d for d in reference if d in set(new_order))
        seq=[next(existing) if d in oldset else d for d in new_order]
        assert len(seq)==len(set(seq))==100
        assert [(i,d) for i,d in enumerate(seq) if d not in oldset]==[
            (i,d) for i,d in enumerate(new_order) if d not in oldset]
        assert [d for d in seq if d in oldset]==[d for d in reference if d in set(new_order)]
        return seq
    ranks={"original":old_order,"expanded":new_order,"restored":restore(old_order),
           "ce_restore":restore(rank(old,logits)),
           "old_ce2":rank(new,z(old_dense,new)+2*z(logits,new)),
           "new_ce2":rank(new,z(new_dense,new)+2*z(logits,new))}
    scores=np.zeros(len(docs))
    for seq in (rank(new,old_dense),rank(new,logits)):
        for j,d in enumerate(seq,1):
            scores[index[d]]+=1/(60+j)
    ranks["rrf"]=rank(new,scores)
    return ranks


def predict(root,work,out,expanded_work=None,original_encoders=None):
    started=perf_counter()
    bank=load(work/"predictions.json.gz")
    ce=load(work/"ce.private.json.gz")
    assert digest(bank["rows"])==bank["sha256"]
    assert digest(ce["rows"])==ce["row_sha256"]==bank["ce_sha256"]
    original={}
    for folder in (original_encoders or (root/"experiments/ordinary-nomination-confirmation-20261201/musique/encoder",
                   root/"experiments/two-probe-external-20261202/encoder")):
        meta=load(folder/"summary.json")["queries"]
        mat=np.load(folder/"vectors-adapted.npy")
        for r,v in zip(meta,mat,strict=True):
            assert r["qid"] not in original
            original[r["qid"]]=v
    folder=(expanded_work or root/"experiments/evidence-followups-20261202/extractive-exact-input")/"encoder"
    meta=load(folder/"summary.json")["queries"]
    ix={r["qid"]:i for i,r in enumerate(meta)}
    expanded=np.load(folder/"vectors-adapted.npy")
    study=root/"experiments/query-data-coverage-20261130/confirmation/musique"
    ids,_=load_corpus(study/"data/track1_tempo/musique")
    lookup={d:i for i,d in enumerate(ids)}
    corpus=np.load(study/f"emb/doc_emb_mxbai_{len(ids)}.npy",mmap_mode="r")
    rows=[]
    loop_start=perf_counter()
    for r,b in zip(bank["rows"],ce["rows"],strict=True):
        q=r["qid"]
        assert q==b["qid"] and r["domain"]==b["domain"]
        docs=b["docs"]
        index={d:i for i,d in enumerate(docs)}
        old,new=(np.array([index[d] for d in r["pools"][a]]) for a in ("original","expanded"))
        mat=corpus[[lookup[d] for d in docs]]
        old_dense=(mat@original[q]).astype(float)
        new_dense=(mat@expanded[ix[q+"::evidence"]]).astype(float)
        logits=np.array([v["score"] for v in b["documents"]])
        ranks=build_orders(docs,old,new,old_dense,new_dense,logits)
        assert ranks["original"][:10]==r["ranks"]["original/original/joint"]
        assert ranks["expanded"][:10]==r["ranks"]["expanded/expanded/joint"]
        rows.append({k:r[k] for k in ("qid","domain","cohort","pools")}|dict(ranks=ranks))
    assert len(rows)==len(bank["rows"])
    save(out,dict(rows=rows,sha256=digest(rows),source_sha256=bank["sha256"],
                  upstream_ce=bank["cost"],cpu_seconds=perf_counter()-started,
                  ordering_seconds=perf_counter()-loop_start))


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
        def dcg(seq,subset):
            return sum(1/np.log2(i+2) for i,doc in enumerate(seq[:10]) if doc in subset)
        ideal=sum(1/np.log2(i+2) for i in range(min(10,len(g))))
        values={}
        oldset,newset=map(set,(r["pools"]["original"],r["pools"]["expanded"]))
        for a,seq in r["ranks"].items():
            top=set(seq[:10])
            values[a+"/ndcg"]=dcg(seq,g)/ideal
            values[a+"/final"]=len(top&final)/len(final)
            values[a+"/bridge"]=len(top&bridge)/len(bridge)
            values[a+"/all"]=int(g<=top)
            if a in ("expanded","restored","ce_restore"):
                values[a+"/entrants"]=dcg(seq,g&(newset-oldset))/ideal
                values[a+"/exits"]=-dcg(r["ranks"]["original"],g&(oldset-newset))/ideal
                values[a+"/survivors"]=(dcg(seq,g&oldset&newset)-
                                        dcg(r["ranks"]["original"],g&oldset&newset))/ideal
                assert abs(sum(values[a+"/"+k] for k in ("entrants","exits","survivors"))-
                           (values[a+"/ndcg"]-values["original/ndcg"]))<1e-9
        for a in r["ranks"]:
            values["restored_minus_"+a]=values["restored/ndcg"]-values[a+"/ndcg"]
            values[a+"_minus_original"]=values[a+"/ndcg"]-values["original/ndcg"]
        for k,v in values.items():
            groups[c][k].append((d,q+"_single",v))
    metrics={c:{k:bootstrap(v) for k,v in m.items()} for c,m in groups.items()}
    primary=all(m["restored_minus_"+k]["point"]>0 for m in metrics.values() for k in ("original","expanded"))
    primary &= max(m["restored_minus_original"]["point"] for m in metrics.values())>=.005
    controls=all(m["restored_minus_"+k]["point"]>0 for m in metrics.values() for k in ("old_ce2","new_ce2","rrf"))
    save(out,{k:v for k,v in p.items() if k!="rows"}|dict(metrics=metrics,primary_gate=primary,control_gate=controls))
    print({c:{k:round(m[k+"/ndcg"]["point"],5) for k in ("original","expanded","restored","old_ce2","new_ce2","rrf")}
           for c,m in metrics.items()},primary,controls)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("predict","grade"))
    cli.add_argument("--expanded-work",type=Path)
    cli.add_argument("--original-encoder",type=Path,action="append")
    for k in ("root","work","frozen","output"):
        cli.add_argument("--"+k,type=Path,required=k in ("root","frozen"))
    a=cli.parse_args()
    with threadpool_limits(limits=1):
        if a.stage=="predict":
            predict(a.root,a.work,a.frozen,a.expanded_work,a.original_encoder)
        else:
            grade(a.root,a.frozen,a.output)
