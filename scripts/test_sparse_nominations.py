"""Fixed-pool SPLADE scoring, expansion decomposition, and one-edit nominations."""
import argparse
from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy import sparse
from threadpoolctl import threadpool_limits

from check_head_release import label_bank
from confirm_reference_scale import load, file_hash
from eval_fifth_ranker import query_text
from ir_metrics import ndcg_at_k
from score_query_fusion_ce import digest
from test_deep_nominations import save
from test_support_anchors import bootstrap
from test_training_answer_signal import zscore


MODEL_SHA = "c16fced81589f81555499208ff7626ee28870c6dc7d4d053c552ff20f3363b0c"
SECTIONS = ("literal", "query_only", "document_only", "neither")


def merge_cost(cost, entry):
    for key, value in entry.items():
        if key.startswith("peak_"):
            cost[key] = max(cost.get(key, 0), value)
        else:
            cost[key] = cost.get(key, 0) + value


def encode(texts, tok, model, batch_size):
    import torch
    t = perf_counter()
    full, observed = [], []
    cost = dict(inputs=len(texts), batches=0, tokens=0, padded_tokens=0, truncated=0,
                guard_clipped=sum(len(s)>51200 for s in texts), raw_tokens_after_guard=0)
    specials = set(tok.all_special_ids)
    torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        for j in range(0, len(texts), batch_size):
            batch = [s[:51200] for s in texts[j:j+batch_size]]
            raw = tok(batch, add_special_tokens=False, truncation=False, verbose=False)["input_ids"]
            n_special = tok.num_special_tokens_to_add(pair=False)
            cost["raw_tokens_after_guard"] += sum(len(r)+n_special for r in raw)
            cost["truncated"] += sum(len(r)+n_special>512 for r in raw)
            enc = tok(batch, max_length=512, padding=True, truncation=True, return_tensors="pt")
            mask = enc["attention_mask"]
            cost["tokens"] += int(mask.sum())
            cost["padded_tokens"] += int(mask.numel())
            ids = enc["input_ids"].tolist()
            logits = model(**enc.to("cuda")).logits
            logits.masked_fill_(~enc["attention_mask"].bool()[:,:,None], -torch.inf)
            vec = logits.amax(dim=1).float().clamp_min_(0).log1p_()
            if j==0:
                canonical = torch.log1p(torch.relu(logits[0].float())).amax(dim=0)
                assert torch.allclose(canonical, vec[0], atol=1e-6, rtol=1e-6)
            values = sparse.csr_matrix(vec.cpu().numpy())
            assert np.isfinite(values.data).all()
            full.append(values)
            rowmasks = [np.isin(values.indices[values.indptr[k]:values.indptr[k+1]],
                                list(set(seq) - specials)) for k,seq in enumerate(ids)]
            literal = values.copy()
            literal.data *= np.concatenate(rowmasks)
            literal.eliminate_zeros()
            observed.append(literal)
            cost["batches"] += 1
            del logits, vec
    cost.update(seconds=perf_counter()-t, peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
    return sparse.vstack(full,format="csr"), sparse.vstack(observed,format="csr"), cost


def encode_corpus(cache, ids, texts, tok, model, batch):
    key=digest([MODEL_SHA,ids,digest(texts),batch,512,51200,"sdpa-fp16-log1p-max-f32-v1"])
    folder = cache/key
    folder.mkdir(parents=True,exist_ok=True)
    full, obs, cost = [], [], {}
    for offset in range(0,len(texts),256):
        path = folder / f"{offset}.npz"
        if not path.exists():
            a,b,c=encode(texts[offset:offset+256],tok,model,batch)
            tmp=path.with_suffix(".tmp.npz")
            np.savez_compressed(tmp,a=a.data,ai=a.indices,ap=a.indptr,b=b.data,bi=b.indices,bp=b.indptr,
                                shape=a.shape,cost=json.dumps(c))
            tmp.replace(path)
        with np.load(path,allow_pickle=False) as v:
            shape=tuple(v["shape"])
            full.append(sparse.csr_matrix((v["a"],v["ai"],v["ap"]),shape=shape))
            obs.append(sparse.csr_matrix((v["b"],v["bi"],v["bp"]),shape=shape))
            merge_cost(cost,json.loads(str(v["cost"])))
    return sparse.vstack(full,format="csr"), sparse.vstack(obs,format="csr"), cost


def rank(pool, scores):
    return [pool[j] for j in np.argsort(-scores, kind="stable")[:10]]


def predict(root,work,out,batch, model_dir):
    import torch
    from transformers import AutoModelForMaskedLM,AutoTokenizer
    t=perf_counter()
    assert file_hash(model_dir/"pytorch_model.bin")==MODEL_SHA
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.34)
    tok=AutoTokenizer.from_pretrained(model_dir,local_files_only=True)
    net, loading=AutoModelForMaskedLM.from_pretrained(model_dir,local_files_only=True,weights_only=True,
                use_safetensors=False,torch_dtype=torch.float16,attn_implementation="sdpa",
                output_loading_info=True)
    assert not loading.get("missing_keys") and not loading.get("mismatched_keys"), loading
    loading = {k: sorted(v) if isinstance(v, set) else v for k, v in loading.items()}
    net=net.to("cuda").eval()
    torch.cuda.synchronize()
    setup=perf_counter()-t
    native=load(work/"inputs.private.json.gz")["rows"]
    native={(r["domain"],r["qid"]):r for r in native}
    probes=load(work/"two-probe.json.gz")
    assert digest(probes["rows"])==probes["sha256"]
    base=root/"experiments/query-data-coverage-20261130"
    meta=load(base/"merged-vectors/summary.json")["queries"]
    qi={(r["domain"],r["qid"]):i for i,r in enumerate(meta) if r["dataset"]=="reteco"}
    qvec=np.load(base/"seed431/vectors-large_e8.npy",mmap_mode="r")
    groups=defaultdict(list)
    for r in probes["rows"]:
        groups[r["domain"]].append(r)
    results=[]; profiles={}
    for d, rows in sorted(groups.items()):
        started=perf_counter()
        src=root/"data/track1_tempo"/d
        wanted={doc for r in rows for doc in native[d,r["qid"]]["head"]+r["pools"]["base"]+r["pools"]["disagreement"]}
        texts,positions={},{}
        with (src/"documents.jsonl").open(encoding="utf8") as f:
            for n,line in enumerate(f,1):
                doc=json.loads(line)
                if doc["id"] in wanted:
                    texts[doc["id"]]=doc["content"]
                    positions[doc["id"]]=n-1
        assert set(texts)==wanted
        ids=sorted(wanted,key=lambda k:(len(texts[k]),k))
        idx={k:i for i,k in enumerate(ids)}
        dense=np.load(root/"emb"/f"doc_emb_mxbai_{n}.npy",mmap_mode="r")
        docs,lit_docs,dcost=encode_corpus(work/"splade-cache"/d,ids,[texts[k] for k in ids],tok,net,batch)
        questions=query_text(src/"examples_train.jsonl",{r["qid"] for r in rows})
        qs,lqs,qcost=encode([questions[r["qid"]] for r in rows],tok,net,batch)
        begin=perf_counter()
        max_err=0.
        rounding_differences=0
        for j,r in enumerate(rows):
            q=r["qid"]; head=native[d,q]["head"]; b=r["pools"]["base"]; p=r["pools"]["disagreement"]
            assert b==native[d,q]["top100"]
            keys=list(dict.fromkeys(b+p+head)); loc={k:i for i,k in enumerate(keys)}
            ix=[idx[k] for k in keys]
            dd=docs[ix]; ld=lit_docs[ix]
            dot=lambda docs_,q_: np.asarray((docs_.astype(np.float64) @ q_.astype(np.float64).T).toarray()).ravel()
            qobs=lqs[j]; qexp=qs[j]-qobs; ed=dd-ld
            scores=dict(full=dot(dd,qs[j]),literal=dot(ld,qobs),query_only=dot(ed,qobs),
                        document_only=dot(ld,qexp),neither=dot(ed,qexp))
            err=np.max(np.abs(sum(scores[k] for k in SECTIONS)-scores["full"]))
            assert err<1e-7
            max_err=max(max_err,err)
            scores["dense"]=dense[[positions[k] for k in keys]].astype(float)@qvec[qi[d,q]].astype(float)
            assert np.max(np.diff(scores["dense"][[loc[k] for k in b]]))<.0001
            ranks={"maintained":head}
            for name,pool in (("original",b),("probe",p)):
                at=[loc[k] for k in pool]
                raw={a:s[at] for a,s in scores.items()}
                for a,s in raw.items():
                    ranks[name+"/"+a]=rank(pool,s)
                for a in ("full",*SECTIONS):
                    ranks[name+"/fusion_"+a]=rank(pool,zscore(raw["dense"])+zscore(raw[a]))
            rounding_differences += int(ranks["original/dense"]!=b[:10])
            ranks["original/recomputed_dense"]=ranks["original/dense"]
            ranks["original/dense"]=b[:10]
            candidates=[k for k in p if k not in set(b+head)]
            decisions={}
            for a in ("dense","full","literal"):
                values=scores[a]
                tx=[values[loc[k]] for k in head[7:]]
                entrant=max(candidates,key=lambda k:values[loc[k]]) if candidates else None
                pos=7+int(np.argmin(tx))
                accepted=bool(entrant is not None and values[loc[entrant]]>np.median(tx))
                seq=head.copy()
                if accepted:seq[pos]=entrant
                decisions[a]=dict(accepted=accepted,pos=pos,entrant=entrant)
                ranks["edit/"+a]=seq
            for a in ("full","literal","dense"):
                ranks["head/"+a]=rank(head,zscore(1/np.log2(np.arange(2,12)))+zscore(scores[a][[loc[k] for k in head]]))
            results.append(dict(domain=d,qid=q,size=r["size"],ranks=ranks,pools={"original":b,"probe":p},
                                selected=decisions,docs=keys,scores={k:v.tolist() for k,v in scores.items()}))
        profiles[d]=dict(doc=dcost,query=qcost,unique_docs=len(ids),max_reconstruction_error=max_err,
                         rebuilt_dense_head_differences=rounding_differences,
                         lookup_seconds=perf_counter()-begin,seconds=perf_counter()-started)
        print(d,len(ids),dcost["seconds"],flush=True)
    assert len(results)==433
    save(out,dict(rows=results,sha256=digest(results),profiles=profiles,model_sha256=MODEL_SHA,loading=loading,
                  setup_seconds=setup,torch=torch.__version__,gpu=torch.cuda.get_device_name(),batch=batch))


def grade(root,frozen,out):
    p=load(frozen); rows=p["rows"]
    assert digest(rows)==p["sha256"]
    gold=label_bank(rows,root/"data/track1_tempo",None,"reteco")
    obs=defaultdict(lambda:defaultdict(list))
    counts=defaultdict(lambda:defaultdict(lambda:defaultdict(int)))
    for r in rows:
        d,q,n=r["domain"],r["qid"],str(r["size"])
        g=gold[d,q]; groups=obs[n]
        vals={a:ndcg_at_k(seq,g,10) for a,seq in r["ranks"].items()}
        scores=r["scores"]
        assert np.allclose(sum(np.asarray(scores[k]) for k in SECTIONS),scores["full"],rtol=0,atol=1e-7)
        ix={k:i for i,k in enumerate(r["docs"])}
        for where in ("original","probe"):
            final=[ix[k] for k in r["ranks"][where+"/fusion_full"]]
            total=sum(scores["full"][i] for i in final)
            if total:
                for k in SECTIONS:
                    fraction=sum(scores[k][i] for i in final)/total
                    groups[where+"/score_fraction_"+k].append((d,q,fraction))
        for a,v in vals.items():groups[a].append((d,q,v))
        for s in ("original","probe"):
            pool=r["pools"][s]
            oracle=sorted(pool,key=lambda doc:doc not in g)
            groups[s+"/oracle"].append((d,q,ndcg_at_k(oracle,g,10)))
        for a,seq in r["ranks"].items():
            if a.startswith("probe/"):
                fresh=set(r["pools"]["probe"])-set(r["pools"]["original"])
                groups[a+"/entrants"].append((d,q,len(set(seq)&fresh)))
                groups[a+"/relevant_entrants"].append((d,q,len(set(seq)&fresh&g)))
                idcg=sum(1/np.log2(i+2) for i in range(min(10,len(g))))
                gain=sum(1/np.log2(i+2) for i,k in enumerate(seq) if k in fresh and k in g)/idcg
                groups[a+"/entrant_ndcg_contribution"].append((d,q,gain))
        for a, decision in r["selected"].items():
            c=counts[n][a]
            if decision["accepted"]:
                c["accepted"]+=1
                delta=vals["edit/"+a]-vals["maintained"]
                c["help" if delta>0 else "harm" if delta<0 else "neutral"]+=1
        for a,b in (("edit/full","maintained"),("edit/full","edit/literal"),("edit/full","edit/dense"),
                    ("original/fusion_full","original/dense"),("probe/fusion_full","probe/dense"),
                    ("original/fusion_full","original/fusion_literal"),("head/full","maintained"),
                    ("probe/fusion_full","original/fusion_full")):
            groups[a+" minus "+b].append((d,q,vals[a]-vals[b]))
    panels={n:{k:bootstrap(v) for k,v in m.items()} for n,m in obs.items()}
    ds=[m["edit/full minus maintained"]["point"] for m in panels.values()]
    rule=min(ds)>0 and max(ds)>=.003 and all(m["edit/full minus edit/literal"]["point"]>0 for m in panels.values())
    idx=all(m["original/fusion_full minus original/dense"]["point"]>=.01 for m in panels.values())
    save(out,dict({k:v for k,v in p.items() if k!="rows"},panels=panels,counts=counts,edit_gate=rule,index_numeric_gate=idx))
    print("edit gate",rule,"index gate",idx,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("predict","grade"))
    for k in ("root","work","frozen","output","model"):
        parser.add_argument("--"+k,type=Path,required=k in ("root","frozen"))
    parser.add_argument("--batch",type=int,default=6)
    a=parser.parse_args()
    with threadpool_limits(limits=1):
        if a.stage=="predict":
            predict(a.root,a.work,a.frozen,a.batch,a.model or a.root/"models/splade-ensembledistil-49cf4c7")
        else:
            grade(a.root,a.frozen,a.output)
