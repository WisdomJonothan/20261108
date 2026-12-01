"""Compare two retrieval backbones given identical raw or cleaned native question text."""
import argparse
from collections import defaultdict
from pathlib import Path
from time import perf_counter
import numpy as np
from threadpoolctl import threadpool_limits

from benchmark_pairwise_replacement_v2 import strip_html
from check_head_release import label_bank
from confirm_reference_scale import file_hash,load
from ir_metrics import ndcg_at_k
from score_query_fusion_ce import digest
from test_deep_nominations import save
from test_qwen_embedding_backbone import predict
from test_support_anchors import bootstrap


def questions(root):
    base=root/"experiments/query-data-coverage-20261130"
    rows=load(base/"prepared/prepared.json.gz")["queries"]
    meta=load(base/"merged-vectors/summary.json")["queries"]
    assert [(r['dataset'],r['domain'],r['qid']) for r in meta]==[(r['dataset'],r['domain'],r['qid']) for r in rows]
    return rows


def rerun_adapter(root,work):
    import torch
    from transformers import AutoModel,AutoTokenizer
    from train_step_query_adapter import HELD,PREFIX,install_adapters,load_adapter,query_vectors,reset_adapters
    base=root/"experiments/query-data-coverage-20261130/seed431"
    rows=questions(root)
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(.35)
    started=perf_counter()
    model_dir=root/"models/mxbai-embed-large-v1"
    model=AutoModel.from_pretrained(model_dir,local_files_only=True,torch_dtype=torch.bfloat16,
                                    attn_implementation="sdpa").to("cuda")
    tok=AutoTokenizer.from_pretrained(model_dir,local_files_only=True)
    paths=install_adapters(model)
    reset_adapters(paths,431)
    profiles={}
    encoded={}
    for surface in ("raw","clean"):
        strings=[r["query"] for r in rows]
        if surface=="clean":
            strings=[" ".join(strip_html(s).split()) for s in strings]
        encoded[surface]=[tok(PREFIX+s,truncation=True,max_length=512) for s in strings]
    setup=perf_counter()-started
    original=np.load(base/"vectors-large_e8.npy")
    clean=np.full_like(original,np.nan)
    replay=np.full_like(original,np.nan)
    for fold,held in enumerate(HELD):
        selected=[i for i,r in enumerate(rows) if r["dataset"]=="reteco" and r["domain"] in held]
        checkpoint=base/f"large-{fold}-e8.pt"
        load_adapter(paths,torch.load(checkpoint,map_location="cpu",weights_only=True))
        raw,raw_cost=query_vectors(model,tok,encoded["raw"],selected)
        wanted=original[selected]
        max_err=float(np.abs(raw-wanted).max())
        min_cos=float(np.min(np.sum(raw*wanted,axis=1)/(np.linalg.norm(raw,axis=1)*np.linalg.norm(wanted,axis=1))))
        matches=int(np.all(raw==wanted,axis=1).sum())
        replay[selected]=raw
        assert min_cos>0.9999
        clean[selected],clean_cost=query_vectors(model,tok,encoded["clean"],selected)
        profiles[fold]=dict(raw=raw_cost,clean=clean_cost,bitwise_queries=matches,n=len(selected),
                            max_component_error=max_err,min_cosine=min_cos,weights_sha256=file_hash(checkpoint))
        print('fold replay',fold,matches,len(selected),min_cos,max_err,flush=True)
    assert sum(r["n"] for r in profiles.values())==883
    np.save(work/"matched-clean-adapter.npy",clean,allow_pickle=False)
    np.save(work/"matched-raw-adapter.npy",replay,allow_pickle=False)
    save(work/"matched-adapter-audit.json.gz",dict(profiles=profiles,setup_seconds=setup,
                                                   gpu=torch.cuda.get_device_name()))


def grade(root,work,out):
    primary=load(work/"qwen-embedding.json.gz")
    archived=load(work/"qwen-matched-raw.json.gz")
    raw=load(work/"qwen-matched-rescored-raw.json.gz")
    clean=load(work/"qwen-matched-clean.json.gz")
    for packet in (primary,archived,raw,clean):
        assert packet["sha256"]==digest(packet["rows"])
        assert packet["model_sha256"]==primary["model_sha256"]
        for domain,profile in packet["profiles"].items():
            assert profile["document_vectors_sha256"]==primary["profiles"][domain]["document_vectors_sha256"]
    gold=label_bank(primary["rows"],root/"data/track1_tempo",None,"reteco")
    metric=defaultdict(lambda:defaultdict(list))
    agreement=defaultdict(int)
    for p,b,r,c in zip(primary["rows"],archived["rows"],raw["rows"],clean["rows"],strict=True):
        key=(p["domain"],p["qid"],p["size"])
        assert key==(r["domain"],r["qid"],r["size"])==(c["domain"],c["qid"],c["size"])
        assert p["rankings"]["adapted"]==b["rankings"]["adapted"]
        assert key==(b["domain"],b["qid"],b["size"])
        for arm in ("generic","task"):
            assert p["rankings"][arm]==c["rankings"][arm]
            assert b["rankings"][arm]==r["rankings"][arm]
        for arm in r["rankings"]:
            agreement[arm]+=int(b["rankings"][arm]==r["rankings"][arm])
        d,q,n=key
        g=gold[d,q]
        for end,score in (("ndcg",lambda seq:ndcg_at_k(seq,g,10)),("recall",lambda seq:len(set(seq)&g)/len(g))):
            scores={}
            for surface,row in (("raw",r),("clean",c)):
                for arm,seq in row["rankings"].items():
                    scores[surface+"/"+arm]=score(seq)
                for arm in ("generic","task","generic_fusion","task_fusion"):
                    scores[surface+"/"+arm+"_minus_adapted"]=scores[surface+"/"+arm]-scores[surface+"/adapted"]
            for arm in r["rankings"]:
                scores["clean_minus_raw/"+arm]=scores["clean/"+arm]-scores["raw/"+arm]
                scores["replayed_minus_archived_raw/"+arm]=scores["raw/"+arm]-score(b["rankings"][arm])
            for name,value in scores.items():
                metric[n][name+"/"+end].append((d,q,value))
    summaries={n:{k:bootstrap(v) for k,v in m.items()} for n,m in metric.items()}
    save(out,dict(panels=summaries,raw_sha256=raw["sha256"],clean_sha256=clean["sha256"],
                  archived_raw_sha256=archived["sha256"],replayed_top10_matches=agreement,
                  primary_sha256=primary["sha256"],adapter_audit=load(work/"matched-adapter-audit.json.gz"),
                  raw_profiles=raw["profiles"],clean_profiles=clean["profiles"]))
    for n,metrics in summaries.items():
        print(n,{k:metrics[k+"/ndcg"]["point"] for k in ("raw/adapted","raw/task","raw/task_fusion","clean/adapted","clean/task","clean/task_fusion")})


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("adapter","raw","replayed_raw","clean","grade"))
    for name in ("root","work","output"):
        cli.add_argument("--"+name,type=Path,required=name!="output")
    a=cli.parse_args()
    with threadpool_limits(limits=1):
        if a.stage=="adapter":
            rerun_adapter(a.root,a.work)
        elif a.stage in ("raw","replayed_raw"):
            rows=questions(a.root)
            lookup={(r["domain"],r["qid"]):r["query"] for r in rows if r["dataset"]=="reteco"}
            if a.stage=="raw":
                predict(a.root,a.work,a.work/"qwen-matched-raw.json.gz",raw_questions=lookup)
            else:
                predict(a.root,a.work,a.work/"qwen-matched-rescored-raw.json.gz",raw_questions=lookup,
                        adapted_vectors=a.work/"matched-raw-adapter.npy")
        elif a.stage=="clean":
            predict(a.root,a.work,a.work/"qwen-matched-clean.json.gz",adapted_vectors=a.work/"matched-clean-adapter.npy")
        else:
            grade(a.root,a.work,a.output)
