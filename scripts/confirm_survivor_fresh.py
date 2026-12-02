"""Reserve unused two-hop questions and run the frozen label-free extractor."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from benchmark_pairwise_replacement_v2 import terms
from confirm_ordinary_nominations import scan_ids,launch
from confirm_reference_scale import load,file_hash,write
from eval_balanced_evidence_pairs import external
from generate_evidence_followups import generate
from lib_reteco import load_corpus
from score_query_fusion_ce import digest
from score_specialist_shortlists import evidence
from test_deep_nominations import save


def reserve(root,work):
    repo=Path(__file__).resolve().parents[1]
    assert not (work/"reservation.json").exists()
    seen,n=scan_ids(repo,root)
    source=root/"data/external_evidence_20261129"
    _,items=external(source,"musique",10000)
    def norm(r):
        return " ".join(r["query"].casefold().split())
    group=[r for r in items if r["group"]=="2-hop"]
    unavailable={norm(r) for r in items if r["qid"] in seen["musique"]}
    unavailable.update(norm(r) for r in group[:900])
    choices=[]
    for position,r in enumerate(group[900:],901):
        if r["qid"] in seen["musique"] or norm(r) in unavailable:
            continue
        unavailable.add(norm(r))
        choices.append((position,r))
    chosen=choices[:128]
    assert chosen
    rows=[dict(dataset="musique",domain="2-hop",cohort="fresh128",qid=r["qid"],query=r["query"],size="external")
          for _,r in chosen]
    work.mkdir(exist_ok=True)
    plan=dict(qids=[r["qid"] for r in rows],positions=[i for i,_ in chosen],available=len(choices),
              requested=128,selected=len(rows),previous_explicit_ids=len(seen["musique"]),overlap=0,
              scanned_files=n,query_sha256=digest(rows),source_sha256=file_hash(source/"musique-dev.jsonl"))
    save(work/"questions.private.json.gz",dict(rows=rows,query_sha256=digest(rows)))
    write(work/"reservation.json",plan)
    write(repo/"results/analysis/survivor_fresh_reservation_20261202.json",plan)
    print("reserved",len(rows),"of",len(choices),"available",flush=True)


def prepare(root,work):
    raw=load(work/"questions.private.json.gz")
    plan=load(work/"reservation.json")
    assert digest(raw["rows"])==raw["query_sha256"]==plan["query_sha256"]
    enc=work/"original-encoder"
    checkpoint=root/"experiments/query-data-coverage-20261130/seed431/large-transfer-e8.pt"
    if not (enc/"summary.json").exists():
        launch("encode_fixed_query_adapters.py","--inputs",work/"questions.private.json.gz",
               "--model",root/"models/mxbai-embed-large-v1","--output",enc,
               "--adapter","adapted="+str(checkpoint),"--gpu-fraction",".25")
    profile=load(enc/"summary.json")
    encoded_rows=[{k:r[k] for k in ("dataset","domain","qid","query","size")} for r in raw["rows"]]
    assert profile["query_sha256"]==digest(encoded_rows)
    assert profile["source_query_sha256"]==plan["query_sha256"]
    assert profile["checkpoint_sha256"]["adapted"]==file_hash(checkpoint)
    study=root/"experiments/query-data-coverage-20261130/confirmation/musique"
    corpuspath=study/"data/track1_tempo/musique/documents.jsonl"
    assert file_hash(corpuspath)==load(study/"transfer-plan.json")["corpus_sha256"]
    ids,texts=load_corpus(corpuspath.parent)
    docs=np.load(study/f"emb/doc_emb_mxbai_{len(ids)}.npy",mmap_mode="r")
    vectors=np.load(enc/"vectors-adapted.npy")
    tick=perf_counter()
    orders=np.argsort(-(vectors@docs.T),axis=1,kind="stable")[:,:100]
    search_seconds=perf_counter()-tick
    rows,pools=[],[]
    for r,order in zip(raw["rows"],orders,strict=True):
        snippets=[" ".join(evidence(texts[i],terms(r["query"]),"dispersed").split()[:160]) for i in order[:3]]
        rows.append(dict(r,excerpts=snippets,placebo=[]))
        pools.append({k:r[k] for k in ("qid","domain","cohort")}|dict(dataset="musique",pools={"base":[ids[i] for i in order]}))
    save(work/"inputs.private.json.gz",dict(rows=rows,sha256=digest(rows)))
    save(work/"original-pools.json.gz",dict(rows=pools,sha256=digest(pools),search_seconds=search_seconds,
                                          encoder=profile,corpus_sha256=file_hash(corpuspath)))
    print("first retrieval frozen",len(rows),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("reserve","prepare","extract"))
    cli.add_argument("--root",type=Path,required=True)
    cli.add_argument("--work",type=Path,required=True)
    a=cli.parse_args()
    with threadpool_limits(limits=1):
        if a.stage=="reserve":
            reserve(a.root,a.work)
        elif a.stage=="prepare":
            prepare(a.root,a.work)
        else:
            generate(a.root,a.work,True,True)
