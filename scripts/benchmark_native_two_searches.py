"""Measure native query encoding and resident-index search on the locked 13-query cost sample."""
import argparse
import gzip
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from search_locked_native_index import digest,exact,file_sha


def read(path):
    with gzip.open(path,'rt',encoding='utf8') as stream:return json.load(stream)


def write(path,packet):
    path.write_text(json.dumps(packet,ensure_ascii=False,indent=2)+'\n',encoding='utf8')


def prepare(root,work,public):
    plan=read(public/'native_second_retriever_cost_lock_20261203.json.gz')
    packet=read(root/'experiments/second-retriever-order-20261203/queries.private.json.gz')
    candidates=read(root/'experiments/second-retriever-order-20261203/retrieval.json.gz')
    assert digest(plan['rows'])==plan['sha256'] and digest(candidates['rows'])==plan['retrieval_sha256']
    lookup={(r['domain'],r['qid']):r for r in packet['rows']}
    ranks={(r['domain'],r['qid']):r for r in candidates['rows']}
    rows=[lookup[r['domain'],r['qid']] for r in plan['rows']]
    assert len(rows)==13
    with gzip.open(work/'queries.private.json.gz','wt',encoding='utf8') as out:
        json.dump(dict(rows=rows,sha256=digest(rows),query_caps=[2048],instruction=packet['instruction'],
               source_corpora=packet['source_corpora']),out,separators=(',',':'))
    write(work/'reference.json',dict(rows=[ranks[r['domain'],r['qid']] for r in rows],plan_sha256=plan['sha256']))


def first(root,work):
    import torch
    from transformers import AutoModel,AutoTokenizer
    from run_dense_generic import encode
    refs=json.loads((work/'reference.json').read_text(encoding='utf8'))
    packet=read(work/'queries.private.json.gz')
    modelpath=root/'models/mxbai-embed-large-v1'
    model_hash=file_sha(modelpath/'model.safetensors')
    expected=json.loads((root/'github_repo/results/analysis/longmemeval_date_lock_20261203.json').read_text(encoding='utf8'))
    assert model_hash==expected['model_sha256']['dense_sha256']
    tok=AutoTokenizer.from_pretrained(modelpath,local_files_only=True)
    torch.set_num_threads(4);torch.cuda.set_per_process_memory_fraction(.65)
    model=AutoModel.from_pretrained(modelpath,torch_dtype=torch.float16,local_files_only=True).eval().cuda()
    rows=[]
    for r,ref in zip(packet['rows'],refs['rows'],strict=True):
        domain=r['domain'];assert r['qid']==ref['qid']
        corpus=root/'data/track1_tempo'/domain/'documents.jsonl'
        assert file_sha(corpus)==packet['source_corpora'][domain]['corpus_sha256']
        with corpus.open(encoding='utf8') as stream:ids=[json.loads(l)['id'] for l in stream if l.strip()]
        path=root/'emb'/f'doc_emb_mxbai_{len(ids)}.npy'
        assert file_sha(path)==packet['source_corpora'][domain]['embedding_sha256']
        vec=torch.from_numpy(np.load(path)).cuda()
        raw='Represent this sentence for searching relevant passages: '+r['query']
        tokens=len(tok(raw[:51200],truncation=True,max_length=512)['input_ids'])
        torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
        start=perf_counter()
        emb=encode([raw],model,tok,'cuda',1,512,'mean','cost')
        torch.cuda.synchronize();mid=perf_counter()
        scores=vec @ torch.from_numpy(emb[0]).cuda()
        chosen=[ids[i] for i in torch.topk(scores,1000).indices.tolist()]
        elapsed=perf_counter()-mid
        rows.append(dict(domain=domain,qid=r['qid'],encoder_seconds=mid-start,search_seconds=elapsed,real_tokens=tokens,
                         inputs=1,forwards=1,top100_overlap=len(set(chosen[:100])&set(ref['first'])),
                         top100_identical=chosen[:100]==ref['first'],peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                         peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20))
        del vec,scores
    write(work/'first-cost.json',dict(rows=rows,sha256=digest(rows),plan_sha256=refs['plan_sha256'],device=torch.cuda.get_device_name()))


def second(work,store,corpus):
    packet=read(work/'queries.private.json.gz')
    refs=json.loads((work/'reference.json').read_text(encoding='utf8'))
    qprofile=json.loads((work/'query-profile-2048.json').read_text(encoding='utf8'))
    assert digest(packet['rows'])==qprofile['query_sha256']==packet['sha256']
    assert file_sha(work/'queries-2048.npy')==qprofile['vector_sha256']
    qv=np.load(work/'queries-2048.npy')
    rows=[]
    with threadpool_limits(limits=4):
        for i,(r,ref) in enumerate(zip(packet['rows'],refs['rows'],strict=True)):
            d=r['domain'];assert r['qid']==ref['qid']
            path=corpus/d/'documents.jsonl'
            assert file_sha(path)==packet['source_corpora'][d]['corpus_sha256']
            with path.open(encoding='utf8') as stream:ids=[json.loads(l)['id'] for l in stream if l.strip()]
            profile=json.loads((store/d/'document-profile.json').read_text(encoding='utf8'))
            vectors=store/d/'documents.fp16.npy'
            assert file_sha(vectors)==profile['vector_sha256'] and digest(ids)==profile['ordered_ids_sha256']
            # Resident float16 cache, same blockwise float32 dot product as the 767-query study.
            matrix=np.load(vectors)
            tick=perf_counter()
            values=np.empty(len(ids),np.float32)
            for j in range(0,len(ids),8192):
                block=matrix[j:j+8192].astype(np.float32)
                values[j:j+len(block)]=block @ qv[i]
            chosen=[ids[k] for k in exact(values,1000)]
            elapsed=perf_counter()-tick
            rows.append(dict(domain=d,qid=r['qid'],search_seconds=elapsed,top100_overlap=len(set(chosen[:100])&set(ref['second'])),
                             top100_identical=chosen[:100]==ref['second']))
    write(work/'second-cost.json',dict(rows=rows,sha256=digest(rows),plan_sha256=refs['plan_sha256'],
          encoder={k:v for k,v in qprofile.items() if k!='token_records'}))


def combine(work,public):
    a,b=[json.loads((work/(k+'-cost.json')).read_text(encoding='utf8')) for k in ('first','second')]
    ce=read(public/'native_second_retriever_cost_results_20261203.json.gz')
    assert a['plan_sha256']==b['plan_sha256']==ce['lock_sha256']
    assert digest(a['rows'])==a['sha256'] and digest(b['rows'])==b['sha256']
    a_time=np.mean([r['encoder_seconds']+r['search_seconds'] for r in a['rows']])
    b_time=b['encoder']['cost']['scoring_seconds']/len(b['rows'])+np.mean([r['search_seconds'] for r in b['rows']])
    means={arm:float(ce['summary'][arm]['seconds']+a_time+(b_time if arm=='mixed' else 0)) for arm in ('base','mixed')}
    package=dict(first=a,second=b,estimates_seconds=means,throughput_qps={a:1/v for a,v in means.items()},
                 charged_hours_per_1000={a:v/3.6 for a,v in means.items()},new_model_prompts=0,
                 scope='Sum of measured resident stage service times across workstation GPU, server GPU and server CPU; excludes transfer, queue and startup')
    write(public/'native_second_retriever_pipeline_cost_20261203.json',package)
    print(means)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('prepare','first','second','combine'))
    cli.add_argument('--root',type=Path,default=Path('D:/RETECO'))
    cli.add_argument('--work',type=Path,required=True)
    cli.add_argument('--store',type=Path)
    cli.add_argument('--corpus',type=Path)
    a=cli.parse_args();a.work.mkdir(parents=True,exist_ok=True)
    public=a.root/'github_repo/results/analysis'
    if a.stage=='prepare':prepare(a.root,a.work,public)
    elif a.stage=='first':first(a.root,a.work)
    elif a.stage=='second':second(a.work,a.store,a.corpus)
    else:combine(a.work,public)
