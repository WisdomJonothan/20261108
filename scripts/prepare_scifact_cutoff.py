"""Stage a checksum-pinned BEIR test split and both content-based full-corpus searches."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
from time import perf_counter
import zipfile

import numpy as np
from threadpoolctl import threadpool_limits

from search_locked_native_index import digest, exact, file_sha
from run_longmemeval_date_binding import read,write

ARCHIVE='536e14446a0ba56ed1398ab1055f39fe852686ecad24a6306c80c490fa8e0165'
PREFIX='Represent this sentence for searching relevant passages: '
INSTRUCTION='Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:'


DATASETS = {
    'scifact': (ARCHIVE, '5f7d1de60b170fc8027bb7898e2efca1', 5183, 300),
    'nfcorpus': ('efe5be03f8c5b86a5870102d0599d227c8c6e2484328e68c6522560385671b0b', 'a89dba18a62ef92f7d323ec890a0d38d', 3633, 323),
}


def prepare(work, public, dataset='scifact'):
    sha, md5, n_docs, n_queries = DATASETS[dataset]
    archive=work/f'{dataset}.zip'
    assert file_sha(archive)==sha
    folder=work/'data'/dataset
    folder.mkdir(parents=True,exist_ok=True)
    docs=folder/'documents.jsonl'
    with zipfile.ZipFile(archive) as src:
        ids=[]
        with docs.open('w',encoding='utf8',newline='\n') as out:
            for line in src.open(f'{dataset}/corpus.jsonl'):
                r=json.loads(line)
                doc=str(r['_id'])
                ids.append(doc)
                out.write(json.dumps(dict(id=doc,content=(r['title'].strip()+' '+r['text'].strip()).strip()),ensure_ascii=False)+'\n')
        with src.open(f'{dataset}/qrels/test.tsv') as index:
            assert next(index).split(b'\t',1)[0]==b'query-id'
            # Test membership only; document identifiers and relevance fields stay outside inference packets.
            selected={line.split(b'\t',1)[0].decode() for line in index}
        rows=[dict(qid=str(r['_id']),query=r['text']) for line in src.open(f'{dataset}/queries.jsonl')
              if str((r:=json.loads(line))['_id']) in selected]
    assert len(ids)==len(set(ids))==n_docs and len(rows)==len(selected)==n_queries
    identity=file_sha(docs)
    write(work/'queries.private.json.gz',dict(rows=rows,sha256=digest(rows),query_caps=[2048],instruction=INSTRUCTION,
          source_corpora={dataset:{'corpus_sha256':identity}}))
    model_info=json.loads((public/'longmemeval_date_lock_20261203.json').read_text(encoding='utf8'))
    lock=dict(dataset=dataset,archive_sha256=sha,published_md5=md5,corpus_sha256=identity,
              query_sha256=digest(rows),ordered_ids_sha256=digest(ids),test_qids=[r['qid'] for r in rows],
              model_sha256=model_info['model_sha256'],rows=n_queries,documents=n_docs)
    (work/'lock.json').write_text(json.dumps(lock,indent=2)+'\n',encoding='utf8')
    (public/f'{dataset}_cutoff_query_lock_20261203.json').write_text(json.dumps(lock,indent=2)+'\n',encoding='utf8')


def mxbai(work,model_path):
    import torch
    from transformers import AutoModel,AutoTokenizer
    lock=json.loads((work/'lock.json').read_text(encoding='utf8'))
    dataset=lock.get('dataset','scifact')
    assert file_sha(model_path/'model.safetensors')==lock['model_sha256']['dense_sha256']
    path=work/'data'/dataset/'documents.jsonl'
    assert file_sha(path)==lock['corpus_sha256']
    with path.open(encoding='utf8') as src:
        texts=[json.loads(l)['content'] for l in src]
    packet=read(work/'queries.private.json.gz')
    assert digest(packet['rows'])==lock['query_sha256']
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(.20)
    start=perf_counter()
    tokenizer=AutoTokenizer.from_pretrained(model_path,local_files_only=True)
    model=AutoModel.from_pretrained(model_path,torch_dtype=torch.float16,local_files_only=True).eval().cuda()
    torch.cuda.synchronize()
    loading=perf_counter()-start
    def encode(strings,batch):
        count=Counter();output=[]
        torch.cuda.reset_peak_memory_stats()
        tick=perf_counter()
        for i in range(0,len(strings),batch):
            part=strings[i:i+batch]
            x=tokenizer(part,padding=True,truncation=True,max_length=512,return_tensors='pt').to('cuda')
            with torch.inference_mode():
                h=model(**x).last_hidden_state
                mask=x.attention_mask[:,:,None]
                pooled=(h*mask).sum(1)/mask.sum(1).clamp(min=1)
                output.append(torch.nn.functional.normalize(pooled.float(),dim=-1).cpu().numpy())
            count.update(inputs=len(part),forwards=1,tokens=int(x.attention_mask.sum()),padded=x.input_ids.numel())
        count['seconds']=perf_counter()-tick
        count['peak_allocated_mib']=torch.cuda.max_memory_allocated()/2**20
        count['peak_reserved_mib']=torch.cuda.max_memory_reserved()/2**20
        return np.concatenate(output),dict(count)
    docs,dc=encode(texts,16)
    queries,qc=encode([PREFIX+r['query'] for r in packet['rows']],1)
    np.save(work/'mxbai-docs.npy',docs)
    np.save(work/'mxbai-queries.npy',queries)
    (work/'mxbai-cost.json').write_text(json.dumps(dict(documents=dc,queries=qc,
         document_sha256=file_sha(work/'mxbai-docs.npy'),vector_sha256=file_sha(work/'mxbai-queries.npy'),
         loading_seconds=loading,gpu=torch.cuda.get_device_name()),indent=2)+'\n',encoding='utf8')


def candidates(work):
    lock=json.loads((work/'lock.json').read_text(encoding='utf8'))
    dataset=lock.get('dataset','scifact')
    first=json.loads((work/'mxbai-cost.json').read_text(encoding='utf8'))
    second=json.loads((work/'index'/dataset/'document-profile.json').read_text(encoding='utf8'))
    newq=json.loads((work/'index/query-profile-2048.json').read_text(encoding='utf8'))
    packet=read(work/'queries.private.json.gz')
    assert digest(packet['rows'])==lock['query_sha256']==newq['query_sha256']
    ids=[json.loads(l)['id'] for l in (work/'data'/dataset/'documents.jsonl').read_text(encoding='utf8').splitlines()]
    assert digest(ids)==lock['ordered_ids_sha256']==second['ordered_ids_sha256']
    inputs=[(work/'mxbai-docs.npy',first['document_sha256']),(work/'mxbai-queries.npy',first['vector_sha256']),
            (work/'index'/dataset/'documents.fp16.npy',second['vector_sha256']),(work/'index/queries-2048.npy',newq['vector_sha256'])]
    assert all(file_sha(p)==h for p,h in inputs)
    olddocs,oldq,newdocs,newqvalues=[np.load(p).astype(np.float32,copy=False) for p,_ in inputs]
    rows,ce_inputs,clocks=[],[],[]
    with threadpool_limits(limits=4):
        for i,q in enumerate(packet['rows']):
            tick=perf_counter()
            old=[ids[k] for k in exact(olddocs@oldq[i],1000)]
            mid=perf_counter()
            new=[ids[k] for k in exact(newdocs@newqvalues[i],1000)]
            clocks.append([mid-tick,perf_counter()-mid])
            mixed=list(dict.fromkeys(d for pair in zip(old[:100],new[:100],strict=True) for d in pair))[:100]
            assert len(mixed)==len(set(mixed))==100
            rows.append(dict(qid=q['qid'],first=old,second=new,mixed=mixed))
            ce_inputs.append(dict(dataset=dataset,domain=dataset,qid=q['qid'],query=q['query'],docs=mixed))
    write(work/'retrieval.json.gz',dict(rows=rows,sha256=digest(rows),cost=dict(mxbai=first,
        diver_index=second,diver_query={k:v for k,v in newq.items() if k!='token_records'},seconds=clocks)))
    write(work/'ce-inputs.private.json.gz',dict(rows=ce_inputs,input_sha256=digest(ce_inputs),query_sha256=lock['query_sha256']))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('prepare','mxbai','candidates'))
    cli.add_argument('--work',type=Path,required=True)
    cli.add_argument('--model',type=Path)
    cli.add_argument('--public',type=Path,default=Path(__file__).resolve().parents[1]/'results/analysis')
    cli.add_argument('--dataset',choices=DATASETS,default='scifact')
    a=cli.parse_args()
    if a.stage=='prepare':prepare(a.work,a.public,a.dataset)
    elif a.stage=='mxbai':mxbai(a.work,a.model)
    else:candidates(a.work)
