"""Freeze temporal session retrieval with genuine, omitted and reassigned timestamps."""
import argparse
from collections import Counter
import gzip
import hashlib
import io
import json
from pathlib import Path
from time import perf_counter

import numpy as np


SOURCE = 'd6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442'
MODES = ('undated', 'actual', 'reassigned')


def hashed(text):
    return hashlib.sha256(text.encode()).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for part in iter(lambda:f.read(4*1024**2),b''):
            h.update(part)
    return h.hexdigest()


def write(path, packet):
    temp = path.with_suffix(path.suffix+'.partial')
    with temp.open('wb') as raw, gzip.GzipFile(filename='', fileobj=raw, mode='wb', compresslevel=3, mtime=0) as compressed, io.TextIOWrapper(compressed, encoding='utf8', newline='\n') as f:
        json.dump(packet, f, ensure_ascii=False, allow_nan=False, separators=(',',':'))
    temp.replace(path)


def read(path):
    with gzip.open(path, 'rt', encoding='utf8') as f:
        return json.load(f)


def prepare(work, public):
    source = work/'source.json'
    assert file_hash(source)==SOURCE
    examples = json.loads(source.read_bytes())
    rows=[]
    documents={}
    for r in examples:
        if r['question_type']!='temporal-reasoning':
            continue
        docs=[]
        for turns in r['haystack_sessions']:
            body=' '.join(t['content'] for t in turns if t['role']=='user')
            key=hashed(body)
            documents.setdefault(key,body)
            docs.append(key)
        assert len(docs)==len(r['haystack_dates']) and len(docs)>1
        rows.append(dict(qid=r['question_id'], question=r['question'], date=r['question_date'],
                         documents=docs, dates=r['haystack_dates']))
    assert len(rows)==len({r['qid'] for r in rows})==133
    assert sum(len(r['documents']) for r in rows)==6312
    dest=work/'inference.private.json.gz'
    write(dest,dict(rows=rows,documents=documents))
    old=json.loads((public/'freshstack_godot_lock_20261203.json').read_text())
    info=dict(source_sha256=SOURCE, inputs_sha256=file_hash(dest), questions=len(rows), distinct_bodies=len(documents),
              model_sha256={k:old[k] for k in ('dense_sha256','tuned_sha256')},
              per_query=[dict(qid=r['qid'],sessions=len(r['dates']),query_sha256=hashed(r['question'])) for r in rows])
    (public/'longmemeval_date_lock_20261203.json').write_text(json.dumps(info,indent=2)+'\n',encoding='utf8')


def z(values):
    return (values-values.mean())/max(float(values.std()),1e-8)


def run(work, dense, tuned, lock_path, raw_actual=False):
    import torch
    from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer
    from run_chunk_rerank import windows_of

    if torch.cuda.mem_get_info()[0]<4.5*1024**3:
        raise RuntimeError('Waiting for 4.5 GiB available GPU memory')
    torch.cuda.set_per_process_memory_fraction(.17)
    started=perf_counter()
    info=json.loads(lock_path.read_text())
    path=work/'inference.private.json.gz'
    assert file_hash(path)==info['inputs_sha256']
    for model_path,name in [(dense,'dense_sha256'),(tuned,'tuned_sha256')]:
        assert file_hash(model_path/'model.safetensors')==info['model_sha256'][name]
    package=read(path)
    rows,docs=package['rows'],package['documents']
    assert all(hashed(v)==k for k,v in docs.items())
    pref='Represent this sentence for searching relevant passages: '
    query=lambda r:r['question']+' (Question date: '+r['date']+')'
    dense_cost, query_cost=Counter(),Counter()
    tok=AutoTokenizer.from_pretrained(dense,local_files_only=True)
    encoder=AutoModel.from_pretrained(dense,torch_dtype=torch.float16,local_files_only=True).eval().cuda()

    def embed(strings,cost):
        start=perf_counter()
        batches=[]
        for i in range(0,len(strings),8):
            part=strings[i:i+8]
            inp=tok(part,padding=True,truncation=True,max_length=512,return_tensors='pt').to('cuda')
            with torch.inference_mode():
                hidden=encoder(**inp).last_hidden_state.float()
                mask=inp.attention_mask[:,:,None]
                vector=torch.nn.functional.normalize((hidden*mask).sum(1)/mask.sum(1),dim=-1)
            batches.append(vector.cpu().numpy())
            cost.update(forwards=1,inputs=len(part),tokens=int(inp.attention_mask.sum()),padded=inp.input_ids.numel())
        cost['wall_seconds']+=perf_counter()-start
        return np.concatenate(batches)

    ids=sorted(docs)
    vectors=embed([docs[k] for k in ids],dense_cost)
    by_doc=dict(zip(ids,vectors,strict=True))
    queries={}
    query_clocks={}
    for r in rows:
        prior=query_cost.copy()
        queries[r['qid']]=embed([pref+query(r)],query_cost)[0]
        query_clocks[r['qid']]=dict(query_cost-prior)
    dense_peak=[torch.cuda.max_memory_allocated()/2**20,torch.cuda.max_memory_reserved()/2**20]
    del encoder
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    tok=AutoTokenizer.from_pretrained(tuned,local_files_only=True)
    ce=AutoModelForSequenceClassification.from_pretrained(tuned,torch_dtype=torch.float16,local_files_only=True).eval().cuda()
    costs,rank_rows=[],[]
    for n,r in enumerate(rows):
        qid=r['qid']
        before=perf_counter()
        scores=np.asarray([float(by_doc[k]@queries[qid]) for k in r['documents']])
        tie=[hashed(f'longmem-tie|{qid}|{i}') for i in range(len(scores))]
        rank=lambda values:sorted(range(len(scores)),key=lambda i:(-float(values[i]),tie[i]))
        candidates=rank(scores)[:100]
        assert len(candidates)==len(scores)
        ranking={'dense':candidates,'recency':sorted(sorted(candidates,key=lambda i:tie[i]),key=lambda i:r['dates'][i],reverse=True)}
        perm=sorted(candidates,key=lambda i:hashed(f'longmem-date-shift-v1|{qid}|{i}'))
        assigned={i:r['dates'][perm[(j+1)%len(perm)]] for j,i in enumerate(perm)}
        assert sorted(assigned.values())==sorted(r['dates'])
        passages=[windows_of(tok,docs[k],250,192) for k in r['documents']]
        base_seconds=perf_counter()-before
        mode_cost={}
        for mode in (('actual',) if raw_actual else MODES):
            begin=perf_counter()
            texts=[]
            bounds=[]
            for i,window in enumerate(passages):
                prefix='' if mode=='undated' else 'Session date: '+(r['dates'][i] if mode=='actual' else assigned[i])+'\n'
                a=len(texts)
                texts.extend(prefix+w for w in window)
                bounds.append((a,len(texts)))
            cost=Counter()
            logits=[]
            for j in range(0,len(texts),16):
                part=texts[j:j+16]
                inputs=tok([query(r)]*len(part),part,padding=True,truncation=True,max_length=510,return_tensors='pt').to('cuda')
                with torch.inference_mode():
                    logits.extend(ce(**inputs).logits.view(-1).float().cpu().tolist())
                cost.update(forwards=1,inputs=len(part),tokens=int(inputs.attention_mask.sum()),padded=inputs.input_ids.numel())
            raw=np.array([max(logits[a:b]) for a,b in bounds])
            assert np.isfinite(raw).all()
            ranking[mode+'/ce']=rank(raw)
            ranking[mode+'/fusion']=rank(z(scores)+z(raw))
            cost['wall_seconds']=perf_counter()-begin
            mode_cost[mode]=dict(cost)
        record=dict(qid=qid,ranks=ranking,unchanged_date_assignments=sum(assigned[i]==r['dates'][i] for i in candidates))
        if raw_actual:
            record.update(dense_scores=scores.tolist(),actual_ce_scores=raw.tolist())
        rank_rows.append(record)
        costs.append(dict(qid=qid,query_encoding=query_clocks[qid],preparation_and_search_seconds=base_seconds,ce=mode_cost))
        if (n+1)%10==0:
            print('Temporal queries',n+1,'/',len(rows),flush=True)
    assert len(rank_rows)==info['questions']
    destination='actual-raw-scores.json.gz' if raw_actual else 'rankings.json.gz'
    write(work/destination,dict(rows=rank_rows,costs=costs,source_sha256=SOURCE,input_sha256=info['inputs_sha256'],
          checkpoints=info['model_sha256'],index_cost=dict(dense_cost),dense_query_cost=dict(query_cost),
          peak_mib=dict(dense=dense_peak,ce=[torch.cuda.max_memory_allocated()/2**20,torch.cuda.max_memory_reserved()/2**20]),
          device=torch.cuda.get_device_name(),wall_seconds=perf_counter()-started,torch=str(torch.__version__),
          api_calls=0,llm_prompts=0,prompt_tokens=0,generated_tokens=0))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    sub=cli.add_subparsers(dest='stage',required=True)
    prep=sub.add_parser('prepare')
    prep.add_argument('--work',type=Path,required=True)
    prep.add_argument('--public',type=Path,default=Path(__file__).resolve().parents[1]/'results/analysis')
    job=sub.add_parser('run')
    job.add_argument('--raw-actual',action='store_true',help='Replay the real-date arm and save dense and CE scores for a locked cross-retriever test')
    for name in ('work','dense','tuned','lock'):
        job.add_argument('--'+name,type=Path,required=True)
    a=cli.parse_args()
    if a.stage=='prepare':
        prepare(a.work,a.public)
    else:
        run(a.work,a.dense,a.tuned,a.lock,a.raw_actual)
