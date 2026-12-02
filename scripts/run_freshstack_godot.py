"""Encode the complete declared FreshStack corpus and freeze matched retrieval predictions."""
import argparse
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
from time import perf_counter, process_time

import numpy as np

from conditional_residual_retrieval import file_sha, load, save, top_stable
from score_query_fusion_ce import digest


def write(path,value):
    partial=path.with_suffix('.json.tmp')
    partial.write_text(json.dumps(value,indent=2)+'\n',encoding='utf8')
    partial.replace(path)


def retrieve(work,model_path,lock):
    import torch
    from transformers import AutoModel,AutoTokenizer

    started=perf_counter()
    torch.set_num_threads(8)
    docs=work/'data/godot/documents.jsonl'
    assert file_sha(docs)==lock['corpus_sha256']
    questions=json.loads((work/'queries.private.json').read_text(encoding='utf8'))
    assert digest(questions)==lock['query_rows_sha256']
    assert file_sha(model_path/'model.safetensors')==lock['dense_sha256']
    assert file_sha(model_path/'tokenizer.json')==lock['tokenizer_sha256']
    records=[json.loads(line) for line in docs.open(encoding='utf8')]
    assert len(records)==len({r['id'] for r in records})==lock['documents']
    tokenizer=AutoTokenizer.from_pretrained(model_path,local_files_only=True)
    model=AutoModel.from_pretrained(model_path,local_files_only=True,torch_dtype=torch.float32,attn_implementation='sdpa').eval()
    loading=perf_counter()-started
    def setup():
        return dict(sequences=0,forwards=0,input_tokens=0,padded_tokens=0,wall_seconds=0.,cpu_seconds=0.)
    def encode(strings,cost):
        wall,cpu=perf_counter(),process_time()
        inputs=tokenizer(strings,padding=True,truncation=True,max_length=512,return_tensors='pt')
        with torch.inference_mode():
            hidden=model(**inputs).last_hidden_state
            mask=inputs.attention_mask[:,:,None]
            vectors=torch.nn.functional.normalize((hidden*mask).sum(1)/mask.sum(1),dim=-1).numpy()
        assert np.all(np.isfinite(vectors)) and np.allclose(np.linalg.norm(vectors,axis=1),1.,atol=1e-5)
        cost['sequences']+=len(strings)
        cost['forwards']+=1
        cost['input_tokens']+=int(inputs.attention_mask.sum())
        cost['padded_tokens']+=inputs.input_ids.numel()
        cost['wall_seconds']+=perf_counter()-wall
        cost['cpu_seconds']+=process_time()-cpu
        return vectors
    # Sort contiguous batches by input length for padding efficiency, then write each
    # result in release-file order so ties use the canonical document index.
    order=sorted(range(len(records)),key=lambda i:(len(records[i]['content']),i))
    signature=digest([lock['corpus_sha256'],lock['dense_sha256'],lock['tokenizer_sha256'],order,
                      'CPU FP32; eight threads; batch 16; masked mean; cap 512'])
    checkpoint=work/'index-progress.json'
    array=work/'documents.npy'
    if checkpoint.exists():
        state=json.loads(checkpoint.read_text())
        assert state['signature']==signature and array.exists()
        matrix=np.lib.format.open_memmap(array,mode='r+')
        assert matrix.shape==(len(records),model.config.hidden_size) and matrix.dtype==np.float32
    else:
        assert not array.exists(), 'Inspect preexisting array before creating a new index'
        state=dict(signature=signature,done=0,cost=setup())
        matrix=np.lib.format.open_memmap(array,mode='w+',dtype=np.float32,shape=(len(records),model.config.hidden_size))
        write(checkpoint,state)
    for idx in range(state['done'],len(order),16):
        selected=order[idx:idx+16]
        matrix[selected]=encode([records[i]['content'] for i in selected],state['cost'])
        state['done']+=len(selected)
        if state['done']%256==0 or state['done']==len(order):
            matrix.flush()
            write(checkpoint,state)
            print('Godot4 corpus',state['done'],'/',len(order),'seconds',round(state['cost']['wall_seconds'],1),flush=True)
    assert state['done']==state['cost']['sequences']==len(records)
    query_cost=setup()
    prefix='Represent this sentence for searching relevant passages: '
    vectors=np.concatenate([encode([prefix+r['query'] for r in questions[i:i+16]],query_cost)
                            for i in range(0,len(questions),16)])
    tick=perf_counter()
    score=vectors@matrix.T
    rows,inputs=[],[]
    for q,values in zip(questions,score,strict=True):
        selected=top_stable(values,100)
        docs=[records[i]['id'] for i in selected]
        rows.append(dict(qid=q['qid'],docs=docs,dense=values[selected].tolist()))
        inputs.append(dict(dataset='godot',domain='godot',qid=q['qid'],query=q['query'],docs=docs))
    search_seconds=perf_counter()-tick
    save(work/'retrieval.json.gz',dict(rows=rows,sha256=digest(rows),query_rows_sha256=lock['query_rows_sha256'],
                                      corpus_sha256=lock['corpus_sha256'],embedding_sha256=file_sha(array)))
    save(work/'ce-inputs.private.json.gz',dict(rows=inputs,input_sha256=digest(inputs),
         query_sha256=digest([{k:r[k] for k in ('dataset','domain','qid','query')} for r in inputs])))
    write(work/'dense-cost.json',dict(index=state['cost'],query=query_cost,loading_seconds=loading,
          search_seconds=search_seconds,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
          process_wall_seconds=perf_counter()-started,threads=8,device='CPU FP32',gpu_seconds=0,
          generated_tokens=0,prompt_tokens=0,api_calls=0,index_bytes=array.stat().st_size))


def rerank(work,zero,tuned,lock,device='cpu',gpu_fraction=.1):
    retrieval=load(work/'retrieval.json.gz')
    inputs=load(work/'ce-inputs.private.json.gz')
    assert retrieval['sha256']==digest(retrieval['rows']) and inputs['input_sha256']==digest(inputs['rows'])
    assert retrieval['corpus_sha256']==lock['corpus_sha256'] and retrieval['query_rows_sha256']==lock['query_rows_sha256']
    rows=[dict(qid=r['qid'],dense=r['docs'],ranks={}) for r in retrieval['rows']]
    previous_lengths=None
    for arm,model in [('zero',zero),('tuned',tuned)]:
        assert file_sha(model/'model.safetensors')==lock[arm+'_sha256']
        dest=work/(arm+'-scores.json.gz')
        clock=work/(arm+'-clock.json')
        if not dest.exists():
            argv=[sys.executable,'-u',str(Path(__file__).with_name('score_query_fusion_ce.py')),
                  '--device',device,'--inputs',str(work/'ce-inputs.private.json.gz'),'--model',str(model),
                  '--data-root',str(work/'data'),'--retain-window-scores','--output',str(dest),
                  '--checkpoint',str(work/(arm+'-progress.json.gz'))]
            if device=='cuda':
                argv.extend(['--gpu-fraction',str(gpu_fraction)])
            fmt='{"wall_seconds":%e,"user_cpu_seconds":%U,"system_cpu_seconds":%S,"peak_rss_kib":%M,"exit_code":%x}'
            subprocess.run(['/usr/bin/time','-o',str(clock),'-f',fmt,*argv],check=True)
        bank=load(dest)
        assert json.loads(clock.read_text())['exit_code']==0
        assert bank['row_sha256']==digest(bank['rows']) and bank['model_sha256']==lock[arm+'_sha256']
        assert bank['input_sha256']==inputs['input_sha256']
        if device=='cpu':
            assert bank['new_cost']['inference_dtype']=='float32' and bank['new_cost']['gpu'] is None
        else:
            assert device=='cuda' and bank['new_cost']['gpu']
        lengths=[]
        for row,retrieved,scored in zip(rows,retrieval['rows'],bank['rows'],strict=True):
            assert row['qid']==scored['qid'] and row['dense']==scored['docs']
            lengths.append([d['window_input_lengths'] for d in scored['documents']])
            ce=np.array([d['score'] for d in scored['documents']],dtype=np.float64)
            dense=np.array(retrieved['dense'],dtype=np.float64)
            def z(x):
                return (x-x.mean())/x.std() if x.std()>1e-12 else x*0
            for name,values in [('ce',ce),('fusion',z(dense)+z(ce))]:
                row['ranks'][arm+'/'+name]=[row['dense'][i] for i in np.argsort(-values,kind='stable')]
        if previous_lengths is not None:
            assert lengths==previous_lengths
        previous_lengths=lengths
    assert len(rows)==lock['queries'] and [r['qid'] for r in rows]==list(lock['query_text_hashes'])
    save(work/'rankings.json.gz',dict(rows=rows,sha256=digest(rows),retrieval_sha256=retrieval['sha256'],
         score_sha256={arm:file_sha(work/(arm+'-scores.json.gz')) for arm in ('zero','tuned')},
         scope=lock.get('ranking_scope','FreshStack Godot4 only; no answer or nugget input')))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--work',required=True,type=Path)
    cli.add_argument('--base',required=True,type=Path)
    cli.add_argument('--zero',required=True,type=Path)
    cli.add_argument('--tuned',required=True,type=Path)
    a=cli.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':
        raise SystemExit('This registered CPU study requires CUDA_VISIBLE_DEVICES to be empty.')
    lock=json.loads((a.work/'lock.json').read_text())
    if not all((a.work/p).exists() for p in ('retrieval.json.gz','ce-inputs.private.json.gz','dense-cost.json')):
        retrieve(a.work,a.base,lock)
    rerank(a.work,a.zero,a.tuned,lock)
