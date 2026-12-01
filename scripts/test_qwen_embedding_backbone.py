"""Compare Qwen3 query instructions and dense fusion on fixed native candidates."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from check_head_release import label_bank
from confirm_reference_scale import load
from eval_fifth_ranker import query_text
from fit_conditional_step_nominations import save
from ir_metrics import ndcg_at_k
from score_query_fusion_ce import digest
from test_support_anchors import bootstrap
from test_training_answer_signal import zscore


INSTRUCTIONS={
    'generic':'Given a web search query, retrieve relevant passages that answer the query',
    'task':'Retrieve passages that provide evidence for the question and respect its stated time conditions.'
}


def predict(root,work,out):
    import torch
    from transformers import AutoModel,AutoTokenizer

    folder=work/'qwen3-embedding'
    folder.mkdir(exist_ok=True)
    model_dir=root/'models/qwen3-embedding-0.6b-97b0c61'
    with (model_dir/'model.safetensors').open('rb') as f:
        sha=hashlib.file_digest(f,'sha256').hexdigest()
    if sha != '0437e45c94563b09e13cb7a64478fc406947a93cb34a7e05870fc8dcd48e23fd':
        raise ValueError('Weights differ from the pinned Hugging Face revision')
    torch.set_num_threads(3)
    torch.cuda.set_per_process_memory_fraction(.52)
    start=perf_counter()
    tok=AutoTokenizer.from_pretrained(model_dir,local_files_only=True,padding_side='left')
    net=AutoModel.from_pretrained(model_dir,local_files_only=True,torch_dtype=torch.bfloat16,
                                 attn_implementation='sdpa').to('cuda').eval()
    torch.cuda.synchronize()
    load_s=perf_counter()-start
    def encode(texts,batch_size):
        t=perf_counter()
        order=sorted(range(len(texts)),key=lambda i:len(texts[i]))
        result=np.empty((len(texts),net.config.hidden_size),dtype=np.float32)
        tokens=padded=batches=at_cap=0
        torch.cuda.reset_peak_memory_stats()
        with torch.inference_mode():
            for j in range(0,len(order),batch_size):
                ix=order[j:j+batch_size]
                inputs=tok([texts[i][:51200] for i in ix],padding=True,truncation=True,max_length=512,return_tensors='pt')
                mask=inputs['attention_mask']
                assert torch.all(mask[:,-1]==1)
                lengths=mask.sum(1)
                at_cap+=int((lengths==512).sum())
                tokens+=int(lengths.sum())
                padded+=mask.numel()
                vec=net(**inputs.to('cuda'),use_cache=False).last_hidden_state[:,-1,:].float()
                result[ix]=torch.nn.functional.normalize(vec,p=2,dim=1).cpu().numpy()
                batches+=1
        assert np.isfinite(result).all()
        return result,dict(inputs=len(texts),tokens=tokens,padded_tokens=padded,batches=batches,at_cap=at_cap,
                           seconds=perf_counter()-t,peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                           peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
    base=root/'experiments/query-data-coverage-20261130'
    native=load(work/'inputs.private.json.gz')['rows']
    meta=load(base/'merged-vectors/summary.json')['queries']
    index={(r['domain'],r['qid']):i for i,r in enumerate(meta) if r['dataset']=='reteco'}
    oldq=np.load(base/'seed431/vectors-large_e8.npy',mmap_mode='r')
    groups=defaultdict(list)
    for r in native:
        if r['size'] in (242,191):
            groups[r['domain']].append(r)
    pred=[]
    profiles={}
    for d,rows in sorted(groups.items()):
        source=root/'data/track1_tempo'/d
        queries=query_text(source/'examples_train.jsonl',{r['qid'] for r in rows})
        selected={doc for r in rows for doc in r['top100']}
        ordered=sorted(selected)
        contents={}
        original={}
        with (source/'documents.jsonl').open(encoding='utf-8') as f:
            for i,s in enumerate(f):
                doc=json.loads(s)
                if doc['id'] in selected:
                    contents[doc['id']]=doc['content']
                    original[doc['id']]=i
            corpus_size=i+1
        assert contents.keys()==selected
        legacy=np.load(root/'emb'/f'doc_emb_mxbai_{corpus_size}.npy',mmap_mode='r')
        npy=folder/(d+'.npy')
        profile=folder/(d+'.json')
        text_hash=digest([contents[k] for k in ordered])
        ids_hash=digest(ordered)
        if npy.exists() and profile.exists():
            prev=load(profile)
            assert (prev['sha256'],prev['ids_sha256'],prev['text_sha256'])==(sha,ids_hash,text_hash)
            docs=np.load(npy,mmap_mode='r')
            doc_cost=prev['document_cost']
        else:
            docs,doc_cost=encode([contents[k] for k in ordered],16)
            assert np.allclose(np.linalg.norm(docs,axis=1),1,atol=1e-5)
            temp=folder/(d+'.tmp.npy')
            np.save(temp,docs)
            temp.replace(npy)
            profile.write_text(json.dumps(dict(sha256=sha,ids_sha256=ids_hash,text_sha256=text_hash,
                                               document_cost=doc_cost)),encoding='utf-8')
        lookup={doc:i for i,doc in enumerate(ordered)}
        qvec,cost={},{}
        for arm,instruction in INSTRUCTIONS.items():
            strings=[f"Instruct: {instruction}\nQuery:{queries[r['qid']]}" for r in rows]
            qvec[arm],cost[arm]=encode(strings,16)
        t=perf_counter()
        max_inversion=0.
        for i,r in enumerate(rows):
            pool=r['top100']
            old=legacy[[original[k] for k in pool]].astype(float)@oldq[index[d,r['qid']]].astype(float)
            max_inversion=max(max_inversion,float(np.diff(old).max()))
            assert max_inversion<.0001
            vectors=docs[[lookup[k] for k in pool]]
            rankings={'adapted':pool[:10]}
            for arm in INSTRUCTIONS:
                new=vectors@qvec[arm][i]
                for tag,z in [(arm,new),(arm+'_fusion',zscore(old)+zscore(new))]:
                    rankings[tag]=[pool[j] for j in np.argsort(-z,kind='stable')[:10]]
            pred.append(dict(size=r['size'],domain=d,qid=r['qid'],rankings=rankings))
        profiles[d]=dict(documents=doc_cost,queries=cost,rank_seconds=perf_counter()-t,input_sha256=ids_hash,
                         max_legacy_rank_inversion=max_inversion)
        print(d,len(rows),len(ordered),'documents',round(doc_cost['seconds'],1),'seconds',flush=True)
    assert len(pred)==433
    save(out,dict(rows=pred,sha256=digest(pred),model_sha256=sha,profiles=profiles,setup_seconds=load_s,
                  gpu=torch.cuda.get_device_name(),api_calls=0,generated_tokens=0))


def grade(root,path,out):
    p=load(path)
    assert digest(p['rows'])==p['sha256']
    gold=label_bank(p['rows'],root/'data/track1_tempo',None,'reteco')
    groups=defaultdict(lambda:defaultdict(list))
    for r in p['rows']:
        d,q,n=r['domain'],r['qid'],str(r['size'])
        g=gold[d,q]
        for m,func in [('ndcg',lambda seq:ndcg_at_k(seq,g,10)),('recall',lambda seq:len(set(seq)&g)/len(g))]:
            v={arm:func(seq) for arm,seq in r['rankings'].items()}
            for a,value in v.items():
                groups[n][a+'/'+m].append((d,q,value))
                groups[n]['task_fusion_minus_'+a+'/'+m].append((d,q,v['task_fusion']-value))
    result={n:{k:bootstrap(v) for k,v in m.items()} for n,m in groups.items()}
    ds=[m['task_fusion_minus_adapted/ndcg']['point'] for m in result.values()]
    gate=min(ds)>0 and max(ds)>=.01 and result['242']['task_fusion_minus_adapted/ndcg']['leave_one_domain_range'][0]>=0
    save(out,dict({k:v for k,v in p.items() if k!='rows'},panels=result,eligible=gate))
    for n,m in result.items():
        print(n,{a:round(m[a+'/ndcg']['point'],5) for a in ('adapted','generic','task','generic_fusion','task_fusion')})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('predict','grade'))
    for flag in ('root','work','frozen','output'):
        parser.add_argument('--'+flag,type=Path,required=flag!='output')
    args=parser.parse_args()
    with threadpool_limits(limits=1):
        if args.stage=='predict':
            predict(args.root,args.work,args.frozen)
        else:
            grade(args.root,args.frozen,args.output)
