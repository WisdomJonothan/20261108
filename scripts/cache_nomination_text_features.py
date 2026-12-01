"""Cache frozen MiniLM representations and actual inference costs for fixed candidate pools."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from audit_candidate_evidence_flow import read
from audit_rejected_swap_evidence import read_documents
from benchmark_pairwise_replacement_v2 import terms
from eval_fifth_ranker import query_text
from score_query_fusion_ce import digest
from score_specialist_shortlists import evidence


def main(root,work):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    output=work/'text-features'
    output.mkdir(exist_ok=True)
    model_path=root/'models/ms-marco-MiniLM-L-6-v2'
    with (model_path/'model.safetensors').open('rb') as f:
        weight_sha=hashlib.file_digest(f,'sha256').hexdigest()
    torch.set_num_threads(3)
    torch.cuda.set_per_process_memory_fraction(.5)
    start=perf_counter()
    tokenizer=AutoTokenizer.from_pretrained(model_path,local_files_only=True)
    model=AutoModelForSequenceClassification.from_pretrained(model_path,local_files_only=True,
                              torch_dtype=torch.float16).eval().to('cuda')
    assert model.config.num_hidden_layers==6 and model.config.hidden_size==384
    torch.cuda.synchronize()
    setup=perf_counter()-start
    groups=defaultdict(list)
    for r in read(work/'inputs.private.json.gz')['rows']:
        groups[r['domain']].append(r)
    metadata=[]
    for domain,rows in sorted(groups.items()):
        archive=output/(domain+'.npz')
        info=output/(domain+'.json')
        keys=[dict(qid=r['qid'],size=r['size'],docs=r['top100']) for r in rows]
        checksum=digest(keys)
        if info.exists() and archive.exists():
            prior=json.loads(info.read_text(encoding='utf-8'))
            assert prior['weight_sha256']==weight_sha and prior['input_ids_sha256']==checksum
            metadata.append(prior)
            continue
        start=perf_counter()
        folder=root/'data/track1_tempo'/domain
        questions=query_text(folder/'examples_train.jsonl',{r['qid'] for r in rows})
        corpus=read_documents(folder/'documents.jsonl',{doc for r in rows for doc in r['top100']})
        preparation=perf_counter()-start
        features=np.empty((len(rows),100,384),dtype=np.float16)
        logits=np.empty((len(rows),100),dtype=np.float32)
        tokens=padded=batches=0
        seconds=0.
        texts_hash=hashlib.sha256()
        torch.cuda.reset_peak_memory_stats()
        with torch.inference_mode():
            for i,r in enumerate(rows):
                start=perf_counter()
                q=questions[r['qid']]
                q_ids=tokenizer.encode(q,add_special_tokens=False,truncation=True,max_length=96)
                q_input=tokenizer.decode(q_ids,skip_special_tokens=True)
                vocabulary=terms(q)
                passages=[evidence(corpus[d],vocabulary,'dispersed') for d in r['top100']]
                texts_hash.update(digest([q_input,passages]).encode())
                preparation+=perf_counter()-start
                start=perf_counter()
                for j in range(0,100,32):
                    batch=passages[j:j+32]
                    x=tokenizer([q_input]*len(batch),batch,padding=True,truncation='only_second',
                                max_length=256,return_tensors='pt')
                    tokens+=int(x['attention_mask'].sum())
                    padded+=x['attention_mask'].numel()
                    x=x.to('cuda')
                    pooled=model.bert(**x).pooler_output
                    score=model.classifier(pooled)[:,0]
                    if i==j==0:
                        assert torch.allclose(score,model(**x).logits[:,0],rtol=.001,atol=.001)
                    features[i,j:j+len(batch)]=pooled.cpu().numpy()
                    logits[i,j:j+len(batch)]=score.float().cpu().numpy()
                    batches+=1
                seconds+=perf_counter()-start
        assert np.isfinite(features).all() and np.isfinite(logits).all()
        tmp=output/(domain+'.tmp.npz')
        np.savez(tmp,features=features,logits=logits)
        tmp.replace(archive)
        stats=dict(domain=domain,n=len(rows),keys=keys,weight_sha256=weight_sha,input_ids_sha256=checksum,
                   text_sha256=texts_hash.hexdigest(),tokens=tokens,padded_tokens=padded,document_inputs=100*len(rows),
                   batches=batches,verification_extra_batches=1,verification_extra_inputs=32,
                   preparation_seconds=preparation,scoring_seconds=seconds,
                   peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                   peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
        info.write_text(json.dumps(stats,separators=(',',':')),encoding='utf-8')
        metadata.append(stats)
        print(domain,len(rows),'questions',round(seconds,2),'scoring seconds',flush=True)
    summary=dict(weight_sha256=weight_sha,setup_seconds=setup,gpu=torch.cuda.get_device_name(),dtype='float16',
                 layers=6,hidden_size=384,query_cap=96,pair_cap=256,api_calls=0,generated_tokens=0,
                 domains=[{k:v for k,v in m.items() if k!='keys'} for m in metadata])
    (output/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for flag in ('root','work'):
        parser.add_argument('--'+flag,type=Path,required=True)
    args=parser.parse_args()
    main(args.root,args.work)
