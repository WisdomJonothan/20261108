"""Measure how earlier result content affects identical target slots in Jina v3.5."""
import argparse
import importlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from transformers import AutoModel,AutoTokenizer

from conditional_residual_retrieval import file_sha,load,save
from native_fixed_budget_nomination import z
from score_query_fusion_ce import digest


CODE='ec6612461b4307eb3bab089e6916c00881b7e6b2e8edfbd56a9ace4560244837'
WEIGHTS='50c684b703a1770389cd2992c6ca3c5f76ad0a270e975374c182cde3e5dfb6fe'
INSTRUCTION=('Retrieve documents that give usable evidence for the query. A document can support one part of '
             'the query. For the part it supports, respect explicit time periods and ordering. '
             'Matching a topic or mentioning an unrelated date is insufficient.')


def score(work,model_dir):
    assert file_sha(model_dir/'modeling.py')==CODE and file_sha(model_dir/'model.safetensors')==WEIGHTS
    bank=load(work/'inputs.private.json.gz')
    assert digest(bank['rows'])==bank['sha256']
    start=perf_counter()
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(.56)
    tokenizer=AutoTokenizer.from_pretrained(model_dir,local_files_only=True)
    model=AutoModel.from_pretrained(model_dir,trust_remote_code=True,local_files_only=True,
                                    dtype=torch.bfloat16,attn_implementation='sdpa').eval().cuda()
    module=importlib.import_module(model.__class__.__module__)
    torch.cuda.synchronize()
    loading=perf_counter()-start
    source=digest([bank['sha256'],WEIGHTS,CODE,file_sha(Path(__file__)),torch.__version__,torch.cuda.get_device_name()])
    prior=work/'progress.json.gz'
    rows=[]
    if prior.exists():
        saved=load(prior)
        assert saved['source']==source and digest(saved['rows'])==saved['sha256']
        rows=saved['rows']
        assert [r['qid'] for r in rows]==[r['qid'] for r in bank['rows'][:len(rows)]]
    def encode(text):
        return tokenizer.encode(text,add_special_tokens=False)
    def payload(text,cap):
        text=module.sanitize_input(text,model.special_tokens)
        return encode(text)[:cap]
    marker='RETECO_PLACEHOLDER_B913E7'
    def wrappers(query,n):
        assert marker not in query
        prompt=module.format_docs_prompts_func(query,[marker]*n,instruction=INSTRUCTION,special_tokens=model.special_tokens)
        pieces=prompt.split(marker)
        assert len(pieces)==n+1
        return [encode(t) for t in pieces]
    def compute(pieces,passages):
        tokens=pieces[0].copy()
        for fragment,after in zip(passages,pieces[1:],strict=True):
            tokens.extend(fragment);tokens.extend(after)
        assert tokens.count(model.doc_embed_token_id)==len(passages) and tokens.count(model.query_embed_token_id)==1
        ids=torch.tensor([tokens],device='cuda')
        tick=perf_counter()
        with torch.inference_mode():
            result=model(input_ids=ids,attention_mask=torch.ones_like(ids)).scores.reshape(-1).float().cpu().numpy()
        assert len(result)==len(passages) and np.all(np.isfinite(result))
        return result,len(tokens),perf_counter()-tick
    for r in bank['rows'][len(rows):]:
        tick=perf_counter()
        torch.cuda.reset_peak_memory_stats()
        query=tokenizer.decode(payload(r['query'],512),skip_special_tokens=False)
        targets=[payload(t,160) for t in r['target_text']]
        real=[payload(t,64) for t in r['true_text']];donor=[payload(t,64) for t in r['donor_text']]
        budgets=[min(len(a),len(b)) for a,b in zip(real,donor,strict=True)]
        positions=np.asarray(r['order'])
        base=np.array([1/np.log2(2+r['original'].index(doc)) for doc in r['slate']])
        forms={n:wrappers(query,n) for n in (14,17)}
        ranks={};arm_scores={};arm_cost={}
        for arm,anchor in [('true',real),('donor',donor),('none',[])]:
            anchor=[a[:b] for a,b in zip(anchor,budgets)] if anchor else []
            passes=[];tokens=[];times=[]
            for reverse in (False,True):
                order=positions[::-1] if reverse else positions
                full=(anchor[::-1] if reverse else anchor)+[targets[i] for i in order]
                scores,count,elapsed=compute(forms[len(full)],full)
                aligned=np.empty(14)
                aligned[order]=scores[len(anchor):]
                passes.append(aligned);tokens.append(count);times.append(elapsed)
            combined=.5*(z(passes[0])+z(passes[1]))
            values=z(combined)+z(base)
            chosen=[r['slate'][i] for i in np.argsort(-values,kind='stable')[:7]]
            head=r['anchors']+chosen
            ranks[arm]=head+[doc for doc in r['original'] if doc not in head]
            assert len(set(ranks[arm]))==len(ranks[arm])==100
            arm_scores[arm]=[v.tolist() for v in passes]
            arm_cost[arm]=dict(input_tokens=tokens,model_seconds=times)
        assert arm_cost['true']['input_tokens']==arm_cost['donor']['input_tokens']
        rows.append(dict(domain=r['domain'],qid=r['qid'],ranks=ranks,raw_scores=arm_scores,cost=arm_cost,
                         anchor_tokens=budgets,target_tokens=list(map(len,targets)),resident_seconds=perf_counter()-tick,
                         peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20))
        if len(rows)%8==0 or len(rows)==len(bank['rows']):
            save(prior,dict(rows=rows,source=source,sha256=digest(rows)))
            print('Context score bank',len(rows),'/',len(bank['rows']),flush=True)
    save(work/'scores.json.gz',dict(rows=rows,sha256=digest(rows),source=source,inputs_sha256=bank['sha256'],
        model_sha256=WEIGHTS,gpu=torch.cuda.get_device_name(),loading_seconds=loading,generated_tokens=0,paid_api_calls=0))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--work',type=Path,required=True)
    cli.add_argument('--model',type=Path,required=True)
    a=cli.parse_args();score(a.work,a.model)
