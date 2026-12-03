"""Measure uncached BGE costs for the old and mixed hundred-document pools."""
import argparse
from collections import defaultdict
import hashlib
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np

from conditional_residual_retrieval import DOMAINS, load, save
from native_second_retriever_order import LOCK, PUBLIC
from score_query_fusion_ce import digest


def prepare(work):
    source=load(work/'retrieval.json.gz')
    assert source['sha256']==digest(source['rows'])
    picked=[]
    for i,d in enumerate(DOMAINS):
        candidates=[r for r in source['rows'] if r['domain']==d]
        key=lambda r:hashlib.sha256(f"second-order-cost-v1|{d}|{r['qid']}".encode()).digest()
        r=min(candidates,key=key)
        picked.append(dict(domain=d,qid=r['qid'],fold=r['fold'],order=['base','mixed'] if i%2==0 else ['mixed','base']))
    packet=dict(rows=picked,sha256=digest(picked),retrieval_sha256=source['sha256'],new_calls=0)
    save(PUBLIC/'native_second_retriever_cost_lock_20261203.json.gz',packet)
    return packet


def measure(root,work):
    plan=load(PUBLIC/'native_second_retriever_cost_lock_20261203.json.gz')
    locked=load(LOCK)
    assert plan['sha256']==digest(plan['rows']) and len(plan['rows'])==13
    raw=load(work/'queries.private.json.gz')
    assert digest(raw['rows'])==raw['sha256']==locked['sha256']
    text={(r['domain'],r['qid']):r['query'] for r in raw['rows']}
    pool=load(work/'retrieval.json.gz')
    assert pool['sha256']==plan['retrieval_sha256']
    maps={(r['domain'],r['qid']):r for r in pool['rows']}
    results=[]
    phases={}
    for f in range(3):
        rows=[]
        for r in plan['rows']:
            if r['fold']!=f:continue
            key=r['domain'],r['qid']
            for arm in r['order']:
                rows.append(dict(dataset=key[0],domain=key[0],qid=key[1]+'|'+arm,query=text[key],
                                 docs=maps[key]['first' if arm=='base' else 'mixed']))
        if not rows:continue
        inputs=work/f'clock-fold{f}-inputs.json.gz'
        output=work/f'clock-fold{f}-scores.json.gz'
        save(inputs,dict(rows=rows,input_sha256=digest(rows),query_sha256=plan['sha256']))
        if not output.exists():
            tick=perf_counter()
            args=[sys.executable,'-u',str(Path(__file__).with_name('score_query_fusion_ce.py')),
                  '--inputs',str(inputs),'--model',str(root/'models/bge-reranker-v2-m3'),'--data-root',str(root/'data/track1_tempo'),
                  '--output',str(output),'--trainable-snapshot',str(root/f'experiments/native-crossfit-20261203/fold{f}/results/ce_ft/crossfit/epoch1-trainable.safetensors'),
                  '--gpu-fraction','.55','--time-fresh-queries','--stream-domains']
            subprocess.run(args,check=True,env=dict(os.environ,HF_HUB_OFFLINE='1',TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='4'))
            save(work/f'clock-fold{f}-process.json.gz',dict(seconds=perf_counter()-tick))
        scored=load(output)
        assert scored['row_sha256']==digest(scored['rows']) and scored['input_sha256']==digest(rows)
        phases[str(f)]=dict(cost=scored['new_cost'],process=load(work/f'clock-fold{f}-process.json.gz'))
        for r in scored['rows']:
            q,arm=r['qid'].rsplit('|',1)
            assert r['new_documents']==100 and len(r['documents'])==100
            numbers={k:sum(v[k] for v in r['documents']) for k in ('model_inputs','input_tokens','shared_batch_padded_tokens')}
            results.append(dict(domain=r['domain'],qid=q,arm=arm,fold=f,seconds=r['resident_request_seconds'],
                                scoring_seconds=r['new_scoring_seconds'],forwards=(numbers['model_inputs']+31)//32,**numbers))
    assert len(results)==26
    summary={}
    for arm in ('base','mixed'):
        group=[r for r in results if r['arm']==arm]
        summary[arm]={k:float(np.mean([r[k] for r in group])) for k in ('seconds','scoring_seconds','forwards','model_inputs',
                                                                           'input_tokens','shared_batch_padded_tokens')}
        seconds=summary[arm]['seconds']
        summary[arm].update(qps=1/seconds,gpu_hours_per_1000=seconds/3.6,p95=float(np.quantile([r['seconds'] for r in group],.95)))
    save(PUBLIC/'native_second_retriever_cost_results_20261203.json.gz',dict(rows=results,summary=summary,phases=phases,
         lock_sha256=plan['sha256'],llm_prompts=0,generated_tokens=0,api_calls=0,
         scope='13 paired questions, one per domain, 100 uncached candidates, resident weights and corpus, no cached windows; excludes retrieval'))
    print(summary)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('prepare','measure'))
    cli.add_argument('--root',type=Path,default=Path('D:/RETECO'))
    a=cli.parse_args()
    work=a.root/'experiments/second-retriever-order-20261203'
    prepare(work) if a.stage=='prepare' else measure(a.root,work)
