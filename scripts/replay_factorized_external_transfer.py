"""Apply the fixed native three-outcome comparator to the transferred paper ranks."""

import argparse
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np

from coverage_cf_bound import ndcg10
from eval_evidence_preview_routing import (
    FIT_PANELS, bootstrap, digest, labels_external, labels_native, preview_matrix, read, swap, write,
)
from eval_factorized_head_outcomes import DISCOUNTS, fit, select


ARMS=('paper','direct','joint')


def predict(args):
    import torch
    from transformers import AutoModelForSequenceClassification,AutoTokenizer

    base=read(args.native)
    training=[r for r in base['rows'] if r['panel'] in FIT_PANELS]
    if len(training)!=450:
        raise ValueError('The original fit pool changed')
    fit_start=perf_counter()
    trained=fit(training,labels_native(args.reteco,training))
    fit_elapsed=perf_counter()-fit_start
    bundle=read(args.bundle)
    native_rank=read(args.paper)
    torch.set_num_threads(2)
    start=perf_counter()
    tok=AutoTokenizer.from_pretrained(args.model,local_files_only=True)
    model=AutoModelForSequenceClassification.from_pretrained(
        args.model,local_files_only=True,dtype=torch.bfloat16).to('cuda').eval()
    torch.cuda.synchronize()
    load_time=perf_counter()-start
    predicted={}
    for which in ('multihop_news','musique'):
        fixed={r['qid']:r['rankings']['tuned_fusion'][:10] for r in native_rank[which]['per_query']}
        rows=bundle['datasets'][which]['queries']
        if len(rows)!=48 or fixed.keys()!={r['qid'] for r in rows}:
            raise ValueError(f'The paper transfer population changed for {which}')
        trace=[]
        for r in rows:
            if r['ranking']!=fixed[r['qid']] or len(set(r['ranking']))!=10:
                raise ValueError(f'The frozen top ten changed for {r["qid"]}')
            torch.cuda.reset_peak_memory_stats()
            started=perf_counter()
            query=tok.decode(tok.encode(r['query'],max_length=192,truncation=True,add_special_tokens=False),
                             skip_special_tokens=True)
            x=tok([query]*10,r['texts'],padding=True,truncation='only_second',max_length=512,return_tensors='pt')
            n=int(x['attention_mask'].sum())
            with torch.inference_mode():
                logits=model(**x.to('cuda')).logits[:,0].float().tolist()
            torch.cuda.synchronize()
            profile={'inputs':10,'forwards':1,'tokens':n,'gpu_stage_seconds':perf_counter()-started,
                     'peak_mib':torch.cuda.max_memory_allocated()/2**20}
            pre=perf_counter()
            row={'base':r['ranking'],'raw':logits,'coverage':preview_matrix(r['query'],r['texts']).tolist(),
                 'group':r['group'],'qid':r['qid'],'panel':which}
            joint=select(row,trained)
            score=np.asarray(logits[:4])
            values=(score-score.mean())/max(float(score.std()),1.e-8)+(DISCOUNTS-DISCOUNTS.mean())/DISCOUNTS.std()
            direct=swap(r['ranking'],0,int(np.argmax(values)))
            profile['cpu_decision_seconds']=perf_counter()-pre
            trace.append({'qid':r['qid'],'group':r['group'],'raw':logits,'joint_probabilities':joint['probabilities']['joint'],
                          'rankings':{'paper':r['ranking'],'direct':direct,'joint':joint['rankings']['joint']},'work':profile})
        predicted[which]=trace
        print(which,'external ranks locked',len(trace),flush=True)
    return {'input_hash':bundle['input_hash'],'predictions_hash':digest(predicted),'model':args.model.name,
            'gpu':torch.cuda.get_device_name(),'load_seconds':load_time,'fit_cpu_seconds':fit_elapsed,'data':predicted}


def evaluate(args):
    cache=read(args.scores)
    if digest(cache['data'])!=cache['predictions_hash']:
        raise ValueError('Frozen rankings changed')
    summary={}
    for kind,rows in cache['data'].items():
        labels=labels_external(args.external,kind,rows)
        groups=defaultdict(list)
        for r in rows:
            q=labels[r['group'],r['qid']]
            r['scores']={a:ndcg10(r['rankings'][a],q) for a in ARMS}
            groups[r['group']].append(r)
        scores={a:float(np.mean([np.mean([r['scores'][a] for r in b]) for b in groups.values()])) for a in ARMS}
        contrast={a:bootstrap({g:[r['scores']['joint']-r['scores'][a] for r in b] for g,b in groups.items()})
                  for a in ('paper','direct')}
        cost={k:sum(r['work'][k] for r in rows)/len(rows) for k in ('inputs','forwards','tokens','gpu_stage_seconds',
                                                                 'cpu_decision_seconds')}
        cost['peak_mib']=max(r['work']['peak_mib'] for r in rows)
        cost['gpu_hours_1000']=cost['gpu_stage_seconds']/3.6
        cost['throughput']=1/cost['gpu_stage_seconds']
        summary[kind]={'macro':scores,'effects':contrast,'cost_per_query':cost,
                       'swaps':{a:sum(r['rankings'][a]!=r['rankings']['paper'] for r in rows) for a in ('joint','direct')}}
        print(kind,scores,contrast,flush=True)
    return cache | {'summary':summary}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    modes=p.add_subparsers(dest='stage',required=True)
    a,b=modes.add_parser('score'),modes.add_parser('evaluate')
    for arg in ('native','reteco','bundle','paper','model'):
        a.add_argument('--'+arg,type=Path,required=True)
    for arg in ('scores','external'):
        b.add_argument('--'+arg,type=Path,required=True)
    for mode in (a,b):mode.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    if args.output.exists():p.error('Use a fresh output path')
    write(args.output,(predict if args.stage=='score' else evaluate)(args))


if __name__=='__main__':
    main()
