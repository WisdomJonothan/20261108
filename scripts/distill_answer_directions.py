"""Transfer train-only answer directions through domain-excluded kernel ridge."""
import argparse
from collections import Counter,defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.linalg import solve
from threadpoolctl import threadpool_limits

from check_head_release import label_bank
from confirm_reference_scale import load
from fit_conditional_step_nominations import save
from ir_metrics import ndcg_at_k
from score_query_fusion_ce import digest
from test_training_answer_signal import zscore
from test_support_anchors import bootstrap


ARMS=('question','masked','placebo','gold','contrast','joint')


def predict(root,work,out):
    start=perf_counter()
    teacher=load(work/'answer-train-predictions.json.gz')
    assert digest(teacher['rows'])==teacher['prediction_sha256']
    reference={(r['domain'],r['qid']):r for r in teacher['rows']}
    assert len(reference)==450
    gold=label_bank(teacher['rows'],root/'data/track1_tempo',None,'reteco')
    native=load(work/'inputs.private.json.gz')['rows']
    study=root/'experiments/query-data-coverage-20261130'
    meta=load(study/'merged-vectors/summary.json')['queries']
    qbank=np.load(study/'seed431/vectors-large_e8.npy',mmap_mode='r')
    offsets={(r['domain'],r['qid']):i for i,r in enumerate(meta) if r['dataset']=='reteco'}
    groups=defaultdict(list)
    for r in native:
        groups[r['domain']].append(r)
    train=[]
    evals=[]
    source_fingerprint={}
    for domain,rows in sorted(groups.items()):
        with (root/'data/track1_tempo'/domain/'documents.jsonl').open(encoding='utf-8') as f:
            import json
            positions={json.loads(s)['id']:i for i,s in enumerate(f)}
        vec=np.load(root/'emb'/f'doc_emb_mxbai_{len(positions)}.npy',mmap_mode='r')
        for r in rows:
            key=domain,r['qid']
            q=qbank[offsets[key]].astype(float)
            q/=np.linalg.norm(q)
            docs=r['top100']
            d=vec[[positions[t] for t in docs]].astype(float)
            d/=np.linalg.norm(d,axis=1,keepdims=True)
            d-=d.mean(axis=0)
            row=dict(qid=key[1],domain=domain,size=r['size'],query=q,docs=docs)
            if r['size']==450:
                ref=reference[key]
                assert docs==ref['rankings']['adapted']
                signal={k:zscore(ref['lexical_scores'][k]) for k in ARMS[:3]}
                signal['gold']=zscore([int(t in gold[key]) for t in docs])
                signal['contrast']=signal['masked']-signal['placebo']
                signal['joint']=(signal['gold']+signal['masked'])/2
                target=np.column_stack([signal[k] for k in ARMS])
                coef=solve(d@d.T+np.eye(100),target,assume_a='pos')
                row['direction']=d.T@coef
                train.append(row)
            else:
                row['matrix']=d.astype(np.float32)
                evals.append(row)
        source_fingerprint[domain]=len(positions)
        print('teacher directions',domain,flush=True)
    assert len(train)==450 and len(evals)==433
    prepared=perf_counter()-start
    fit_seconds=predict_seconds=0.
    pred=[]
    cosines=[]
    for domain in sorted(groups):
        start=perf_counter()
        fit=[r for r in train if r['domain']!=domain]
        counts=Counter(r['domain'] for r in fit)
        weight=np.array([len(fit)/(len(counts)*counts[r['domain']]) for r in fit])
        x=np.stack([r['query'] for r in fit])
        y=np.stack([r['direction'].reshape(-1) for r in fit])
        mx,my=np.average(x,axis=0,weights=weight),np.average(y,axis=0,weights=weight)
        x-=mx
        alpha=solve(x@x.T+np.diag(1/weight),y-my,assume_a='pos')
        fit_seconds+=perf_counter()-start
        start=perf_counter()
        held=[r for r in train+evals if r['domain']==domain]
        directions=((np.stack([r['query'] for r in held])-mx)@x.T@alpha+my).reshape(len(held),-1,len(ARMS))
        for r,direction in zip(held,directions,strict=True):
            if r['size']==450:
                target=r['direction']
                norm=np.linalg.norm(direction,axis=0)*np.linalg.norm(target,axis=0)
                cosine=np.divide((direction*target).sum(axis=0),norm,out=np.zeros_like(norm),where=norm>0)
                cosines.append(dict(domain=domain,qid=r['qid'],cosines=dict(zip(ARMS,cosine))))
                continue
            raw=r['matrix']@direction
            prior=zscore(1/np.log2(np.arange(2,102)))
            ranks={arm:[r['docs'][ix] for ix in np.argsort(-(prior+raw[:,j]),kind='stable')[:10]]
                   for j,arm in enumerate(ARMS)}
            ranks['adapted']=r['docs'][:10]
            pred.append(dict(domain=domain,qid=r['qid'],size=r['size'],ranks=ranks))
        predict_seconds+=perf_counter()-start
    save(out,dict(rows=pred,sha256=digest(pred),teacher_sha256=teacher['prediction_sha256'],cosines=cosines,
                  prepare_seconds=prepared,fit_seconds=fit_seconds,apply_seconds=predict_seconds,
                  incremental_neural_calls=0,document_counts=source_fingerprint))


def grade(root,path,out):
    packet=load(path)
    rows=packet['rows']
    assert packet['sha256']==digest(rows)
    gold=label_bank(rows,root/'data/track1_tempo',None,'reteco')
    by_panel=defaultdict(lambda:defaultdict(list))
    for r in rows:
        d,q,n=r['domain'],r['qid'],str(r['size'])
        g=gold[d,q]
        for k in (1,5,10):
            values={arm:ndcg_at_k(seq,g,k) for arm,seq in r['ranks'].items()}
            for arm,v in values.items():
                by_panel[n][arm+f'/ndcg{k}'].append((d,q,v))
                by_panel[n]['masked_minus_'+arm+f'/ndcg{k}'].append((d,q,values['masked']-v))
    panels={n:{k:bootstrap(v) for k,v in f.items()} for n,f in by_panel.items()}
    gate=all(m['masked_minus_'+arm+'/ndcg10']['point']>0 for m in panels.values() for arm in ('adapted','question','placebo'))
    cs={arm:bootstrap([(r['domain'],r['qid'],r['cosines'][arm]) for r in packet['cosines']]) for arm in ARMS}
    save(out,dict(panels=panels,eligible=gate,cosines=cs,sha256=packet['sha256'],
                  costs={k:packet[k] for k in ('prepare_seconds','fit_seconds','apply_seconds','incremental_neural_calls')}))
    for n,g in panels.items():
        print(n,{arm:round(g[arm+'/ndcg10']['point'],6) for arm in ('adapted',*ARMS)})
    print('gate',gate)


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
