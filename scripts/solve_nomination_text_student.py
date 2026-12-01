"""Fit matched pooled-text residuals to true-answer and placebo teacher targets."""
import argparse
from collections import Counter,defaultdict
import json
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


ARMS=('gold','gold_masked','gold_placebo','gold_question','masked')


def predict(root,work,out):
    folder=work/'text-features'
    summary=load(folder/'summary.json')
    teacher=load(work/'answer-train-predictions.json.gz')
    assert digest(teacher['rows'])==teacher['prediction_sha256']
    train_answers={(r['domain'],r['qid']):r for r in teacher['rows']}
    gold=label_bank(teacher['rows'],root/'data/track1_tempo',None,'reteco')
    cov,cross,evals={},{},[]
    start=perf_counter()
    for entry in summary['domains']:
        d=entry['domain']
        meta=load(folder/(d+'.json'))
        assert digest(meta['keys'])==entry['input_ids_sha256'] and meta['weight_sha256']==summary['weight_sha256']
        with np.load(folder/(d+'.npz')) as arrays:
            features,logits=arrays['features'],arrays['logits']
        xs,ys=[],[]
        for i,r in enumerate(meta['keys']):
            x=features[i].astype(np.float32)
            x-=x.mean(axis=0,dtype=np.float64).astype(np.float32)
            ce=zscore(logits[i])
            if r['size']==450:
                key=d,r['qid']
                a=train_answers[key]
                assert r['docs']==a['rankings']['adapted']
                g=zscore([int(doc in gold[key]) for doc in r['docs']])
                tr={name:zscore(a['lexical_scores'][name]) for name in ('masked','placebo','question')}
                targets=[g,(g+tr['masked'])/2,(g+tr['placebo'])/2,(g+tr['question'])/2,tr['masked']]
                xs.append(x)
                ys.append(np.column_stack(targets)-ce[:,None])
            else:
                assert r['size'] in (242,191)
                evals.append(dict(r,domain=d,x=x,ce=ce))
        x=np.concatenate(xs).astype(float)
        y=np.concatenate(ys)
        cov[d]=x.T@x/len(x)
        cross[d]=x.T@y/len(x)
    prepare_s=perf_counter()-start
    start=perf_counter()
    predictions=[]
    prior=zscore(1/np.log2(np.arange(2,102)))
    for d in sorted(cov):
        others=[k for k in cov if k!=d]
        c=np.mean([cov[k] for k in others],axis=0)
        b=np.mean([cross[k] for k in others],axis=0)
        scale=np.sqrt(np.maximum(np.diag(c),1e-12))
        coef=solve(c/scale[:,None]/scale[None,:]+np.eye(len(c)),b/scale[:,None],assume_a='pos')/scale[:,None]
        for r in evals:
            if r['domain']!=d:
                continue
            residual=r['x']@coef
            baseline=prior+r['ce']
            scores={'frozen':baseline,'adapted':prior}
            scores.update({k:baseline+.5*residual[:,j] for j,k in enumerate(ARMS)})
            ranks={k:[r['docs'][i] for i in np.argsort(-v,kind='stable')[:10]] for k,v in scores.items()}
            predictions.append({k:r[k] for k in ('domain','qid','size')}|dict(ranks=ranks))
    assert len(predictions)==433
    save(out,dict(rows=predictions,sha256=digest(predictions),teacher_sha256=teacher['prediction_sha256'],
                  model_sha256=summary['weight_sha256'],feature_moments_seconds=prepare_s,
                  solve_and_predict_seconds=perf_counter()-start,feature_costs=summary))


def grade(root,path,output):
    packet=load(path)
    assert packet['sha256']==digest(packet['rows'])
    gold=label_bank(packet['rows'],root/'data/track1_tempo',None,'reteco')
    groups=defaultdict(lambda:defaultdict(list))
    counts=defaultdict(Counter)
    for r in packet['rows']:
        d,q,n=r['domain'],r['qid'],str(r['size'])
        scores={k:ndcg_at_k(seq,gold[d,q],10) for k,seq in r['ranks'].items()}
        for arm,value in scores.items():
            diff=scores['gold_masked']-value
            counts[n][arm+'_wins']+=int(diff>1e-12)
            counts[n][arm+'_losses']+=int(diff< -1e-12)
            groups[n][arm].append((d,q,value))
            groups[n]['joint_minus_'+arm].append((d,q,diff))
    stats={n:{k:bootstrap(v) for k,v in m.items()} for n,m in groups.items()}
    gate=all(m['joint_minus_frozen']['point']>=.005 and
             all(m['joint_minus_'+arm]['point']>0 for arm in ('gold','gold_question','gold_placebo'))
             for m in stats.values())
    save(output,dict({k:v for k,v in packet.items() if k!='rows'},panels=stats,counts=counts,eligible=gate))
    for n,m in stats.items():
        print(n,{k:round(m[k]['point'],6) for k in ('adapted','frozen',*ARMS)})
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
