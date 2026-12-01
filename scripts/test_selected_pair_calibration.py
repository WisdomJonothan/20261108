"""Compare pair-sampling distributions for calibration of a selected native swap."""
import argparse
from collections import Counter,defaultdict
from math import log, log2
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from check_head_release import label_bank
from confirm_reference_scale import load
from fit_conditional_step_nominations import save
from ir_metrics import ndcg_at_k
from score_query_fusion_ce import digest
from test_support_anchors import bootstrap


def pairs(row,slate,scores):
    head=row['head']
    items=[(doc,i) for doc in slate for i in range(7,10)]
    differences=[scores[d]-scores[head[i]] for d,i in items]
    median=float(np.median(differences))
    features=np.array([[scores[d],scores[head[i]],v,v-median,log(1+row['top100'].index(d)),1/log2(i+2)]
                       for (d,i),v in zip(items,differences)])
    winner=max(slate,key=scores.__getitem__)
    pos=min(range(7,10),key=lambda i:(scores[head[i]],-i))
    return items,features,items.index((winner,pos))


def fit(subset,mode):
    counts=Counter(r['domain'] for r in subset)
    xs,ys,ws=[],[],[]
    for r in subset:
        if mode=='all':
            ix=list(range(12))
        elif mode=='random':
            ix=[min(range(12),key=lambda j:digest([431,r['domain'],r['qid'],j]))]
        else:
            ix=[r['winner']]
        xs.append(r['x'][ix])
        ys.extend(r['y'][j] for j in ix)
        ws.extend([len(subset)/(len(counts)*counts[r['domain']]*len(ix))]*len(ix))
    x=np.concatenate(xs)
    y=np.array(ys)
    w=np.array(ws)
    assert abs(w.sum()-len(subset))<1e-7
    assert set(y)=={-1,0,1}
    freq=np.array([w[y==k].sum() for k in (-1,0,1)])/w.sum()
    scaler=StandardScaler().fit(x,sample_weight=w)
    model=LogisticRegression(C=1.,max_iter=500,random_state=431).fit(scaler.transform(x),y,sample_weight=w)
    assert list(model.classes_)==[-1,0,1] and model.n_iter_.max()<500
    return scaler,model,freq


def predict(root,work,output):
    begun=perf_counter()
    original=load(work/'predictions.json.gz')
    assert digest(original['rows'])==original['prediction_sha256']
    choices=load(work/'conditional-frozen.json.gz')
    assert digest(choices['rows'])==choices['sha256']
    relevance={(r['domain'],r['qid']):r['arms']['relevance'] for r in choices['rows']}
    scores=defaultdict(dict)
    for p in (work/'union.json.gz',work/'ordinary/union.json.gz'):
        for r in load(p)['rows']:
            k=r['domain'],r['qid']
            scores[k].update(zip(r['docs'],r['scores'],strict=True))
    training=[r for r in original['rows'] if r['size']==450]
    gold=label_bank(training,root/'data/track1_tempo',None,'reteco')
    fit_rows=[]
    for r in training:
        k=r['domain'],r['qid']
        items,x,win=pairs(r,r['arms']['shallow'],scores[k])
        y=[int(d in gold[k])-int(r['head'][i] in gold[k]) for d,i in items]
        fit_rows.append(dict(domain=k[0],qid=k[1],x=x,winner=win,y=y))
    outputs=[]
    folds={}
    for domain in sorted({r['domain'] for r in fit_rows}):
        subset=[r for r in fit_rows if r['domain']!=domain]
        models={mode:fit(subset,mode) for mode in ('all','random','selected')}
        folds[domain]={k:m[2].tolist() for k,m in models.items()}
        for r in original['rows']:
            if r['domain']!=domain or r['size']==450:
                continue
            k=domain,r['qid']
            for arm,slate in [('shallow',r['arms']['shallow']),('relevance',relevance[k])]:
                items,x,win=pairs(r,slate,scores[k])
                e,i=items[win]
                probs={name:model.predict_proba(sc.transform(x[win:win+1]))[0].tolist()
                       for name,(sc,model,_) in models.items()}
                probs['frequency']=folds[domain]['selected']
                gates={name:p[2]>p[0] for name,p in probs.items()}
                gates['median']=bool(scores[k][e]>np.median([scores[k][v] for v in r['head'][7:]]))
                outputs.append(dict(domain=k[0],qid=k[1],size=r['size'],arm=arm,head=r['head'],entrant=e,
                                    index=i,probabilities=probs,gates=gates))
    assert len(outputs)==2*433
    save(output,dict(rows=outputs,sha256=digest(outputs),folds=folds,elapsed_seconds=perf_counter()-begun))


def grade(root,frozen,output):
    p=load(frozen)
    assert digest(p['rows'])==p['sha256']
    gold=label_bank(p['rows'],root/'data/track1_tempo',None,'reteco')
    groups=defaultdict(lambda:defaultdict(list))
    counts=defaultdict(Counter)
    for r in p['rows']:
        d,q=r['domain'],r['qid']
        g=gold[d,q]
        h,e,i=r['head'],r['entrant'],r['index']
        cell=str(r['size'])+'/'+r['arm']
        outcome=int(e in g)-int(h[i] in g)
        one_hot=np.eye(3)[outcome+1]
        vals={'current':ndcg_at_k(h,g,10),'observed_gain':int(outcome==1),'observed_loss':int(outcome==-1)}
        for mode,accept in r['gates'].items():
            seq=h.copy()
            if accept:
                seq[i]=e
            vals[mode+'/ndcg']=ndcg_at_k(seq,g,10)
            counts[cell][mode+'/edits']+=int(accept)
            counts[cell][mode+'/helps']+=int(accept and outcome==1)
            counts[cell][mode+'/harms']+=int(accept and outcome==-1)
            if mode in r['probabilities']:
                probs=np.array(r['probabilities'][mode])
                vals[mode+'/brier']=float(((probs-one_hot)**2).sum())
                vals[mode+'/expected_gain']=probs[2]
                vals[mode+'/expected_loss']=probs[0]
        for mode in ('all','random','frequency','median'):
            vals['selected_minus_'+mode+'/ndcg']=vals['selected/ndcg']-vals[mode+'/ndcg']
            if mode!='median':
                vals['selected_minus_'+mode+'/brier']=vals['selected/brier']-vals[mode+'/brier']
        for k,v in vals.items():
            groups[cell][k].append((d,q,v))
    stats={cell:{k:bootstrap(items) for k,items in group.items()} for cell,group in groups.items()}
    gate=all(s['selected/ndcg']['point']>s['current']['point'] and
             all(s['selected_minus_'+k+'/ndcg']['point']>0 for k in ('all','median')) and
             all(s['selected_minus_'+k+'/brier']['point']<0 for k in ('all','random'))
             for cell,s in stats.items() if cell.endswith('/relevance'))
    save(output,dict(cells=stats,counts=counts,sha256=p['sha256'],eligible=gate,incremental_neural_calls=0,
                     fit_and_predict_seconds=p['elapsed_seconds']))
    for k,s in stats.items():
        print(k,{a:round(s[a]['point'],6) for a in ('current','median/ndcg','selected/ndcg','all/ndcg','all/brier','selected/brier')})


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
