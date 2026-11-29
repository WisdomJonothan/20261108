"""Compare an exchange-outcome factorization with direct and pointwise controls."""

import argparse
from collections import Counter
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np
from sklearn.linear_model import LogisticRegression

from eval_evidence_preview_routing import (
    FIT_PANELS, HOLDOUT_PANELS, bootstrap, digest, group_by, labels_native, ndcg10, read, swap, write,
)


ARMS = ('current','pointwise','joint','preference','factorized')
DISCOUNTS = 1/np.log2(np.arange(4)+2)


def row_features(row):
    full = np.asarray(row['raw'])
    score = (full[:4]-full.mean())/max(float(full.std()),1.e-8)
    text = np.asarray(row['coverage'])[:4]
    return np.column_stack((score,DISCOUNTS,text[:,0],text[:,1:].mean(axis=1)))


def pair_features(docs):
    difference = docs[1:]-docs[0]
    means = (docs[1:]+docs[0])/2
    invariant = np.column_stack((np.abs(difference),means))
    signed = np.column_stack((difference,difference*means))
    return signed,invariant


def labels_for(row, bank):
    rel = bank[row['group'], row['qid']]
    values = np.asarray([d in rel for d in row['base'][:4]],dtype=int)
    return values,values[1:]-values[0]


def estimator(x,y,weights,intercept=True):
    weights = weights/weights.mean()
    center = np.average(x,axis=0,weights=weights) if intercept else np.zeros(x.shape[1])
    scale = np.sqrt(np.average((x-center)**2,axis=0,weights=weights)).clip(min=1.e-8)
    fitted = LogisticRegression(C=.3,max_iter=500,fit_intercept=intercept)
    fitted.fit((x-center)/scale,y,sample_weight=weights)
    return lambda value: fitted.predict_proba((value-center)/scale)


def fit(rows, gold):
    d, signed, invariant, topics, outcomes, weights = [],[],[],[],[],[]
    counts = Counter(r['group'] for r in rows)
    for r in rows:
        feat = row_features(r)
        u,v = pair_features(feat)
        labels, delta = labels_for(r,gold)
        d.extend(feat)
        signed.extend(u)
        invariant.extend(v)
        topics.extend(labels)
        outcomes.extend(delta)
        weights.append(1/counts[r['group']])
    u,v,w = np.asarray(signed),np.asarray(invariant),np.asarray(weights)
    y = np.asarray(outcomes)
    pair_weights = np.repeat(w,3)
    differing = y!=0
    orient = np.concatenate((u[differing],-u[differing]))
    signs = np.concatenate((y[differing]>0,y[differing]<0))
    pw = np.tile(pair_weights[differing],2)
    return {'pointwise':estimator(np.asarray(d),topics,np.repeat(w,4)),
            'joint':estimator(np.column_stack((u,v)),y,pair_weights),
            'change':estimator(v,differing,pair_weights),
            'direction':estimator(orient,signs,pw,intercept=False)}


def select(row, models):
    x = row_features(row)
    u,v = pair_features(x)
    doc_prob = models['pointwise'](x)[:,1]
    joint = models['joint'](np.column_stack((u,v)))
    direction = models['direction'](u)[:,1]
    change = models['change'](v)[:,1]
    factorized = np.column_stack((change*(1-direction),1-change,change*direction))
    gain = {'pointwise':doc_prob[1:]-doc_prob[0], 'joint':joint[:,2]-joint[:,0],
            'factorized':factorized[:,2]-factorized[:,0], 'preference':2*direction-1}
    ranks = {'current':row['base']}
    for a,delta in gain.items():
        value = delta*(DISCOUNTS[0]-DISCOUNTS[1:])
        best = int(np.argmax(value))
        ranks[a] = swap(row['base'],0,best+1) if value[best]>0 else row['base']
    return {k:row[k] for k in ('group','qid','panel')} | {'rankings':ranks,
            'probabilities':{'joint':joint.tolist(),'factorized':factorized.tolist()},
            'change_probability':change.tolist(),'conditional_preference':direction.tolist()}


def evaluate(rows, gold):
    groups = group_by(rows)
    losses = {a:{'log':[],'brier':[]} for a in ('joint','factorized')}
    for r in rows:
        key = r['group'],r['qid']
        relevant = gold[key]
        r['scores'] = {a:ndcg10(rank,relevant) for a,rank in r['rankings'].items()}
        _,label = labels_for({'base':r['rankings']['current'],'qid':r['qid'],'group':r['group']},gold)
        indices = label+1
        for a in ('joint','factorized'):
            p = np.asarray(r['probabilities'][a])
            losses[a]['log'].append([r['group'],float(-np.log(p[np.arange(3),indices].clip(min=1.e-8)).mean())])
            losses[a]['brier'].append([r['group'],float(np.square(p-np.eye(3)[indices]).sum(axis=1).mean())])
    macro = {a:mean(mean(r['scores'][a] for r in b) for b in groups.values()) for a in ARMS}
    contrasts = {f'{a}_minus_{ref}':bootstrap({g:[r['scores'][a]-r['scores'][ref] for r in b] for g,b in groups.items()})
                 for a,ref in (('factorized','current'),('factorized','joint'),('factorized','preference'),
                               ('pointwise','current'),('joint','current'))}
    outcome = {}
    for a,stats in losses.items():
        outcome[a] = {k:mean(mean(v for domain,v in values if domain==g) for g in groups) for k,values in stats.items()}
    direction = {a:{'improved':sum(r['scores'][a]>r['scores']['current']+1.e-12 for r in rows),
                    'harmed':sum(r['scores'][a]<r['scores']['current']-1.e-12 for r in rows),
                    'swaps':sum(r['rankings'][a]!=r['rankings']['current'] for r in rows)} for a in ARMS[1:]}
    return {'n':len(rows),'domains':len(groups),'macro':macro,'effects':contrasts,'pair_loss':outcome,
            'directions':direction,'per_query':rows}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for arg in ('prepared','data','output'):
        ap.add_argument(f'--{arg}',type=Path,required=True)
    args = ap.parse_args()
    if args.output.exists():
        ap.error('Use a fresh output path')
    native = read(args.prepared)
    rows = native['rows']
    if native['dataset']!='reteco_train' or len(rows)!=883 or len({(r['group'],r['qid']) for r in rows})!=883:
        raise ValueError('Expected complete, distinct native archive')
    train = [r for r in rows if r['panel'] in FIT_PANELS]
    if len(train)!=450:
        raise ValueError('Fit population changed')
    start = perf_counter()
    train_truth = labels_native(args.data,train)
    populations = {p:group_by([r for r in rows if r['panel']==p]) for p in HOLDOUT_PANELS}
    models = {g:fit([r for r in train if r['group']!=g],train_truth) for g in sorted(set().union(*populations.values()))}
    locked = {p:[select(r,models[g]) for g,b in batch.items() for r in b] for p,batch in populations.items()}
    fingerprints = {p:digest(v) for p,v in locked.items()}
    sec = perf_counter()-start
    print('locked',fingerprints,flush=True)
    results = {p:evaluate(row,labels_native(args.data,row)) for p,row in locked.items()}
    accepted = all(r['effects']['factorized_minus_current']['point']>=.005 and
                   all(r['effects'][f'factorized_minus_{a}']['ci95'][0]>0 for a in ('current','joint')) for r in results.values())
    for p,r in results.items():
        print(p,r['macro'],r['pair_loss'],r['directions'],flush=True)
    write(args.output,{'protocol':'PAIR_OUTCOME_PROTOCOL_20261129','passes':accepted,'fit_and_rank_cpu_seconds':sec,
                       'rank_hashes':fingerprints,'results':results})


if __name__=='__main__':
    main()
