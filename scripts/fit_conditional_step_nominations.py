"""Fit held-domain nomination utilities on counterfactual result prefixes."""
import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from coverage_cf_bound import read_steps
from score_query_fusion_ce import digest


PREFIXES=(1,5,10)


def feature_matrix(cos, ranks, depth):
    prefix=cos[:,:depth]
    peak,avg=prefix.max(axis=1),prefix.mean(axis=1)
    frac=depth/10.
    return np.column_stack((np.log(ranks),cos[:,0],peak,avg,prefix.std(axis=1),
                            np.full(len(ranks),frac),peak*frac,avg*frac))


def load(path):
    with gzip.open(path,'rt',encoding='utf-8') as stream:
        return json.load(stream)


def save(path,obj):
    temp=path.with_name(path.name+'.tmp')
    with gzip.open(temp,'wt',encoding='utf-8',compresslevel=2) as stream:
        json.dump(obj,stream,separators=(',',':'),allow_nan=False)
    temp.replace(path)


def prepare(root,work):
    by_domain=defaultdict(list)
    for r in load(work/'inputs.private.json.gz')['rows']:
        by_domain[r['domain']].append(r)
    generated=[]
    for domain,rows in sorted(by_domain.items()):
        folder=root/'data/track1_tempo'/domain
        fit_ids={r['qid'] for r in rows if r['size']==450}
        judgments=defaultdict(set)
        with (folder/'qrels_train.txt').open(encoding='utf-8') as f:
            for line in f:
                q,_,doc,y=line.split()
                if q in fit_ids and int(y)>0:
                    judgments[q].add(doc)
        steps={q:v for q,v in read_steps(folder/'qrels_steps_train.txt').items() if q in fit_ids}
        with (folder/'documents.jsonl').open(encoding='utf-8') as f:
            lookup={json.loads(line)['id']:i for i,line in enumerate(f)}
        bank=np.load(root/'emb'/f'doc_emb_mxbai_{len(lookup)}.npy',mmap_mode='r')
        for r in rows:
            h,q=r['head'],r['qid']
            positions=[(i,d) for i,d in enumerate(r['top100'],1) if d not in h]
            docs=[d for _,d in positions]
            v=bank[[lookup[d] for d in h+docs]].astype(float)
            v/=np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1e-12)
            cos=v[10:] @ v[:10].T
            features=[]
            targets=[]
            for depth in PREFIXES:
                features.append(feature_matrix(cos,[i for i,d in positions],depth))
                if q in steps:
                    unseen=set().union(*(s for s in steps[q].values() if s.isdisjoint(h[:depth])))
                    targets.append([int(d in unseen) for d in docs])
            record=dict(size=r['size'],qid=q,domain=domain,docs=docs,features=np.array(features))
            if q in steps:
                record.update(relevance=np.array([d in judgments[q] for d in docs]),missing=np.array(targets))
            generated.append(record)
        print('features',domain,flush=True)
    return generated


def train(records,kind):
    xs,ys,base_weights,domains=[],[],[],[]
    for r in records:
        rel=r['relevance']
        select=np.ones_like(rel) if kind=='relevance' else rel
        if not select.any():
            continue
        y=(np.tile(rel,(3,1)) if kind=='relevance' else
           np.roll(r['missing'],-1,axis=0) if kind=='shifted' else r['missing'])
        labels=y[:,select].reshape(-1)
        ys.append(labels)
        xs.append(r['features'][:,select,:].reshape(-1,8))
        base_weights.append(np.full(len(labels),1/len(labels)))
        domains.append(r['domain'])
    counts=Counter(domains)
    weights=np.concatenate([w/counts[d] for w,d in zip(base_weights,domains)])
    weights/=weights.mean()
    x,y=np.vstack(xs),np.concatenate(ys)
    scaler=StandardScaler().fit(x,sample_weight=weights)
    model=LogisticRegression(C=1.,max_iter=500,random_state=431)
    model.fit(scaler.transform(x),y,sample_weight=weights)
    assert model.n_iter_[0]<500
    return scaler,model


def run(root,work,output):
    start=perf_counter()
    records=prepare(root,work)
    prepared=perf_counter()-start
    fit=[r for r in records if 'missing' in r]
    assert all(r['size']==450 for r in fit)
    evals=[r for r in records if r['size'] in (242,191)]
    assert len(evals)==433
    assert not ({(r['domain'],r['qid']) for r in fit}&{(r['domain'],r['qid']) for r in evals})
    predictions=[]
    folds=[]
    fit_seconds=predict_seconds=0.
    for domain in sorted({r['domain'] for r in evals}):
        start=perf_counter()
        subset=[r for r in fit if r['domain']!=domain]
        models={k:train(subset,k) for k in ('relevance','aligned','shifted')}
        fit_seconds+=perf_counter()-start
        changed=sum(np.count_nonzero(r['relevance']&(r['missing'][0]!=r['missing'][2])) for r in subset)
        positive=sum(int(r['relevance'].sum()) for r in subset)
        folds.append(dict(domain=domain,fit_questions=len(subset),positives=positive,changed=changed))
        start=perf_counter()
        for r in evals:
            if r['domain']!=domain:
                continue
            x=r['features'][-1]
            p={k:m.predict_proba(s.transform(x))[:,1] for k,(s,m) in models.items()}
            scores=dict(relevance=p['relevance'],aligned=p['relevance']*(1+p['aligned']),
                        shifted=p['relevance']*(1+p['shifted']),only_new=p['relevance']*p['aligned'])
            arms={k:[r['docs'][i] for i in np.argsort(-v,kind='stable')[:4]] for k,v in scores.items()}
            arms['shallow']=r['docs'][:4]
            predictions.append({k:r[k] for k in ('size','qid','domain')}|dict(arms=arms))
        predict_seconds+=perf_counter()-start
        print('fit',domain,'counterfactual label changes',changed,flush=True)
    save(output,dict(rows=predictions,sha256=digest(predictions),folds=folds,unique_training_questions=len(fit),
                     unique_positives=sum(int(r['relevance'].sum()) for r in fit),
                     unique_changes=sum(np.count_nonzero(r['relevance']&(r['missing'][0]!=r['missing'][2])) for r in fit),
                     feature_preparation_seconds=prepared,training_seconds=fit_seconds,
                     inference_seconds=predict_seconds,incremental_neural_calls=0))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for flag in ('root','work','output'):
        parser.add_argument('--'+flag,type=Path,required=True)
    args=parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.root,args.work,args.output)
