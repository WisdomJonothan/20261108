"""Fit one scalar on previous blocks and test representability of local top-ten edits."""
import argparse
from collections import Counter,defaultdict
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from check_head_release import label_bank
from confirm_reference_scale import load
from fit_conditional_step_nominations import save
from ir_metrics import ndcg_at_k
from lib_reteco import load_corpus
from score_query_fusion_ce import digest
from test_deep_nominations import choose
from test_support_anchors import bootstrap


GRID=(0.,.25,.5,.75,1.,1.25,1.5,2.,4.)


def scores(dense,ce):
    def scaled(x):
        x=np.array(x,dtype=float)
        return x/x.std() if x.std() else np.zeros_like(x)
    return scaled(dense),scaled(ce)


def ranking(pool,d,c,alpha):
    return [pool[i] for i in np.argsort(-(d+alpha*c),kind='stable')[:10]]


def possible(pool,d,c,head,ordered):
    inside=[pool.index(item) for item in head]
    outside=[i for i in range(len(pool)) if i not in inside]
    constraints=[(i,j) for i in inside for j in outside]
    if ordered:
        constraints+=list(zip(inside,inside[1:]))
    low,high=0.,np.inf
    for i,j in constraints:
        a,b=d[i]-d[j],c[i]-c[j]
        if b==0:
            if a<0 or (a==0 and i>j):
                return None
        elif b>0:
            low=max(low,-a/b)
        else:
            high=min(high,-a/b)
        if high<low:
            return None
    witness=[low]
    if np.isfinite(high):
        witness.extend([(low+high)/2,high])
    else:
        witness.append(low+max(1.,abs(low)))
    for alpha in witness:
        top=ranking(pool,d,c,alpha)
        if (top==head if ordered else set(top)==set(head)):
            return float(alpha)
    return None


def from_full_matrix(base,exp,ds,ce,pred):
    folder=base/'confirmation'/ds
    ids,_=load_corpus(folder/'data/track1_tempo'/ds)
    docs=np.load(folder/f'emb/doc_emb_mxbai_{len(ids)}.npy',mmap_mode='r')
    mat=np.load(exp/'encoder/vectors-adapted.npy')@docs.T
    for i,(r,p) in enumerate(zip(ce,pred,strict=True)):
        assert r['qid']==p['qid']
        ix=np.argsort(-mat[i],kind='stable')[:100]
        pool=[ids[j] for j in ix]
        book=dict(zip(r['docs'],[t['score'] for t in r['documents']]))
        dense,c=scores(mat[i,ix],[book[k] for k in pool])
        yield r,p,pool,dense,c


def fit(root,output):
    base=root/'experiments/query-data-coverage-20261130'
    external=root/'data/external_evidence_20261129'
    previous=load(root/'experiments/deep-nomination-20261201/ordinary-external.json.gz')['rows']
    refs={(r['block'],r['dataset'],r['qid']):r['rankings']['current'] for r in previous}
    groups=defaultdict(lambda:defaultdict(list))
    def add(block,ds,r,pool,d,c,g):
        assert ranking(pool,d,c,1.)==refs[block,ds,r['qid']]
        groups[ds,block][r['domain']].append([ndcg_at_k(ranking(pool,d,c,a),g,10) for a in GRID])
    for block,folder in [('first',base),('second',base/'confirmation')]:
        inputs=load(folder/'fusion-inputs.private.json.gz')['rows']
        bank=load(folder/'fusion-ce.json.gz')['rows']
        labels={ds:label_bank([r for r in inputs if r['dataset']==ds],None,external,ds) for ds in ('musique','multihop_news')}
        for r,b in zip(inputs,bank,strict=True):
            ds=r['dataset']
            pool=r['candidate_sets']['large_e8_s431']
            dense=dict(zip(r['docs'],r['dense_scores']['large_e8_s431']))
            ce=dict(zip(b['docs'],[x['score'] for x in b['documents']]))
            d,c=scores([dense[k] for k in pool],[ce[k] for k in pool])
            add(block,ds,r,pool,d,c,labels[ds][r['domain'],r['qid']])
    recent=root/'experiments/reference-scale-confirmation-20261201'
    ce=load(recent/'union-ce.json.gz')['rows']
    pr=load(recent/'predictions.json')['predictions']
    gold=label_bank(ce,None,external,'musique')
    for r,p,pool,d,c in from_full_matrix(base,recent,'musique',ce,pr):
        add('last64','musique',r,pool,d,c,gold[r['domain'],r['qid']])
    panel={k:np.mean([np.mean(v,axis=0) for v in grp.values()],axis=0) for k,grp in groups.items()}
    combined=np.mean([np.mean([v for (dataset,_),v in panel.items() if dataset==ds],axis=0) for ds in ('musique','multihop_news')],axis=0)
    best=min(range(len(GRID)),key=lambda i:(-combined[i],abs(GRID[i]-1),GRID[i]))
    save(output,dict(grid=GRID,averages=combined.tolist(),selected=GRID[best],
                     per_block={ds+'/'+block:v.tolist() for (ds,block),v in panel.items()},n=len(refs)))
    print('fitted prior coefficient',GRID[best],flush=True)


def freeze(root,work,fitted,out):
    alpha=load(fitted)['selected']
    base=root/'experiments/query-data-coverage-20261130'
    records=[]
    for ds in ('musique','multihop_news'):
        folder=work/ds
        ce=load(folder/'ce.private.json.gz')['rows']
        preds=load(folder/'predictions.json.gz')['rows']
        for r,p,pool,d,c in from_full_matrix(base,folder,ds,ce,preds):
            current=ranking(pool,d,c,1.)
            assert current==p['ranks']['current']
            local=p['ranks']['relevance/median']
            if current==local:
                any_set=any_order=1.
            else:
                any_set=possible(pool,d,c,local,False)
                any_order=possible(pool,d,c,local,True)
                assert any_order is None or any_set is not None
            raw=dict(zip(pool,c))
            # Use original CE values for near-tie gate decisions.
            raw.update(zip(r['docs'],[v['score'] for v in r['documents']]))
            choices={k:choose(current,offer,raw) for k,offer in p['offers'].items()}
            records.append(dict(domain=r['domain'],dataset=ds,qid=r['qid'],pool=pool,current=current,local=local,
                                shallow=p['ranks']['shallow/median'],offers=p['offers'],choices=choices,
                                any_set=any_set,any_order=any_order,fitted=ranking(pool,d,c,alpha),
                                doubled=ranking(pool,d,c,2.)))
    save(out,dict(rows=records,sha256=digest(records),alpha=alpha))


def grade(root,frozen,output):
    from math import log2
    p=load(frozen)
    assert p['sha256']==digest(p['rows'])
    groups=defaultdict(lambda:defaultdict(list))
    counts=defaultdict(Counter)
    for ds in ('musique','multihop_news'):
        s=[r for r in p['rows'] if r['dataset']==ds]
        gold=label_bank(s,None,root/'data/external_evidence_20261129',ds)
        for r in s:
            d,q=r['domain'],r['qid']
            g=gold[d,q]
            current=r['current']
            m={k:ndcg_at_k(r[k],g,10) for k in ('current','local','fitted','doubled','shallow')}
            category='help' if m['local']>m['current'] else 'harm' if m['local']<m['current'] else 'neutral'
            if r['local']!=current:
                counts[ds]['edits']+=1
                counts[ds][category]+=1
                for k in ('any_set','any_order'):
                    counts[ds][k]+=int(r[k] is not None)
                    counts[ds][category+'_'+k]+=int(r[k] is not None)
            idcg=sum(1/log2(i+2) for i in range(min(10,len(g))))
            def oracle(docs,pos):
                return max([0.]+[(int(e in g)-int(current[i] in g))/(idcg*log2(i+2)) for e in docs for i in pos])
            m['pool_oracle']=oracle(set(r['pool'])-set(current),range(7,10))
            for k,slate in r['offers'].items():
                choice=r['choices'][k]
                m[k+'_slate_oracle']=oracle(slate,range(7,10))
                m[k+'_entrant_fixed']=oracle([choice['entrant']],range(7,10))
                m[k+'_pair_fixed']=oracle([choice['entrant']],[choice['pos']])
            for k in ('current','shallow','doubled','fitted'):
                m['local_minus_'+k]=m['local']-m[k]
            for k,v in m.items():
                groups[ds][k].append((d,q+'_single',v))
    summary={ds:{k:bootstrap(obs) for k,obs in m.items()} for ds,m in groups.items()}
    save(output,dict(alpha=p['alpha'],metrics=summary,counts=counts,sha256=p['sha256']))
    print('alpha',p['alpha'],dict(counts))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('fit','freeze','grade'))
    for flag in ('root','work','fitted','frozen','output'):
        parser.add_argument('--'+flag,type=Path,required=flag in ('root','work','fitted'))
    args=parser.parse_args()
    with threadpool_limits(limits=1):
        if args.stage=='fit':
            fit(args.root,args.fitted)
        elif args.stage=='freeze':
            freeze(args.root,args.work,args.fitted,args.frozen)
        else:
            grade(args.root,args.frozen,args.output)
