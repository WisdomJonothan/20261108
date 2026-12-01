"""Freeze and grade external paired nominations from the native relevance control."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from check_head_release import label_bank
from confirm_reference_scale import load
from fit_conditional_step_nominations import feature_matrix,prepare,save,train
from ir_metrics import ndcg_at_k
from lib_reteco import load_corpus
from score_query_fusion_ce import digest
from test_deep_nominations import choose
from test_support_anchors import bootstrap


def archive_rows(folder):
    inputs=load(folder/'fusion-inputs.private.json.gz')['rows']
    scores=load(folder/'fusion-ce.json.gz')['rows']
    orders=load(folder/'fusion-ranks.json.gz')['rows']
    for r,c,o in zip(inputs,scores,orders,strict=True):
        assert (r['dataset'],r['qid'])==(c['dataset'],c['qid'])==(o['dataset'],o['qid'])
        assert c['docs']==r['docs']
        yield r,o['rankings']['large_e8_s431__joint'][:10],r['candidate_sets']['large_e8_s431'],dict(zip(c['docs'],c['documents']))


def run(root,work,output):
    start=perf_counter()
    train_rows=[r for r in prepare(root,work) if 'missing' in r]
    assert len(train_rows)==405
    scaler,model=train(train_rows,'relevance')
    elapsed=perf_counter()-start
    weights=dict(mean=scaler.mean_.tolist(),scale=scaler.scale_.tolist(),coef=model.coef_[0].tolist(),
                 intercept=float(model.intercept_[0]))
    base=root/'experiments/query-data-coverage-20261130'
    banks={}
    for ds in ('musique','multihop_news'):
        folder=base/'confirmation'/ds
        ids,_=load_corpus(folder/'data/track1_tempo'/ds)
        banks[ds]=(ids,{d:i for i,d in enumerate(ids)},np.load(folder/f'emb/doc_emb_mxbai_{len(ids)}.npy',mmap_mode='r'))
    records=[]
    def score(block,r,head,candidates,book):
        ds=r['dataset']
        assert set(head)<=set(candidates) and len(set(candidates))==100
        ids,lookup,bank=banks[ds]
        positions=[(i,d) for i,d in enumerate(candidates,1) if d not in head]
        docs=[d for _,d in positions]
        v=bank[[lookup[d] for d in head+docs]].astype(float)
        v/=np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1e-12)
        x=feature_matrix(v[10:] @ v[:10].T,[i for i,d in positions],10)
        prob=model.predict_proba(scaler.transform(x))[:,1]
        arms={'shallow':docs[:4],'relevance':[docs[i] for i in np.argsort(-prob,kind='stable')[:4]]}
        raw={d:m['score'] for d,m in book.items()}
        ranks={'current':head}
        costs={}
        for arm,slate in arms.items():
            pick=choose(head,slate,raw)
            for gate,accept in pick['gate'].items():
                seq=head.copy()
                if accept:
                    seq[pick['pos']]=pick['entrant']
                ranks[arm+'/'+gate]=seq
            paid=[book[d] for d in head[7:]+slate]
            costs[arm]=dict(docs=7,windows=sum(p['model_inputs'] for p in paid),tokens=sum(p['input_tokens'] for p in paid))
        records.append(dict(block=block,dataset=ds,domain=r['domain'],qid=r['qid'],rankings=ranks,offers=arms,cost=costs))
    for block,folder in [('first',base),('second',base/'confirmation')]:
        for r,head,pool,book in archive_rows(folder):
            score(block,r,head,pool,book)
    recent=root/'experiments/reference-scale-confirmation-20261201'
    new=load(recent/'predictions.json')['predictions']
    ce=load(recent/'union-ce.json.gz')['rows']
    ids,_,bank=banks['musique']
    sims=np.load(recent/'encoder/vectors-adapted.npy') @ bank.T
    for i,(pred,r) in enumerate(zip(new,ce,strict=True)):
        assert pred['qid']==r['qid']
        pool=[ids[j] for j in np.argsort(-sims[i],kind='stable')[:100]]
        score('last64',r,pred['rankings']['joint'],pool,dict(zip(r['docs'],r['documents'])))
    assert len(records)==272
    save(output,dict(rows=records,sha256=digest(records),weights=weights,training_and_features_seconds=elapsed))


def grade(root,frozen,output):
    packet=load(frozen)
    rows=packet['rows']
    assert digest(rows)==packet['sha256']
    result={}
    for block,ds in sorted({(r['block'],r['dataset']) for r in rows}):
        subset=[r for r in rows if (r['block'],r['dataset'])==(block,ds)]
        gold=label_bank(subset,None,root/'data/external_evidence_20261129',ds)
        fields=defaultdict(list)
        counts=Counter()
        cost=defaultdict(Counter)
        for r in subset:
            d,q=r['domain'],r['qid']
            g=gold[d,q]
            m={arm:ndcg_at_k(seq,g,10) for arm,seq in r['rankings'].items()}
            for arm,slate in r['offers'].items():
                m[arm+'/hit']=int(not set(slate).isdisjoint(g))
                cost[arm].update(r['cost'][arm])
                diff=m[arm+'/median']-m['current']
                counts[arm+'_helps']+=int(diff>0)
                counts[arm+'_harms']+=int(diff<0)
            for key in ('hit','median','pair'):
                m['paired/'+key]=m['relevance/'+key]-m['shallow/'+key]
            for k,v in m.items():
                # External question identifiers are independent units in these panels.
                fields[k].append((d,q+'_single',v))
        result[block+'/'+ds]=dict(n=len(subset),metrics={k:bootstrap(v) for k,v in fields.items()},
                                  costs=cost,changes=counts)
    save(output,dict(panels=result,training_questions=405,sha256=packet['sha256'],new_model_calls=0))
    for k,p in result.items():
        print(k,{m:round(p['metrics'][m]['point'],6) for m in ('current','shallow/hit','relevance/hit','paired/median')})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('predict','grade'))
    for flag in ('root','work','frozen','output'):
        parser.add_argument('--'+flag,type=Path,required=flag!='output')
    args=parser.parse_args()
    with threadpool_limits(limits=1):
        if args.stage=='predict':
            run(args.root,args.work,args.frozen)
        else:
            grade(args.root,args.frozen,args.output)
