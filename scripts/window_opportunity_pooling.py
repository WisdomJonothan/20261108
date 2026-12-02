"""Replay fixed MaxP calibration controls; freeze predictions before reading labels."""
import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path

import numpy as np
from check_head_release import label_bank
from coverage_cf_bound import read_steps
from ir_metrics import ndcg_at_k
from score_query_fusion_ce import digest
from test_support_anchors import bootstrap


def load(path):
    with gzip.open(path,'rt',encoding='utf8') as f:
        return json.load(f)


def save(path,packet):
    with gzip.open(path,'wt',encoding='utf8') as f:
        json.dump(packet,f,ensure_ascii=False,allow_nan=False)


def aggregations(windows):
    """Use only the current candidate pool, leaving each scored document out."""
    arrays=[np.asarray(s,dtype=np.float64) for s in windows]
    assert all(len(a)>0 and np.isfinite(a).all() for a in arrays)
    allscores=np.sort(np.concatenate(arrays))
    out=defaultdict(list)
    for scores in arrays:
        m=len(scores)
        maximum=float(scores.max())
        own_equal=int(np.count_nonzero(scores==maximum))
        lower=int(np.searchsorted(allscores,maximum,side='left'))-(m-own_equal)
        equal=int(np.searchsorted(allscores,maximum,side='right')-
                  np.searchsorted(allscores,maximum,side='left'))-own_equal
        n=len(allscores)-m
        assert n>0 and lower>=0 and equal>=0
        f=(lower+.5*equal+.5)/(n+1)
        assert 0<f<1
        out['max'].append(maximum)
        out['tail'].append(float(-np.log1p(-f)))
        out['opportunity'].append(float(-np.log(-np.expm1(m*np.log(f)))))
        out['mean'].append(float(scores.mean()))
        out['logmeanexp'].append(float(maximum+np.log(np.exp(scores-maximum).mean())))
    return {k:np.array(v) for k,v in out.items()}


def predict(work,path,identities=None):
    ce=load(work/'window-ce.private.json.gz')
    previous=load(work/'ce.private.json.gz')
    retrieval=load(work/'retrieval.json.gz')
    for p,k in ((ce,'row_sha256'),(previous,'row_sha256'),(retrieval,'sha256')):
        assert digest(p['rows'])==p[k]
    assert ce['input_sha256']==previous['input_sha256']
    assert ce['model_sha256']==previous['model_sha256']
    window_ids={}
    if identities is not None:
        audit=load(identities)
        assert audit['ce_sha256']==previous['row_sha256']
        assert digest(audit['rows'])==audit['sha256']
        window_ids={(r['domain'],r['docid']):r['window_sha256'] for r in audit['rows']}
    reference=None
    if (work/'predictions.json.gz').exists():
        reference=load(work/'predictions.json.gz')
        assert digest(reference['rows'])==reference['sha256']
        reference={(r['domain'],r['qid']):r['ranks']['original'] for r in reference['rows']}
    rows=[]
    maximum_drift=0.
    def z(a):
        return (a-a.mean())/a.std() if a.std()>1e-12 else a*0
    for r,b,old in zip(retrieval['rows'],ce['rows'],previous['rows'],strict=True):
        assert r['qid']==b['qid']==old['qid'] and r['domain']==b['domain']==old['domain']
        assert r['docs']==b['docs']==old['docs']
        lookup={d:i for i,d in enumerate(b['docs'])}
        docs=r['pools']['original']
        ix=[lookup[d] for d in docs]
        windows=[b['documents'][i]['window_scores'] for i in ix]
        for doc,prior in zip(b['documents'],old['documents'],strict=True):
            assert max(doc['window_scores'])==doc['score']
            assert len(doc['window_scores'])==doc['model_inputs']
            maximum_drift=max(maximum_drift,abs(doc['score']-prior['score']))
        stats=aggregations(windows)
        duplicate_windows=0 if window_ids else None
        if window_ids:
            deduplicated=[]
            for doc,values in zip(docs,windows,strict=True):
                hashes=window_ids[r['domain'],doc]
                assert len(hashes)==len(values)
                unique={}
                for h,value in zip(hashes,values,strict=True):
                    unique[h]=max(unique.get(h,float('-inf')),value)
                duplicate_windows+=len(values)-len(unique)
                assert max(unique.values())==max(values)
                deduplicated.append(list(unique.values()))
            dedup_stats=aggregations(deduplicated)
            for method in ('tail','opportunity'):
                stats[method+'_dedup']=dedup_stats[method]
        dense=np.asarray(r['scores']['original'])[ix]
        ranks={}
        for method,values in stats.items():
            for arm,score in (('ce',values),('joint',z(dense)+z(values))):
                ranks[method+'/'+arm]=[docs[i] for i in np.argsort(-score,kind='stable')]
        values=z(dense)+2*z(stats['max'])
        ranks['max_ce2/joint']=[docs[i] for i in np.argsort(-values,kind='stable')]
        rrf=np.zeros(len(docs))
        for values in (dense,stats['max']):
            for rank,i in enumerate(np.argsort(-values,kind='stable'),1):
                rrf[i]+=1/(60+rank)
        ranks['rrf/joint']=[docs[i] for i in np.argsort(-rrf,kind='stable')]
        if reference is not None:
            assert ranks['max/joint']==reference[r['domain'],r['qid']], 'The original ranking changed'
        rows.append({k:r[k] for k in ('qid','domain','cohort')}|
                    dict(docs=docs,ranks=ranks,window_count=[len(s) for s in windows],
                         duplicate_windows=duplicate_windows,
                         scores={k:v.tolist() for k,v in stats.items()}))
    save(path,dict(rows=rows,sha256=digest(rows),ce_sha256=ce['row_sha256'],
                   source_sha256=retrieval['sha256'],max_logit_replay_drift=maximum_drift,
                   cost=ce['new_cost']))
    print('Frozen pooling predictions',len(rows),'maximum replay drift',maximum_drift,flush=True)


def grade(root,path,output,dataset='reteco'):
    packet=load(path)
    assert digest(packet['rows'])==packet['sha256']
    gold=label_bank(packet['rows'],root/'data/track1_tempo' if dataset=='reteco' else None,
                    root/'data/external_evidence_20261129',dataset)
    steps={d:read_steps(root/'data/track1_tempo'/d/'qrels_steps_train.txt')
           for d in {r['domain'] for r in packet['rows']}} if dataset=='reteco' else {}
    groups=defaultdict(lambda:defaultdict(list))
    for r in packet['rows']:
        d,q,c=r['domain'],r['qid'],r['cohort']
        labels=gold[d,q]
        measured={}
        for name,seq in r['ranks'].items():
            measured[name+'/ndcg']=ndcg_at_k(seq,labels,10)
            measured[name+'/recall10']=len(set(seq[:10])&labels)/len(labels)
            measured[name+'/all10']=int(labels<=set(seq[:10]))
            required=list(steps.get(d,{}).get(q,{}).values())
            if required:
                measured[name+'/steps']=sum(bool(set(seq[:10])&s) for s in required)/len(required)
        for method in ('tail','opportunity','mean','logmeanexp'):
            measured[method+'_minus_max']=measured[method+'/joint/ndcg']-measured['max/joint/ndcg']
        measured['opportunity_minus_tail']=measured['opportunity/joint/ndcg']-measured['tail/joint/ndcg']
        for control in ('max_ce2','rrf'):
            measured['opportunity_minus_'+control]=measured['opportunity/joint/ndcg']-measured[control+'/joint/ndcg']
        if 'opportunity_dedup/joint' in r['ranks']:
            measured['opportunity_dedup_minus_raw']=measured['opportunity_dedup/joint/ndcg']-measured['opportunity/joint/ndcg']
        for k,v in measured.items():
            groups[c][k].append((d,q,v))
    metrics={c:{k:bootstrap(v) for k,v in m.items()} for c,m in groups.items()}
    save(output,dict(source_sha256=packet['sha256'],panels=metrics,
                     max_logit_replay_drift=packet['max_logit_replay_drift']))
    for c,m in metrics.items():
        print(c,{k:round(m[k+'/joint/ndcg']['point'],6) for k in ('max','tail','opportunity','mean','logmeanexp')})


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('predict','grade'))
    cli.add_argument('--root',type=Path,default=Path('D:/RETECO'))
    cli.add_argument('--work',type=Path,required=True)
    cli.add_argument('--predictions',type=Path,required=True)
    cli.add_argument('--output',type=Path)
    cli.add_argument('--dataset',choices=('reteco','musique','multihop_news'),default='reteco')
    cli.add_argument('--window-identities',type=Path,
                     help='Optional precomputed literal-window identities for registered duplication sensitivity')
    args=cli.parse_args()
    if args.stage=='predict':
        predict(args.work,args.predictions,args.window_identities)
    else:
        if args.output is None:
            cli.error('--output is required for grading')
        grade(args.root,args.predictions,args.output,args.dataset)
