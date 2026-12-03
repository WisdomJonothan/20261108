"""Grade full-domain transfer and apply the declared query-side advancement criteria."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import pytrec_eval

from analyze_bright_boundary_transfer import paired_intervals
from check_head_release import label_bank
from conditional_residual_retrieval import DOMAINS,load,save
from ir_metrics import ndcg_at_k
from score_query_fusion_ce import digest
from search_corpus_competition_lodo import ARMS,EXACT_RANKS,PUBLIC,RANKS,STRATIFIED_ARMS,STRATIFIED_RANKS
from prepare_corpus_competition_strata import LOCK
import json


def grade(root,stratified=False,exact=False):
    p=load(EXACT_RANKS if exact else STRATIFIED_RANKS if stratified else RANKS)
    assert len(p['rows'])==1211 and digest(p['rows'])==p['sha256'] and len(p['training'])==(13 if exact else 26 if stratified else 39)
    arms=ARMS+STRATIFIED_ARMS if (stratified or exact) else ARMS
    if exact:
        arms+=('query_exact',)
    treatment=arms[-1]
    matched=arms[-2]
    gold=label_bank(p['rows'],root/'data/track1_tempo',None,'reteco')
    rows=[];worst=0.
    for d in DOMAINS:
        local=[r for r in p['rows'] if r['domain']==d]
        evaluator=pytrec_eval.RelevanceEvaluator({r['qid']:{x:1 for x in gold[d,r['qid']]} for r in local},{'ndcg_cut.10','recall.100'})
        scores={r['qid']:{} for r in local}
        for arm in arms:
            evaluated=evaluator.evaluate({r['qid']:{doc:-float(i) for i,doc in enumerate(r['ranks'][arm])} for r in local})
            for r in local:
                q=r['qid'];rank=r['ranks'][arm];judged=gold[d,q]
                a,b=ndcg_at_k(rank,judged),len(set(rank)&judged)/len(judged)
                worst=max(worst,abs(evaluated[q]['ndcg_cut_10']-a),abs(evaluated[q]['recall_100']-b))
                scores[q][arm]=[a,b]
        for r in local:rows.append(dict(domain=d,qid=r['qid'],component=r['component'],scores=scores[r['qid']]))
    assert worst<1e-12
    groups=[np.array([i for i,r in enumerate(rows) if r['domain']==d]) for d in DOMAINS]
    fields=('ndcg10','recall100')
    values={c:np.array([r['scores'][c] for r in rows]) for c in arms}
    per={d:{c:dict(zip(fields,x[g].mean(0).tolist())) for c,x in values.items()} for d,g in zip(DOMAINS,groups)}
    macro={c:dict(zip(fields,np.mean([x[g].mean(0) for g in groups],0).tolist())) for c,x in values.items()}
    effects={}
    for c in arms[:-1]:
        effects[c]=paired_intervals(rows,groups,values[treatment]-values[c],DOMAINS,fields,[r['component'] for r in rows])
    primary=effects['frozen']['estimates']
    advance=(primary['ndcg10']['point']>=.01 and primary['recall100']['point']>=.015
             and all(primary[k]['shared_support_ci95'][0]>0 for k in fields))
    result=dict(rows=rows,macro=macro,per_domain=per,effects=effects,metric_error=worst,rank_sha256=p['sha256'])
    if stratified or exact:
        result['retrieval_movement']=attribute(root,p,gold,treatment)
        advance=advance and effects['query_weighted']['estimates']['recall100']['point']>0
    else:
        advance=advance and all(effects[matched]['estimates'][k]['point']>0 for k in fields)
    result['advance']=advance
    version='exact' if exact else 'stratified' if stratified else 'corpus_competition'
    name=f'native_lodo_{version}_results_20261203.json.gz'
    save(PUBLIC/name,result)
    print('Entire-domain held retrieval',macro,'advance to BGE',advance)


def attribute(root,packet,gold,treatment):
    lock=json.loads(LOCK.read_text(encoding='utf8'))
    assert lock['rows_sha256']==packet['strata_sha256']
    totals=Counter()
    from conditional_residual_retrieval import file_sha
    for d in DOMAINS:
        local={r['qid']:r for r in packet['rows'] if r['domain']==d}
        src=root/'runs'/f'dense_mxbai_{d}_train.trec'
        assert file_sha(src)==lock['archive_hashes'][d]
        old={q:{} for q in local}
        with src.open(encoding='utf8') as stream:
            for line in stream:
                q,_,doc,rank,_,_=line.split()
                if q in old and doc in gold[d,q]:
                    old[q][doc]=int(rank)
        for q,r in local.items():
            positives=gold[d,q]
            before=set(r['ranks']['query_weighted'])&positives
            after=set(r['ranks'][treatment])&positives
            for status,docs in [('added',after-before),('lost',before-after)]:
                for doc in docs:
                    position=old[q].get(doc,1001)
                    bucket='1–100' if position<=100 else '101–1000' if position<=1000 else 'above 1000'
                    totals[f'{status}/{bucket}']+=1
    return dict(totals)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--root',type=Path,default=Path('D:/RETECO'))
    modes=cli.add_mutually_exclusive_group()
    modes.add_argument('--stratified',action='store_true')
    modes.add_argument('--exact',action='store_true')
    a=cli.parse_args();grade(a.root,a.stratified,a.exact)
