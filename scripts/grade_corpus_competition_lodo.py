"""Grade full-domain transfer and apply the declared query-side advancement criteria."""
import argparse
from pathlib import Path

import numpy as np
import pytrec_eval

from analyze_bright_boundary_transfer import paired_intervals
from check_head_release import label_bank
from conditional_residual_retrieval import DOMAINS,load,save
from ir_metrics import ndcg_at_k
from score_query_fusion_ce import digest
from search_corpus_competition_lodo import ARMS,PUBLIC,RANKS


def grade(root):
    p=load(RANKS)
    assert len(p['rows'])==1211 and digest(p['rows'])==p['sha256'] and len(p['training'])==39
    gold=label_bank(p['rows'],root/'data/track1_tempo',None,'reteco')
    rows=[];worst=0.
    for d in DOMAINS:
        local=[r for r in p['rows'] if r['domain']==d]
        evaluator=pytrec_eval.RelevanceEvaluator({r['qid']:{x:1 for x in gold[d,r['qid']]} for r in local},{'ndcg_cut.10','recall.100'})
        scores={r['qid']:{} for r in local}
        for arm in ARMS:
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
    values={c:np.array([r['scores'][c] for r in rows]) for c in ARMS}
    per={d:{c:dict(zip(fields,x[g].mean(0).tolist())) for c,x in values.items()} for d,g in zip(DOMAINS,groups)}
    macro={c:dict(zip(fields,np.mean([x[g].mean(0) for g in groups],0).tolist())) for c,x in values.items()}
    effects={}
    for c in ARMS[:-1]:
        effects[c]=paired_intervals(rows,groups,values['query_weighted']-values[c],DOMAINS,fields,[r['component'] for r in rows])
    primary=effects['frozen']['estimates']
    advance=(primary['ndcg10']['point']>=.01 and primary['recall100']['point']>=.015
             and all(primary[k]['shared_support_ci95'][0]>0 and effects['query_unweighted']['estimates'][k]['point']>0 for k in fields))
    save(PUBLIC/'native_lodo_corpus_competition_results_20261203.json.gz',dict(rows=rows,macro=macro,per_domain=per,
         effects=effects,advance=advance,metric_error=worst,rank_sha256=p['sha256']))
    print('Entire-domain held retrieval',macro,'advance to BGE',advance)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--root',type=Path,default=Path('D:/RETECO'));grade(cli.parse_args().root)
