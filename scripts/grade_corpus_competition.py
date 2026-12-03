"""Score four corpus-sampled full-index students against the frozen native controls."""
import argparse
from pathlib import Path

import numpy as np
import pytrec_eval

from analyze_bright_boundary_transfer import paired_intervals
from check_head_release import label_bank
from conditional_residual_retrieval import DOMAINS, load, save
from ir_metrics import ndcg_at_k
from score_query_fusion_ce import digest
from search_two_sided_dense import CORPUS_ARMS, CORPUS_RANKINGS, PUBLIC


def grade(root):
    old=load(PUBLIC/'two_sided_dense_results_20261203.json.gz')
    control={(r['domain'],r['qid']):r for r in old['rows']}
    bank=load(CORPUS_RANKINGS)
    assert len(bank['rows'])==1211 and digest(bank['rows'])==bank['sha256']
    labels=label_bank(bank['rows'],root/'data/track1_tempo',None,'reteco')
    rows=[];worst=0.
    for d in DOMAINS:
        local=[r for r in bank['rows'] if r['domain']==d]
        qrels={r['qid']:{doc:1 for doc in labels[d,r['qid']]} for r in local}
        evaluator=pytrec_eval.RelevanceEvaluator(qrels,{'ndcg_cut.10','recall.100'})
        scores={r['qid']:{} for r in local}
        for arm in CORPUS_ARMS:
            actual=evaluator.evaluate({r['qid']:{doc:-float(i) for i,doc in enumerate(r['ranks'][arm])} for r in local})
            for r in local:
                q=r['qid'];rank=r['ranks'][arm];gold=labels[d,q]
                assert len(set(rank))==len(rank)==100 and gold
                values=[ndcg_at_k(rank,gold),len(set(rank)&gold)/len(gold)]
                worst=max(worst,abs(values[0]-actual[q]['ndcg_cut_10']),abs(values[1]-actual[q]['recall_100']))
                scores[q][arm]=values
        for r in local:
            q=r['qid'];base=control[d,q]
            assert (base['fold'],base['component'])==(r['fold'],r['component'])
            scores[q].update({k:base['scores'][k] for k in ('query_taught','both_taught')})
            rows.append(dict(domain=d,qid=q,component=r['component'],fold=r['fold'],scores=scores[q]))
    assert worst<1e-12
    groups=[np.array([i for i,r in enumerate(rows) if r['domain']==d]) for d in DOMAINS]
    fields=('ndcg10','recall100')
    arrays={arm:np.array([r['scores'][arm] for r in rows]) for arm in rows[0]['scores']}
    macro={a:dict(zip(fields,np.mean([x[g].mean(0) for g in groups],0).tolist())) for a,x in arrays.items()}
    per={d:{arm:dict(zip(fields,x[g].mean(0).tolist())) for arm,x in arrays.items()} for d,g in zip(DOMAINS,groups)}
    contrasts={}
    for a,b in [('both_weighted','frozen'),('both_weighted','both_taught'),('both_weighted','query_weighted'),
                ('both_weighted','both_unweighted'),('query_weighted','query_unweighted'),
                ('both_unweighted','both_taught'),('query_unweighted','query_taught')]:
        contrasts[a+'_minus_'+b]=paired_intervals(rows,groups,arrays[a]-arrays[b],DOMAINS,fields,[r['component'] for r in rows])
    primary=contrasts['both_weighted_minus_frozen']['estimates']
    matched=contrasts['both_weighted_minus_query_weighted']['estimates']
    advance=primary['ndcg10']['point']>=.01 and primary['recall100']['point']>=.015 and all(matched[k]['point']>0 for k in fields)
    save(PUBLIC/'corpus_competition_results_20261203.json.gz',dict(rows=rows,macro=macro,per_domain=per,
         contrasts=contrasts,advance=advance,independent_metric_max_error=worst,rank_sha256=bank['sha256']))
    print('Corpus competition',macro,'advance',advance)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--root',type=Path,default=Path('D:/RETECO'))
    grade(cli.parse_args().root)
