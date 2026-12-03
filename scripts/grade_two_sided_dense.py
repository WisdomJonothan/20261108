"""Evaluate held native corpus searches after freezing all projection predictions."""
import argparse
from pathlib import Path
import numpy as np

from analyze_bright_boundary_transfer import paired_intervals
from check_head_release import label_bank
from conditional_residual_retrieval import DOMAINS,load,save
from ir_metrics import ndcg_at_k
from score_query_fusion_ce import digest
from search_two_sided_dense import ARMS,FROZEN,PUBLIC


def main(root):
    bank=load(FROZEN);assert len(bank['rows'])==1211 and bank['sha256']==digest(bank['rows'])
    gold=label_bank(bank['rows'],root/'data/track1_tempo',None,'reteco')
    result=[]
    tags=('ndcg10','recall100')
    for r in bank['rows']:
        relevant=gold[r['domain'],r['qid']];assert relevant
        scores={}
        for arm in ARMS:
            rank=r['ranks'][arm];assert len(set(rank))==len(rank)==100
            scores[arm]=[ndcg_at_k(rank,relevant),len(set(rank)&relevant)/len(relevant)]
        result.append(dict(domain=r['domain'],qid=r['qid'],component=r['component'],fold=r['fold'],scores=scores))
    groups=[np.array([i for i,r in enumerate(result) if r['domain']==d]) for d in DOMAINS]
    a={arm:np.array([r['scores'][arm] for r in result]) for arm in ARMS}
    macro={k:dict(zip(tags,np.mean([x[g].mean(0) for g in groups],0).tolist())) for k,x in a.items()}
    per_domain={d:{k:dict(zip(tags,x[g].mean(0).tolist())) for k,x in a.items()} for d,g in zip(DOMAINS,groups,strict=True)}
    cluster=[r['component'] for r in result]
    contrasts={
        'both_taught_minus_frozen':a['both_taught']-a['frozen'],
        'both_taught_minus_query_taught':a['both_taught']-a['query_taught'],
        'both_gold_minus_query_gold':a['both_gold']-a['query_gold'],
        'teach_query_only':a['query_taught']-a['query_gold'],
        'teach_two_sided':a['both_taught']-a['both_gold'],
        'teaching_architecture_interaction':(a['both_taught']-a['both_gold'])-(a['query_taught']-a['query_gold'])}
    inference={k:paired_intervals(result,groups,v,list(DOMAINS),list(tags),cluster) for k,v in contrasts.items()}
    primary=inference['both_taught_minus_frozen']['estimates'];matched=inference['both_taught_minus_query_taught']['estimates']
    advance=primary['ndcg10']['point']>=.01 and primary['recall100']['point']>=.015 and all(matched[m]['point']>0 for m in tags)
    save(PUBLIC/'two_sided_dense_results_20261203.json.gz',dict(rows=result,macro=macro,per_domain=per_domain,
        paired=inference,advance=advance,predictions=bank['sha256'],gate_scope='A pass qualifies for full fused BGE validation on held TRAIN only.'))
    print('Full native retrieval',macro,'advance',advance,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('--root',type=Path,default=Path('D:/RETECO'))
    main(cli.parse_args().root)
