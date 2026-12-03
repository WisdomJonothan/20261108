"""Verify the reciprocal-rank overlap floor on the earlier judged native shallow lists."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from check_head_release import label_bank
from conditional_residual_retrieval import load,save
from native_second_retriever_order import PUBLIC
from score_query_fusion_ce import digest


def main(root):
    work=root/'experiments/second-retriever-order-20261203'
    search=load(work/'retrieval.json.gz')
    reference=load(PUBLIC/'native_second_retriever_order_rankings_20261203.json.gz')
    assert digest(search['rows'])==search['sha256']==reference['retrieval_sha256']
    assert digest(reference['rows'])==reference['sha256']
    golden=label_bank(reference['rows'],root/'data/track1_tempo',None,'reteco')
    frozen={(r['domain'],r['qid']):r['ranks']['rrf'] for r in reference['rows']}
    source={(r['domain'],r['qid']):r for r in search['rows']}
    counts=Counter();rows=[]
    for f in range(3):
        bank=load(work/f'fold{f}-scores.json.gz')
        assert digest(bank['rows'])==bank['row_sha256']
        for r in bank['rows']:
            k=r['domain'],r['qid'];s=source[k]
            full=frozen[k]
            assert r['docs']==s['mixed']
            first,second=({doc:rank for rank,doc in enumerate(s[key],1)} for key in ('first','second'))
            mixed=set(r['docs'])
            both=mixed&set(first)&set(second)
            ce=np.array([x['score'] for x in r['documents']])
            ce_order=[r['docs'][i] for i in np.argsort(-ce,kind='stable')]
            prior={d:sum(1/(60+o[d]) for o in (first,second) if d in o) for d in mixed}
            if both:
                assert min(prior[d] for d in both)>=2/160
            counts['queries']+=1
            counts['queries_with_at_least_ten_double_votes']+=int(len(both)>=10)
            positives=[]
            for d in sorted(mixed&golden[k]-set(first)):
                rank=second[d]
                side='rank_1_to_20' if rank<=20 else 'rank_21_to_100'
                if rank>20 and both:assert prior[d]<min(prior[x] for x in both)
                ce_top=ce_order.index(d)<10;fusion_top=full.index(d)<10
                counts['new_positive']+=1;counts[side]+=1
                counts['ce_top10']+=int(ce_top);counts['fused_top10']+=int(fusion_top)
                counts[f'{side}_ce_top10']+=int(ce_top);counts[f'{side}_fused_top10']+=int(fusion_top)
                counts['lost_after_fusion']+=int(ce_top and not fusion_top)
                counts['gained_after_fusion']+=int(fusion_top and not ce_top)
                positives.append(dict(doc=d,diver_rank=rank,bge_rank=ce_order.index(d)+1,
                                     shallow_fusion_rank=full.index(d)+1,double_vote_docs=len(both)))
            rows.append(dict(domain=k[0],qid=k[1],double_votes=len(both),novel_positives=positives))
    previous=load(PUBLIC/'native_second_retriever_accounting_20261203.json.gz')
    assert counts['new_positive']==sum(r['metrics']['newly_added_positive'] for r in previous['rows'])
    assert counts['fused_top10']==sum(r['metrics']['new_positive_in_final_ten'] for r in previous['rows'])
    save(PUBLIC/'native_single_source_floor_20261203.json.gz',dict(rows=rows,counts=dict(counts),cutoff=100,rrf_constant=60,
         exclusive_strictly_below_all_dual_when_rank_over=20,rank_sha256=reference['sha256']))
    print(dict(counts))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--root',type=Path,default=Path('D:/RETECO'))
    main(cli.parse_args().root)
