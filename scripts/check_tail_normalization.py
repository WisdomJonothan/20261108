"""Remove only low-ranked candidates and measure changes among the retained head."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from audit_candidate_evidence_flow import read
from fuse_scores import norm
from ir_metrics import ndcg_at_k
from query_seed_statistics import joint_effect


def main(root, output):
    study=root/'experiments/query-data-coverage-20261130'
    original=root/'experiments/query-stability-20261130/prepared-v2'
    train=read(original/'prepared.json.gz')
    targets=root/'experiments/fusion-query-correction-20261130/targets'
    assert train['fit_sha256']==json.loads((targets/'fusion-targets.json').read_text())['fit_sha256']
    with np.load(targets/'fusion-targets.npz') as data:
        positions,ce=data['positions'],data['ce_zscores']
    with np.load(original/'fitting-vectors.npz') as data:
        docs=np.take_along_axis(data['vectors'],positions[:,:,None],axis=1)
        positive=data['positives']
    meta=json.loads((study/'merged-vectors/summary.json').read_text())
    loc={(r['domain'],r['qid']):i for i,r in enumerate(meta['queries']) if r['dataset']=='reteco'}
    idx=[loc[r['domain'],r['qid']] for r in train['fit_rows']]
    arrays=[np.load(study/f'seed{seed}/vectors-large_e8.npy')[idx] for seed in (431,432,433)]
    groups=defaultdict(lambda:defaultdict(lambda:defaultdict(list)))
    for i,r in enumerate(train['fit_rows']):
        gold={d for d,y in zip(r['candidate_ids'],positive[i]) if y}
        ids=[r['candidate_ids'][j] for j in positions[i]]
        v=defaultdict(list)
        for bank in arrays:
            dense=docs[i].astype(float) @ bank[i].astype(float)
            c=ce[i].astype(float)
            old=np.argsort(-(norm(dense,'z')+norm(c,'z')),kind='stable')
            def ordinal_ranks(values):
                return np.argsort(np.argsort(-values,kind='stable'))
            def rrf(members):
                score=sum(1/(61+ordinal_ranks(s[members])) for s in (dense,c))
                return members[np.lexsort((members,-score))]
            all_ids=np.arange(len(c))
            rank_based=rrf(all_ids)
            # Both methods keep their original top tens. Tie-break by input ID.
            agreement_tail=np.minimum(np.argsort(old),np.argsort(rank_based))
            for depth in [90,75,50]:
                take=old[:depth]
                new=take[np.argsort(-(norm(dense[take],'z')+norm(c[take],'z')),kind='stable')]
                def score(order):
                    return ndcg_at_k([ids[j] for j in order[:10]],gold,10)
                v[f'{depth}/top1_change'].append(float(new[0]!=old[0]))
                v[f'{depth}/order_change'].append(float(not np.array_equal(new[:10],old[:10])))
                v[f'{depth}/set_change'].append(float(set(new[:10])!=set(old[:10])))
                v[f'{depth}/delta'].append(score(new)-score(old))
                v[f'{depth}/absolute_delta'].append(abs(score(new)-score(old)))
                assert score(take)==score(old)
                removed=np.lexsort((all_ids,-agreement_tail))[:100-depth]
                common=np.setdiff1d(all_ids,removed)
                assert set(old[:10])|set(rank_based[:10]) <= set(common)
                z=common[np.argsort(-(norm(dense[common],'z')+norm(c[common],'z')),kind='stable')]
                for name,first,second in [('z',old,z),('rrf',rank_based,rrf(common))]:
                    prefix=f'{depth}/common_tail_{name}'
                    v[prefix+'_set_change'].append(float(set(first[:10])!=set(second[:10])))
                    v[prefix+'_delta'].append(score(second)-score(first))
        for key,values in v.items():
            groups[key][r['domain']][r['qid'].rsplit('_',1)[0]].append(values)
    out=dict(role='exploratory deletion intervention on previously assessed 450-question native panel; original fixed CE has prior train exposure',
             queries=len(idx),seeds=[431,432,433],estimates={k:joint_effect(g) for k,g in groups.items()},new_model_calls=0)
    output.write_text(json.dumps(out,indent=2)+'\n',encoding='utf-8')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    main(args.root,args.output)
