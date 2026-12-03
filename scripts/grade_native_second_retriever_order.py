"""Freeze the out-of-fold order falsification and evaluate it using TRAIN only."""
from argparse import ArgumentParser
import hashlib
import json
from pathlib import Path

import numpy as np

from analyze_bright_boundary_transfer import paired_intervals
from conditional_residual_retrieval import DOMAINS, load, save
from ir_metrics import ndcg_at_k
from native_fixed_budget_nomination import z
from native_second_retriever_order import LOCK, PUBLIC
from score_query_fusion_ce import digest
from test_support_anchors import bootstrap

FROZEN=PUBLIC/'native_second_retriever_order_rankings_20261203.json.gz'
RESULT=PUBLIC/'native_second_retriever_order_results_20261203.json.gz'


def freeze(root,work):
    retrieval=load(work/'retrieval.json.gz')
    assert digest(retrieval['rows'])==retrieval['sha256']
    plan=load(LOCK)
    expected={(r['domain'],r['qid']):r for r in plan['queries']}
    rows, costs=[],{}
    for f in range(3):
        baseline=load(PUBLIC/f'native_crossfit_fold{f}_rankings_20261203.json.gz')
        fresh=load(work/f'fold{f}-scores.json.gz')
        inputs=load(work/f'fold{f}-inputs.private.json.gz')
        assert digest(inputs['rows'])==inputs['input_sha256']==fresh['input_sha256']
        assert digest(baseline['rows'])==baseline['sha256'] and digest(fresh['rows'])==fresh['row_sha256']
        assert fresh['inherited_cache']['row_sha256']==baseline['score_hashes']['tuned']
        assert fresh['model_sha256']==baseline['snapshot']['full_state_sha256']
        archived={(r['domain'],r['qid']):r for r in baseline['rows']}
        chosen=[r for r in retrieval['rows'] if r['fold']==f]
        costs[str(f)]={'new_cost':fresh['new_cost'],'former_cost':baseline['inference_cost']['tuned'],
                       'process':json.loads((work/f'fold{f}-wall.json').read_text())}
        for r,scored in zip(chosen,fresh['rows'],strict=True):
            d,q=r['domain'],r['qid']
            assert (scored['domain'],scored['qid'],scored['docs'])==(d,q,r['mixed'])
            assert archived[d,q]['dense']==r['first'] and expected[d,q]['fold']==f
            first,second,mixed=r['first'],r['second'],r['mixed']
            consensus=lambda seq:{doc:1/(60+i) for i,doc in enumerate(seq,1)}
            old,new=consensus(first),consensus(second)
            shuffled=consensus(sorted(second,key=lambda doc:hashlib.sha256(
                f'second-order-v1|{d}|{q}|{doc}'.encode()).digest()))
            mean=float(np.mean(list(new.values())))
            document_values=np.array([v['score'] for v in scored['documents']])
            orderings={'rrf':new,'membership':dict.fromkeys(second,mean),'shuffled':shuffled,'first_only':{}}
            ranks={'base':archived[d,q]['ranks']['tuned/fusion']}
            for arm,extra in orderings.items():
                values=np.array([old.get(doc,0)+extra.get(doc,0) for doc in mixed])
                ordered=np.argsort(-(z(values)+z(document_values)),kind='stable')
                ranks[arm]=[mixed[i] for i in ordered]
            real_values=np.array([old.get(doc,0)+new.get(doc,0) for doc in mixed])
            member_values=np.array([old.get(doc,0)+(mean if doc in new else 0.) for doc in mixed])
            for arm,values,ref in [('order_at_member_scale',real_values,member_values),
                                   ('member_at_order_scale',member_values,real_values)]:
                assert ref.std()>1e-12
                order=np.argsort(-((values-values.mean())/ref.std()+z(document_values)),kind='stable')
                ranks[arm]=[mixed[i] for i in order]
            logical={k:sum(v[k] for v in scored['documents']) for k in ('model_inputs','input_tokens')}
            logical['forward_batches']=(logical['model_inputs']+31)//32
            rows.append(dict(domain=d,qid=q,fold=f,component=expected[d,q]['component'],ranks=ranks,logical_ce=logical))
    assert len(rows)==len(expected)==767 and {(r['domain'],r['qid']) for r in rows}==set(expected)
    qp=json.loads((work/'query-profile-2048.json').read_text(encoding='utf8'))
    save(FROZEN,dict(rows=rows,sha256=digest(rows),retrieval_sha256=retrieval['sha256'],fold_costs=costs,
        query_profile={k:v for k,v in qp.items() if k!='token_records'},query_sha256=plan['sha256'],
        search_seconds=retrieval['search_seconds'],generated_tokens=0,api_calls=0))


def grade(root,work):
    from check_head_release import label_bank
    packet=load(FROZEN)
    plan=load(LOCK)
    rows=packet['rows']
    assert len(rows)==767 and digest(rows)==packet['sha256'] and packet['query_sha256']==plan['sha256']
    assert {(r['domain'],r['qid'],r['fold']) for r in rows}=={(r['domain'],r['qid'],r['fold']) for r in plan['queries']}
    gold=label_bank(rows,root/'data/track1_tempo',None,'reteco')
    scored=[]
    for r in rows:
        d,q=r['domain'],r['qid']
        pos=gold[d,q]
        assert pos
        ranks=r['ranks']
        metrics={arm:ndcg_at_k(rank,pos) for arm,rank in ranks.items()}
        metrics['order_value_effect']=.5*(metrics['order_at_member_scale']-metrics['membership']
                                           +metrics['rrf']-metrics['member_at_order_scale'])
        metrics['order_scale_effect']=.5*(metrics['member_at_order_scale']-metrics['membership']
                                           +metrics['rrf']-metrics['order_at_member_scale'])
        assert abs(metrics['order_value_effect']+metrics['order_scale_effect']-(metrics['rrf']-metrics['membership']))<1e-12
        metrics['zero_effect']=0.
        for arm in ('base','rrf'):
            hits=pos.intersection(ranks[arm])
            metrics[arm+'_recall100']=len(hits)/len(pos)
            metrics[arm+'_oracle']=ndcg_at_k(sorted(hits),pos)
        scored.append(dict(domain=d,qid=q,component=r['component'],fold=r['fold'],metrics=metrics))
    contrasts=[('primary','rrf','base'),('order','rrf','membership'),('shuffle','rrf','shuffled'),
               ('membership','membership','first_only'),('recall','rrf_recall100','base_recall100'),
               ('oracle','rrf_oracle','base_oracle'),('order_values','order_value_effect','zero_effect'),
               ('order_scale','order_scale_effect','zero_effect')]
    values=np.array([[r['metrics'][a]-r['metrics'][b] for _,a,b in contrasts] for r in scored])
    groups=[np.array([i for i,r in enumerate(scored) if r['domain']==d]) for d in DOMAINS]
    inference=paired_intervals(scored,groups,values,DOMAINS,[c[0] for c in contrasts],[r['component'] for r in scored])
    family={c[0]:bootstrap([(r['domain'],r['qid'],v) for r,v in zip(scored,values[:,i],strict=True)])
            for i,c in enumerate(contrasts)}
    means={k:float(np.mean([np.mean([scored[i]['metrics'][k] for i in g]) for g in groups])) for k in scored[0]['metrics']}
    primary=inference['estimates']['primary']
    advance=primary['point']>=.01 and primary['shared_support_ci95'][0]>0 and min(primary['leave_one_collection_out'].values())>0
    save(RESULT,dict(rows=scored,means=means,inference=inference,source_family=family,advance=advance,rank_sha256=packet['sha256']))
    print('Evidence-isolated second-retriever experiment',means,'primary',primary,'advance',advance)


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('freeze','grade'))
    cli.add_argument('--root',type=Path,default=Path('D:/RETECO'))
    a=cli.parse_args()
    (freeze if a.stage=='freeze' else grade)(a.root,a.root/'experiments/second-retriever-order-20261203')
