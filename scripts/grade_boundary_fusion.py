"""Freeze and grade the crossed candidate-pool and dense-score BGE comparison."""
import argparse
import json
from pathlib import Path

import numpy as np

from analyze_bright_boundary_transfer import paired_intervals
from check_head_release import label_bank
from conditional_residual_retrieval import DOMAINS,load,save
from ir_metrics import ndcg_at_k
from native_fixed_budget_nomination import z
from prepare_boundary_fusion import LOCK
from score_query_fusion_ce import digest
from search_two_sided_dense import PUBLIC


RANKS=PUBLIC/'native_boundary_fusion_rankings_20261205.json.gz'
RESULTS=PUBLIC/'native_boundary_fusion_results_20261205.json.gz'
NAMES=('frozen','dynamic')


def freeze(work):
    lock=json.loads(LOCK.read_text(encoding='utf8'))
    rows=[];cost={}
    for fold in range(3):
        folder=work/f'fold{fold}'
        scores=load(folder/'scores.json.gz')
        metadata=load(folder/'crossed.json.gz')
        identity=lock['folds'][str(fold)]
        assert scores['row_sha256']==digest(scores['rows']) and scores['input_sha256']==identity['input_sha256']
        assert scores['model_sha256']==identity['model_sha256']
        assert scores['inherited_cache']['row_sha256']==identity['cache_sha256']
        assert metadata['sha256']==identity['metadata_sha256']==digest(metadata['rows'])
        assert metadata['input_sha256']==identity['input_sha256']
        assert len(metadata['rows'])==len(scores['rows'])==identity['queries']
        assert sum(r['new_documents'] for r in scores['rows'])==identity['new_pairs']
        cost[fold]=scores['new_cost']
        for a,b in zip(metadata['rows'],scores['rows'],strict=True):
            assert (a['domain'],a['qid'],a['docs'])==(b['domain'],b['qid'],b['docs'])
            position={doc:i for i,doc in enumerate(a['docs'])}
            ce=np.array([v['score'] for v in b['documents']])
            assert len(ce)==len(position)
            dense={k:np.array(v) for k,v in a['scores'].items()}
            ranked={};deploy={}
            for pool in NAMES:
                docs=a['pools'][pool]
                idx=[position[d] for d in docs]
                assert len(set(docs))==100
                sub=ce[idx]
                score={f'{pool}/ce':sub}
                for arm in NAMES:
                    score[f'{pool}/fuse_{arm}']=z(sub)+z(dense[arm][idx])
                ranked.update({k:[docs[i] for i in np.argsort(-v,kind='stable')] for k,v in score.items()})
                ranked[pool+'/dense']=docs
                lengths=[b['documents'][i] for i in idx]
                windows=sum(s['model_inputs'] for s in lengths)
                deploy[pool]=dict(windows=windows,forwards=(windows+31)//32,tokens=sum(s['input_tokens'] for s in lengths))
            rows.append(dict(domain=a['domain'],qid=a['qid'],component=a['component'],fold=fold,
                             ranks=ranked,deployment_inputs=deploy))
    assert len(rows)==len({(r['domain'],r['qid']) for r in rows})==1211
    save(RANKS,dict(rows=rows,sha256=digest(rows),input_lock=lock,cost=cost))
    print('All native boundary fusion rankings frozen',flush=True)


def evidence_coverage(data):
    inventory=load(PUBLIC/'native_minimum_evidence_inventory_20261203.json.gz')
    assert digest(inventory['rows'])==inventory['rows_sha256']
    lookup={(r['domain'],r['qid']):r['steps'] for r in inventory['rows']}
    rows=[]
    for r in data:
        steps=[set(s) for s in lookup.get((r['domain'],r['qid']),[])]
        if not steps:
            continue
        pools={a:set(r['ranks'][a+'/dense']) for a in NAMES}
        heads={a:set(r['ranks'][a+'/fuse_'+a][:10]) for a in NAMES}
        if 'frozen/fuse_dynamic' in r['ranks']:
            pools['fixed_pool_dynamic_score']=pools['frozen']
            heads['fixed_pool_dynamic_score']=set(r['ranks']['frozen/fuse_dynamic'][:10])
        covered={k:{a:{i for i,s in enumerate(steps) if stage[a]&s} for a in stage}
                 for k,stage in [('pool',pools),('head',heads)]}
        cells={k:{a:[len(v[a])/len(steps),len(v[a])==len(steps)] for a in v} for k,v in covered.items()}
        gained=covered['pool']['dynamic']-covered['pool']['frozen']
        lost=covered['pool']['frozen']-covered['pool']['dynamic']
        rows.append(dict(domain=r['domain'],qid=r['qid'],component=r['component'],
                         multiple_documents=bool(all(steps) and not set.intersection(*steps)),
                         scores=cells,added_steps=len(gained),lost_steps=len(lost),
                         added_steps_delivered=len(gained&covered['head']['dynamic'])))
    reports={}
    for name,cohort in [('all',rows),('multiple',[r for r in rows if r['multiple_documents']])]:
        domains=sorted({r['domain'] for r in cohort})
        groups=[np.array([i for i,r in enumerate(cohort) if r['domain']==d]) for d in domains]
        matrix={a:np.array([r['scores']['pool'][a]+r['scores']['head'][a] for r in cohort])
                for a in cohort[0]['scores']['head']}
        fields=('pool_coverage','pool_complete','head_coverage','head_complete')
        macro={a:dict(zip(fields,np.mean([v[g].mean(0) for g in groups],0).tolist())) for a,v in matrix.items()}
        contrast=paired_intervals(cohort,groups,matrix['dynamic']-matrix['frozen'],domains,fields,
                                  [r['component'] for r in cohort])
        totals={f:sum(r[f] for r in cohort) for f in ('added_steps','lost_steps','added_steps_delivered')}
        reports[name]=dict(queries=len(cohort),macro=macro,paired=contrast,counts=totals)
        if 'fixed_pool_dynamic_score' in matrix:
            reports[name]['fixed_pool_paired']=paired_intervals(
                cohort,groups,matrix['fixed_pool_dynamic_score']-matrix['frozen'],
                domains,fields,[r['component'] for r in cohort])
    return dict(reports=reports,rows=rows,source_sha256=inventory['rows_sha256'])


def score(root):
    packet=load(RANKS)
    assert digest(packet['rows'])==packet['sha256']
    data=packet['rows']
    gold=label_bank(data,root/'data/track1_tempo',None,'reteco')
    arms=tuple(data[0]['ranks'])
    rows=[]
    for r in data:
        truth=gold[r['domain'],r['qid']]
        scores={a:ndcg_at_k(r['ranks'][a],truth) for a in arms}
        for pool in NAMES:
            rank=r['ranks'][pool+'/dense']
            relevant=[d for d in rank if d in truth]
            scores[pool+'/oracle']=ndcg_at_k(relevant,truth)
            scores[pool+'/recall']=len(relevant)/len(truth)
        rows.append(dict(domain=r['domain'],qid=r['qid'],component=r['component'],scores=scores))
    samples=[np.array([i for i,r in enumerate(rows) if r['domain']==d]) for d in DOMAINS]
    columns={k:np.array([r['scores'][k] for r in rows]) for k in rows[0]['scores']}
    macro={k:float(np.mean([v[g].mean() for g in samples])) for k,v in columns.items()}
    a=columns['frozen/fuse_frozen']
    b=columns['dynamic/fuse_frozen']
    c=columns['frozen/fuse_dynamic']
    d=columns['dynamic/fuse_dynamic']
    members=.5*((b-a)+(d-c))
    dense=.5*((c-a)+(d-b))
    np.testing.assert_allclose(members+dense,d-a,atol=1e-13)
    values=np.column_stack([d-a,members,dense,columns['dynamic/ce']-columns['frozen/ce'],
                            columns['dynamic/oracle']-columns['frozen/oracle']])
    contrasts=paired_intervals(rows,samples,values,DOMAINS,('total','candidate_pool','dense_scores','ce_only','pool_oracle'),
                               [r['component'] for r in rows])
    direct=paired_intervals(rows,samples,np.column_stack([c-a,d-c,b-a]),DOMAINS,
                            ('fixed_pool_only_new_score','extra_pool_change_after_scoring','fixed_scores_only_new_pool'),
                            [r['component'] for r in rows])
    resources={a:{k:float(np.mean([r['deployment_inputs'][a][k] for r in data]))
                  for k in ('windows','forwards','tokens')} for a in NAMES}
    save(RESULTS,dict(rows=rows,macro=macro,paired=contrasts,secondary_cell_contrasts=direct,
                      cost=packet['cost'],deployment_inputs=resources,
                      evidence_coverage=evidence_coverage(data),rank_sha256=packet['sha256']))
    print('Held native fusion',macro,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('freeze','grade'))
    cli.add_argument('--root',type=Path,default=Path('D:/RETECO'))
    cli.add_argument('--work',type=Path,default=Path('D:/RETECO/experiments/boundary-fusion-20261205'))
    a=cli.parse_args()
    if a.stage=='freeze':freeze(a.work)
    else:score(a.root)
