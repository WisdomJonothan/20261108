"""Cross fixed-pool reranking and complete-corpus search for identical native students."""
import argparse
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from analyze_bright_boundary_transfer import paired_intervals
from check_head_release import label_bank
from conditional_residual_retrieval import DOMAINS, file_sha, load, save
from ir_metrics import ndcg_at_k
from score_query_fusion_ce import digest
from search_two_sided_dense import ARMS, FROZEN, PUBLIC, transform, unit


FIXED=PUBLIC/'native_dense_competition_fixed_ranks_20261203.json.gz'


def predict(work):
    groups=load(work/'groups.private.json.gz')
    lock=json.loads((PUBLIC/'two_sided_dense_windows_lock_20261203.json').read_text(encoding='utf8'))
    assert digest(groups['rows'])==groups['sha256']==lock['supervision_sha256']
    for f in ('query-vectors.npy','group-vectors.npy'):
        assert file_sha(work/f)==lock['inputs_sha256'][f]
    queries=unit(np.load(work/'query-vectors.npy'))
    features=np.load(work/'group-vectors.npy',mmap_mode='r')
    models={}
    for fold in range(3):
        for arm in ARMS[1:]:
            tag=f'fold{fold}-{arm}'
            path=work/'trained'/(tag+'.npz')
            assert file_sha(path)==lock['models'][tag]
            with np.load(path) as a:models[fold,arm]={k:a[k] for k in a.files}
    rows=[]
    for i,r in enumerate(groups['rows']):
        docs=r['group'][:100]
        q=queries[i:i+1]
        doc_vectors=unit(np.asarray(features[i,:100],dtype=np.float32))
        ranks={}
        for arm in ARMS:
            qp=transform(q,models[r['fold'],arm],'query') if arm!='frozen' else q
            dp=transform(doc_vectors,models[r['fold'],arm],'document') if arm.startswith('both') else doc_vectors
            scores=(qp@dp.T)[0]
            ranks[arm]=[docs[k] for k in np.argsort(-scores,kind='stable')]
        rows.append(dict(domain=r['domain'],qid=r['qid'],component=r['component'],fold=r['fold'],ranks=ranks))
    save(FIXED,dict(rows=rows,sha256=digest(rows),model_lock=lock['models'],input_lock=lock['inputs_sha256']))


def grade(root):
    fixed, full=load(FIXED),load(FROZEN)
    assert all(digest(p['rows'])==p['sha256'] for p in (fixed,full))
    actual={(r['domain'],r['qid']):r for r in full['rows']}
    gold=label_bank(fixed['rows'],root/'data/track1_tempo',None,'reteco')
    rows=[]
    for r in fixed['rows']:
        key=r['domain'],r['qid']
        target=gold[key]
        baseline_pool=set(r['ranks']['frozen'])
        other=actual[key]
        assert (other['fold'],other['component'])==(r['fold'],r['component'])
        values={}
        for arm in ARMS:
            head=other['ranks'][arm][:10]
            outsiders=set(head)-baseline_pool
            values[arm]=dict(fixed=ndcg_at_k(r['ranks'][arm],target),full=ndcg_at_k(head,target),
                             outside_slots=len(outsiders),outside_judged=len(outsiders&target))
        rows.append(dict(domain=key[0],qid=key[1],component=r['component'],values=values))
    groups=[np.array([i for i,r in enumerate(rows) if r['domain']==d]) for d in DOMAINS]
    metrics=('fixed','full','outside_slots','outside_judged')
    arrays={arm:np.array([[r['values'][arm][m] for m in metrics] for r in rows]) for arm in ARMS}
    macro={a:dict(zip(metrics,np.mean([x[g].mean(0) for g in groups],0).tolist())) for a,x in arrays.items()}
    effects={}
    for arm in ARMS[1:]:
        fixed_change,full_change=(arrays[arm][:,:2]-arrays['frozen'][:,:2]).T
        scope_change=full_change-fixed_change
        deltas=np.column_stack((fixed_change,scope_change,full_change))
        np.testing.assert_allclose(deltas[:,:2].sum(1),deltas[:,2],rtol=0,atol=1e-14)
        effects[arm]=paired_intervals(rows,groups,deltas,DOMAINS,('fixed_change','scope_change','full_change'),
                                      [r['component'] for r in rows])
    save(PUBLIC/'native_dense_competition_scope_20261203.json.gz',dict(rows=rows,macro=macro,effects=effects,
         fixed_sha256=fixed['sha256'],full_sha256=full['sha256']))
    print('Fixed versus full corpus',macro)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('predict','grade'))
    cli.add_argument('--root',type=Path,default=Path('D:/RETECO'))
    a=cli.parse_args()
    with threadpool_limits(limits=4):
        if a.stage=='predict':predict(a.root/'experiments/two-sided-dense-20261203')
        else:grade(a.root)
