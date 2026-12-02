"""Freeze the native MaxSim and centroid rankings before train-side evaluation."""
import argparse
import json
from pathlib import Path

import numpy as np

from analyze_bright_boundary_transfer import paired_intervals
from conditional_residual_retrieval import DOMAINS, file_sha, load, save
from coverage_cf_bound import ndcg10, read_qrels
from score_query_fusion_ce import digest


def z(values):
    x=np.asarray(values,dtype=float)
    assert x.shape==(100,) and np.isfinite(x).all()
    return (x-x.mean())/x.std() if x.std()>1e-12 else x*0


def freeze(public,root,lock):
    domains={d:public/f'native_token_match_{d}_scores_20261203.json.gz' for d in DOMAINS}
    folds={f:public/f'native_crossfit_fold{f}_rankings_20261203.json.gz' for f in range(3)}
    if not all(p.exists() for p in (*domains.values(),*folds.values())):
        raise SystemExit('Waiting for all thirteen token banks and all three fitted fold rankings.')
    token,provenance={},{}
    for d,p in domains.items():
        b=load(p)
        assert b['sha256']==digest(b['rows']) and b['input_sha256']==lock['input_sha256']
        assert b['model_sha256']==lock['model_sha256']['model.safetensors'] and b['source_sha256']==lock['source_corpora'][d]
        assert len(b['rows'])==lock['populations'][d]['queries'] and b['doc_cost']['inputs']==lock['populations'][d]['unique_documents']
        token.update({(d,r['qid']):r for r in b['rows']})
        provenance[d]={k:v for k,v in b.items() if k!='rows'}
    rows=[]
    lineage={}
    for f,p in folds.items():
        fold=load(p)
        assert fold['sha256']==digest(fold['rows']) and fold['assignment_sha256']==lock['assignment_sha256']
        src=load(root/f'experiments/native-crossfit-20261203/fold{f}/held-retrieval.json.gz')
        ce=load(public/f'native_crossfit_fold{f}_tuned_scores_20261203.json.gz')
        assert digest(src['rows'])==src['sha256']==fold['raw_retrieval_sha256']
        assert digest(ce['rows'])==ce['row_sha256']==fold['score_hashes']['tuned']
        lineage[str(f)]=dict(fold_rank_sha256=file_sha(p),ce_row_sha256=ce['row_sha256'])
        for old,s,b in zip(fold['rows'],src['rows'],ce['rows'],strict=True):
            d,q=old['domain'],old['qid']
            t=token[d,q]
            assert (d,q)==(s['domain'],s['qid'])==(b['domain'],b['qid'])==(t['domain'],t['qid'])
            docs=old['dense']
            assert old['fold']==f and docs==s['docs']==b['docs']==t['docs'] and len(set(docs))==len(docs)==100
            dense,e,m,c=z(s['dense']),z([v['score'] for v in b['documents']]),z(t['maxsim']),z(t['centroid'])
            arms=dict(baseline=dense+e,maxsim_augmented=dense+(e+m)/2,centroid_augmented=dense+(e+c)/2,
                      dense_maxsim=dense+m,dense_centroid=dense+c)
            ranks={k:[docs[i] for i in np.argsort(-v,kind='stable')] for k,v in arms.items()}
            assert ranks['baseline']==old['ranks']['tuned/fusion']
            rows.append(dict(domain=d,qid=q,fold=f,ranks=ranks))
    assert len(rows)==len(token)==1211 and {(r['domain'],r['qid']) for r in rows}==token.keys()
    save(public/'native_token_match_rankings_20261203.json.gz',dict(rows=rows,sha256=digest(rows),
         assignment_sha256=lock['assignment_sha256'],input_sha256=lock['input_sha256'],token_banks=provenance,folds=lineage))


def grade(public,root,lock):
    path=public/'native_token_match_rankings_20261203.json.gz'
    if not path.exists():
        raise SystemExit('Waiting for the complete frozen rank bank; qrels remain closed.')
    b=load(path)
    assert b['sha256']==digest(b['rows']) and b['input_sha256']==lock['input_sha256']
    plan=json.loads((public/'native_crossfit_assignment_20261203.json').read_text())
    assert digest(plan['rows'])==plan['sha256']==b['assignment_sha256']
    assign={(r['domain'],r['qid']):r for r in plan['rows']}
    assert len(b['rows'])==len(assign)==1211 and {(r['domain'],r['qid']) for r in b['rows']}==assign.keys()
    for r in b['rows']:
        assert r['fold']==assign[r['domain'],r['qid']]['fold']
        assert all(len(v)==len(set(v))==100 and set(v)==set(r['ranks']['baseline']) for v in r['ranks'].values())
    gold={}
    for d in DOMAINS:
        src=root/'data/track1_tempo'/d/'qrels_train.txt'
        assert file_sha(src)==plan['sources'][d]['qrels_train.txt']
        gold[d]=read_qrels(src)
    inv=load(public/'native_minimum_evidence_inventory_20261203.json.gz')
    assert digest(inv['rows'])==inv['rows_sha256'] and inv['assignment_sha256']==plan['sha256']
    multi={(r['domain'],r['qid']):[set(s) for s in r['steps']] for r in inv['rows'] if r['corpus']['minimum']>=2}
    rows=[]
    for r in b['rows']:
        d,q=r['domain'],r['qid']
        positive=gold[d][q]
        item=dict(domain=d,qid=q,component=assign[d,q]['component'],arms={})
        for arm,rank in r['ranks'].items():
            head=set(rank[:10]);h=len(positive&head)
            score=ndcg10(rank,positive)
            order_ceiling=sum(1/np.log2(i+2) for i in range(h))/sum(1/np.log2(i+2) for i in range(min(10,len(positive))))
            item['arms'][arm]=dict(ndcg=score,hits=h,ceiling=order_ceiling,order_residual=score-order_ceiling,
                 complete=int(all(head&s for s in multi[d,q])) if (d,q) in multi else None)
        rows.append(item)
    def interval(subset,values,names):
        domains=[d for d in DOMAINS if any(r['domain']==d for r in subset)]
        groups=[np.array([i for i,r in enumerate(subset) if r['domain']==d]) for d in domains]
        return paired_intervals(subset,groups,values,domains,names,[r['component'] for r in subset])
    summaries={}
    for other in ('baseline','centroid_augmented'):
        measures=['ndcg','hits','ceiling','order_residual']
        delta=lambda r,k:r['arms']['maxsim_augmented'][k]-r['arms'][other][k]
        values=np.array([[delta(r,k) for k in measures] for r in rows])
        assert np.allclose(values[:,0],values[:,2]+values[:,3],atol=1e-12)
        subset=[r for r in rows if (r['domain'],r['qid']) in multi]
        assert len(subset)==584
        summaries[other]=dict(overall=interval(rows,values,measures),
                  multiple_document_completion=interval(subset,np.array([[delta(r,'complete')] for r in subset]),['complete']))
    primary=summaries['baseline']['overall']['estimates']['ndcg']
    matched=summaries['centroid_augmented']['overall']['estimates']['ndcg']
    absolute={arm:float(np.mean([np.mean([r['arms'][arm]['ndcg'] for r in rows if r['domain']==d])
                                for d in DOMAINS])) for arm in rows[0]['arms']}
    passed=bool(primary['point']>=.01 and primary['paired_query_ci95'][0]>0
                and min(primary['leave_one_collection_out'].values())>0 and matched['point']>0)
    save(public/'native_token_match_results_20261203.json.gz',dict(rows=rows,domain_macro=absolute,
         matched_effects=summaries,advance_to_independent_transfer=passed,rank_sha256=b['sha256']))
    print('Native token matching',absolute,'advance',passed)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('freeze','grade'))
    cli.add_argument('--root',type=Path,default=Path('D:/RETECO'))
    cli.add_argument('--public',type=Path,default=Path(__file__).resolve().parents[1]/'results/analysis')
    a=cli.parse_args()
    lock=json.loads((a.public/'native_token_match_lock_20261203.json').read_text())
    (freeze if a.stage=='freeze' else grade)(a.public,a.root,lock)
