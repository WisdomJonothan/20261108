"""Account for differences between four already released dev runs at the official cutoff."""
import argparse
from math import log2
from pathlib import Path

import numpy as np

from analyze_bright_boundary_transfer import paired_intervals
from conditional_residual_retrieval import DOMAINS, file_sha, save
from coverage_cf_bound import ndcg10, read_qrels
from evaluate_bright_full_pipeline import components
from lib_reteco import read_trec_run


def attribution(before,after,positive):
    discount=[1/log2(i+2) for i in range(10)]
    idcg=sum(discount[:min(10,len(positive))])
    assert idcg>0 and len(set(before))==len(set(after))==10
    old={d:w/idcg for d,w in zip(before,discount,strict=True) if d in positive}
    new={d:w/idcg for d,w in zip(after,discount,strict=True) if d in positive}
    enters=sum(new[d] for d in new.keys()-old.keys())
    exits=-sum(old[d] for d in old.keys()-new.keys())
    shared=sum(new[d]-old[d] for d in old.keys()&new.keys())
    change=ndcg10(after,positive)-ndcg10(before,positive)
    count=(sum(discount[:len(new)])-sum(discount[:len(old)]))/idcg
    assert abs(enters+exits+shared-change)<1e-12
    return dict(total=change,admitted=enters,removed=exits,survivor_reordering=shared,
                net_membership=enters+exits,ideal_order_count_component=count,
                within_head_order_component=change-count,positive_count_change=len(new)-len(old))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path('D:/RETECO'))
    parser.add_argument('--repo',type=Path,default=Path(__file__).resolve().parents[1])
    a=parser.parse_args()
    patterns=dict(dense='dense_mxbai_{}_dev.trec',zero='sub_zs11_{}_dev.trec',
                  paper='sub_sft_e2bc_{}_dev_head10.trec',maintained='maintained_consensus_dev/{}.trec')
    contrasts=[('dense','zero'),('zero','paper'),('paper','maintained')]
    rows,clusters,hashes=[],[],{}
    for domain in DOMAINS:
        src=a.root/f'data/track1_tempo/{domain}/qrels_dev.txt'
        gold=read_qrels(src)
        keys=set(gold)
        systems={}
        hashes[domain]=dict(qrels=file_sha(src))
        for arm,pattern in patterns.items():
            path=a.repo/'runs'/pattern.format(domain)
            run=read_trec_run(path)
            assert run.keys()==keys
            systems[arm]={q:[d for _,_,d in ranked[:10]] for q,ranked in run.items()}
            assert all(len(set(rank))==len(rank)==10 for rank in systems[arm].values())
            hashes[domain][arm]=file_sha(path)
        for q,positive in sorted(gold.items()):
            ranked={arm:v[q] for arm,v in systems.items()}
            rows.append(dict(domain=domain,qid=q,scores={arm:ndcg10(v,positive) for arm,v in ranked.items()},
                             effects={f'{left}_to_{right}':attribution(ranked[left],ranked[right],positive)
                                      for left,right in contrasts}))
            family=q.rsplit('_',1)[0]
            clusters.append(dict(corpus_sha256=domain,positive_ids=['family:'+family]+['doc:'+d for d in positive]))
    assert len(rows)==519
    groups=[np.array([i for i,r in enumerate(rows) if r['domain']==d]) for d in DOMAINS]
    labels=components(clusters)
    absolute={arm:float(np.mean([np.mean([rows[i]['scores'][arm] for i in ix]) for ix in groups])) for arm in patterns}
    expected={'dense':.2943,'zero':.3249,'paper':.3581,'maintained':.40674178096988606}
    for arm,score in expected.items():
        assert abs(absolute[arm]-score)<(1e-12 if arm=='maintained' else .00005),(arm,absolute[arm])
    reports={}
    for name in rows[0]['effects']:
        names=list(rows[0]['effects'][name])
        vals=np.array([[r['effects'][name][k] for k in names] for r in rows])
        inferred=paired_intervals(rows,groups,vals,DOMAINS,names,labels)
        by_domain={d:dict(zip(names,vals[g].mean(axis=0).tolist(),strict=True)) for d,g in zip(DOMAINS,groups,strict=True)}
        reports[name]=dict(inference=inferred,per_domain=by_domain,
                           wins=int((vals[:,0]>1e-12).sum()),losses=int((vals[:,0]<-1e-12).sum()),
                           ties=int((abs(vals[:,0])<=1e-12).sum()))
    dest=a.repo/'results/analysis/released_dev_score_attribution_20261203.json.gz'
    save(dest,dict(scope='Historical score accounting on official dev after repeated system development',
                   domain_macro=absolute,sources=hashes,contrasts=reports,per_query=rows))
    print(absolute,{k:round(v['inference']['estimates']['total']['point'],6) for k,v in reports.items()})


if __name__=='__main__':
    main()
