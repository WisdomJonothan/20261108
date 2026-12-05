"""Evaluate fixed-norm context interventions on native and independent evidence retrieval."""
import argparse
import json
from pathlib import Path

import numpy as np

from analyze_bright_boundary_transfer import paired_intervals
from check_head_release import label_bank
from conditional_residual_retrieval import DOMAINS,file_sha,load,save
from evaluate_bright_full_pipeline import components
from grade_contextual_evidence import PUBLIC
from grade_freshstack_godot import load_nugget_judgments
from ir_metrics import ndcg_at_k
from score_query_fusion_ce import digest


def grade(root,dataset):
    packet=load(PUBLIC/f'{dataset}_order_stable_context_rankings_20261203.json.gz')
    rows=packet['rows']
    assert digest(rows)==packet['sha256']
    arms=tuple(rows[0]['ranks'])
    data=[];official={}
    if dataset=='native':
        gold=label_bank(rows,root/'data/track1_tempo',None,'reteco')
        for r in rows:
            relevance=gold[r['domain'],r['qid']]
            data.append(dict(domain=r['domain'],qid=r['qid'],component=r['component'],
                             scores={arm:[ndcg_at_k(r['ranks'][arm],relevance)] for arm in arms}))
        measures=('ndcg10',)
        domains=DOMAINS
        labels=[r['component'] for r in data]
    else:
        from freshstack.retrieval.evaluation import EvaluateRetrieval
        import freshstack.retrieval.evaluation as upstream
        import pyndeval
        work=root/'experiments/freshstack-godot-20261203'
        fp=load(PUBLIC/'freshstack_godot_fp16_rankings_20261203.json.gz')
        lock=json.loads((work/'lock.json').read_text(encoding='utf8'))
        provenance=json.loads((PUBLIC/'freshstack_godot_evaluator_20261203.json').read_text(encoding='utf8'))
        assert provenance['commit']=='a1c8c45bb8e6b0d5ec2b61852977b67207f0c9d4'
        module=Path(upstream.__file__).resolve().parents[2]
        assert all(file_sha(module/name)==digest_value for name,digest_value in provenance['official_files'].items())
        assert digest(fp['rows'])==fp['sha256']
        assert all(r['qid']==o['qid'] and r['ranks']['baseline']==o['ranks']['tuned/fusion']
                   for r,o in zip(rows,fp['rows'],strict=True))
        nrels,mapping,gold=load_nugget_judgments(work/'raw/queries.parquet',lock['source']['queries']['archive_sha256'])
        measures=('alpha_ndcg10','coverage20','recall50','ndcg10','complete10')
        evaluator=EvaluateRetrieval(k_values=[10,20,50])
        refs=[pyndeval.SubtopicQrel(q,n,d,v) for q in sorted(gold) for n in mapping[q] for d,v in nrels[n].items()]
        metric=pyndeval.RelevanceEvaluator(refs,measures=['alpha-nDCG@10'])
        eligible=[r for r in rows if r['qid'] in mapping]
        for arm in arms:
            runs={r['qid']:{d:float(100-i) for i,d in enumerate(r['ranks'][arm])} for r in eligible}
            official[arm]=evaluator.evaluate(nrels,mapping,gold,runs)
        for r in eligible:
            q=r['qid'];positive={d for d,v in gold[q].items() if v>0}
            needs=[{d for d,v in nrels[n].items() if v>0} for n in mapping[q]]
            scores={}
            for arm in arms:
                rank=r['ranks'][arm]
                alpha=metric.evaluate([pyndeval.ScoredDoc(q,d,100-i) for i,d in enumerate(rank[:10])])
                cover=lambda k:sum(bool(set(rank[:k])&x) for x in needs)/len(needs)
                scores[arm]=[alpha[q].get('alpha-nDCG@10',0.),cover(20),
                             len(positive&set(rank[:50]))/len(positive) if positive else 0.,
                             ndcg_at_k(rank,positive),float(cover(10)==1.)]
            data.append(dict(domain='godot',qid=q,corpus_sha256=lock['corpus_sha256'],positive_ids=sorted(positive),scores=scores))
        domains=('godot',)
        labels=components(data)
    groups=[np.array([i for i,r in enumerate(data) if r['domain']==d]) for d in domains]
    by_arm={a:np.array([r['scores'][a] for r in data]) for a in arms}
    metrics={a:dict(zip(measures,np.mean([x[g].mean(0) for g in groups],0).tolist())) for a,x in by_arm.items()}
    pairs=[('stable',a) for a in ('norm_matched','true','none','baseline')]
    values=np.column_stack([by_arm[a]-by_arm[b] for a,b in pairs])
    names=[f'{a}_minus_{b}/{m}' for a,b in pairs for m in measures]
    contrasts=paired_intervals(data,groups,values,domains,names,labels)
    secondary_pairs=[('true','donor'),('true','none'),('none','baseline')]
    secondary_values=np.column_stack([by_arm[a]-by_arm[b] for a,b in secondary_pairs])
    secondary_names=[f'{a}_minus_{b}/{m}' for a,b in secondary_pairs for m in measures]
    secondary=paired_intervals(data,groups,secondary_values,domains,secondary_names,labels)
    if official:
        for arm,(alpha,coverage,recall) in official.items():
            expected=[alpha['alpha-nDCG@10'],coverage['Coverage@20'],recall['Recall@50']]
            assert all(abs(metrics[arm][m]-x)<.000056 for m,x in zip(measures[:3],expected,strict=True))
    result=dict(metrics=metrics,contrasts=contrasts,secondary_context_contrasts=secondary,
                rank_sha256=packet['sha256'],official=official,
                rows=[{k:v for k,v in r.items() if k not in ('positive_ids','corpus_sha256')} for r in data],
                mean_context_agreement_coordinates=float(np.mean([r['agreement_coordinates'] for r in rows])),
                matched_order_changed=sum(r['stable_and_matched_changed'] for r in rows))
    save(PUBLIC/f'{dataset}_order_stable_context_results_20261203.json.gz',result)
    print('Order-stable context',dataset,metrics,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('dataset',choices=('native','godot'))
    cli.add_argument('--root',type=Path,default=Path('D:/RETECO'))
    a=cli.parse_args();grade(a.root,a.dataset)
