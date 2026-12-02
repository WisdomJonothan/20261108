"""Grade the three locked ranking policies on their registered native or external endpoints."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from analyze_bright_boundary_transfer import paired_intervals
from conditional_residual_retrieval import DOMAINS, file_sha, load, save
from coverage_cf_bound import ndcg10, read_qrels
from evaluate_bright_full_pipeline import components
from score_query_fusion_ce import digest


def load_native(public,root):
    completed=load(public/'native_crossfit_results_20261203.json.gz')
    assert completed['queries']==1211
    inventory=load(public/'native_minimum_evidence_inventory_20261203.json.gz')
    assert digest(inventory['rows'])==inventory['rows_sha256']
    steps={(r['domain'],r['qid']):[set(a) for a in r['steps']] for r in inventory['rows']}
    labels={}
    for d in DOMAINS:
        path=root/f'data/track1_tempo/{d}/qrels_train.txt'
        assert file_sha(path)==inventory['source_sha256'][d][path.name]
        labels.update({(d,q):v for q,v in read_qrels(path).items()})
    design={(r['domain'],r['qid']):r for r in completed['per_query']}
    assert labels.keys()==design.keys()
    return {k:(gold,steps.get(k),design[k]['component'],design[k]['scores']['tuned/fusion'])
            for k,gold in labels.items()}


def load_external(public,root,study):
    if study=='crux':
        report=load(public/'coveragebench_crux_results_20261203.json.gz')
        work=root/'experiments/coveragebench-crux-20261203'
        labels={}
        for domain,r in report['reports'].items():
            path=f'qrels/crux_{domain}.qrels'
            assert file_sha(work/'raw'/path)==report['sources'][path]['sha256']
            records=defaultdict(lambda:defaultdict(set))
            for line in (work/'raw'/path).read_text().splitlines():
                q,s,d,value=line.split()
                if int(value)>0:
                    records[q][s].add(d)
            for q,score in zip(r['qids'],r['per_query']['tuned/fusion'],strict=True):
                steps=list(records[q].values())
                labels[domain,q]=(set.union(*steps),steps,None,score[0])
        return labels
    from grade_freshstack_godot import load_nugget_judgments
    report=load(public/'freshstack_godot_results_20261203.json.gz')
    lock=json.loads((public/'freshstack_godot_lock_20261203.json').read_text())
    source=root/'experiments/freshstack-godot-20261203/raw/queries.parquet'
    nuggets,mapping,rels=load_nugget_judgments(source,lock['source']['queries']['archive_sha256'])
    labels={}
    for q,score in zip(report['eligible_qids'],report['arms']['tuned/fusion']['per_query'],strict=True):
        steps=[{d for d,v in nuggets[s].items() if v>0} for s in mapping[q]]
        labels['Godot4',q]=({d for d,v in rels[q].items() if v>0},steps,None,score[0])
    return labels


def grade(public,root,study):
    path=public/f'agreement_diversification_{study}_rankings_20261203.json.gz'
    original={'crux':'coveragebench_crux','native':'native_crossfit','godot':'freshstack_godot'}[study]
    if not path.is_file() or not (public/f'{original}_results_20261203.json.gz').is_file():
        raise SystemExit('Awaiting frozen policy ranks and complete original grading.')
    bank=load(path)
    assert digest(bank['rows'])==bank['sha256']
    for filename,sha in bank['sources'].items():
        assert file_sha(public/filename)==sha
    by_key={(r['domain'],r['qid']):r for r in bank['rows']}
    assert len(by_key)==len(bank['rows'])
    for r in by_key.values():
        assert r['inverted_unanimous_pairs']['restricted']==0
        base=set(r['ranks']['baseline'])
        assert len(base)==100 and all(len(rank)==100 and set(rank)==base for rank in r['ranks'].values())
    native=study=='native'
    labels=load_native(public,root) if native else load_external(public,root,study)
    assert labels.keys()<=by_key.keys()
    assert len(labels)==len(by_key) or study=='godot'
    cut=10 if study=='godot' else 20
    if not native:
        import pyndeval
        relations=[pyndeval.SubtopicQrel(q,str(i),d,1) for (_,q),(_,steps,_,_) in labels.items()
                   for i,step in enumerate(steps) for d in step]
        alpha=pyndeval.RelevanceEvaluator(relations,measures=[f'alpha-nDCG@{cut}'])
    rows=[]
    for (domain,qid),(gold,steps,component,baseline) in labels.items():
        row=by_key[domain,qid]
        scores={}
        for arm,rank in row['ranks'].items():
            head=set(rank[:10])
            score=ndcg10(rank,gold)
            if not native:
                docs=[pyndeval.ScoredDoc(qid,d,float(100-i)) for i,d in enumerate(rank[:cut])]
                score=alpha.evaluate(docs)[qid].get(f'alpha-nDCG@{cut}',0.)
            scores[arm]=dict(primary=score,positive_count=len(head&gold),
                             coverage=sum(bool(head&s) for s in steps)/len(steps) if steps else None,
                             inverted_pairs=row['inverted_unanimous_pairs'].get(arm,0))
        assert abs(scores['baseline']['primary']-baseline)<1e-10,(domain,qid,scores['baseline']['primary'],baseline)
        rows.append(dict(domain=domain,qid=qid,scores=scores,component=component))
    if not native:
        comp=components([dict(corpus_sha256=study,positive_ids=labels[r['domain'],r['qid']][0]) for r in rows])
        for r,i in zip(rows,comp,strict=True):
            r['component']=int(i)
    reports={}
    populations={'native':rows} if native else {d:[r for r in rows if r['domain']==d] for d in sorted({r['domain'] for r in rows})}
    for name,population in populations.items():
        metrics={}
        for metric in ('primary','positive_count','coverage','inverted_pairs'):
            subset=[r for r in population if r['scores']['baseline'][metric] is not None]
            domains=sorted({r['domain'] for r in subset})
            groups=[np.array([i for i,r in enumerate(subset) if r['domain']==d]) for d in domains]
            arms=('baseline','mmr','restricted')
            vals=np.array([[r['scores'][arm][metric] for arm in arms] for r in subset])
            contrasts=vals[:,2,None]-vals[:,:2]
            inference=paired_intervals(subset,groups,contrasts,domains,('vs_baseline','vs_mmr'),[r['component'] for r in subset])
            if inference['components']==1:
                for e in inference['estimates'].values():
                    e['shared_support_ci95']=None
            metrics[metric]=dict(questions=len(subset),means=dict(zip(arms,np.mean([vals[g].mean(axis=0) for g in groups],axis=0).tolist(),strict=True)),
                                 inference=inference)
        reports[name]=metrics
        print(name,metrics['primary']['means'],metrics['coverage']['means'],flush=True)
    save(public/f'agreement_diversification_{study}_results_20261203.json.gz',
         dict(registered_primary='domain-macro nDCG@10' if native else f'alpha-nDCG@{cut}',
              rank_sha256=bank['sha256'],reports=reports,per_query=rows,incremental_cost=bank['actual_cost']))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('study',choices=('native','crux','godot'))
    cli.add_argument('--root',type=Path,default=Path('D:/RETECO'))
    cli.add_argument('--public',type=Path,default=Path(__file__).resolve().parents[1]/'results/analysis')
    a=cli.parse_args()
    grade(a.public,a.root,a.study)
