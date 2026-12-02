"""Evaluate the complete frozen CRUX transfer with ndeval and matched coverage controls."""
import argparse
from collections import defaultdict
import json
from math import ceil
from pathlib import Path

import numpy as np

from analyze_bright_boundary_transfer import paired_intervals
from conditional_residual_retrieval import file_sha, load, save
from coveragebench_crux import BENCH, TASKS, download
from evaluate_bright_full_pipeline import components, ndcg
from measure_evidence_choice import record, summarize
from score_query_fusion_ce import digest


def verify(public, work):
    prefix='coveragebench_crux_'
    art=lambda s,e: public/f'{prefix}{s}_20261203.{e}'
    names={'rankings':'json.gz','zero_scores':'json.gz','tuned_scores':'json.gz',
           'zero_clock':'json','tuned_clock':'json','lock':'json','retrieval':'json.gz'}
    if not all(art(s,e).is_file() for s,e in names.items()):
        raise SystemExit('Waiting for the complete 150-topic prediction and cost packet.')
    ranked=load(art('rankings','json.gz'))
    lock=json.loads(art('lock','json').read_text())
    assert json.loads((work/'lock.json').read_text())==lock
    retrieved=load(art('retrieval','json.gz'))
    assert retrieved['sha256']==digest(retrieved['rows'])==ranked['retrieval_sha256']
    assert ranked['sha256']==digest(ranked['rows']) and len(ranked['rows'])==150
    assert [r['qid'] for r in ranked['rows']]==list(lock['query_text_hashes'])
    topics=defaultdict(dict)
    for row,src in zip(ranked['rows'],retrieved['rows'],strict=True):
        assert row['qid']==src['qid'] and row['dense']==src['docs'] and len(set(row['dense']))==100
        assert set(row['ranks'])=={'zero/ce','zero/fusion','tuned/ce','tuned/fusion'}
        assert all(len(v)==100 and set(v)==set(row['dense']) for v in row['ranks'].values())
        topics[src['domain']][row['qid']]={'dense':row['dense'],**row['ranks']}
    costs={}
    for arm in ('zero','tuned'):
        path=art(arm+'_scores','json.gz')
        assert ranked['score_sha256'][arm]==file_sha(path)
        bank=load(path)
        assert bank['model_sha256']==lock[arm+'_sha256'] and bank['row_sha256']==digest(bank['rows'])
        assert bank['input_sha256']==lock['input_sha256'] and bank['new_cost']['gpu']
        clock=json.loads(art(arm+'_clock','json').read_text())
        assert clock['exit_code']==0
        values=[]
        for r,s in zip(bank['rows'],retrieved['rows'],strict=True):
            assert r['qid']==s['qid'] and r['docs']==s['docs']
            windows=sum(d['model_inputs'] for d in r['documents'])
            values.append(dict(qid=r['qid'],domain=s['domain'],pairs=len(r['docs']),windows=windows,
                               forward_batches=ceil(windows/32),llm_calls=0,prompt_tokens=0,
                               input_tokens=sum(d['input_tokens'] for d in r['documents']),
                               padded_tokens=sum(d['shared_batch_padded_tokens'] for d in r['documents']),
                               forward_seconds=r['new_scoring_seconds']))
        for name,source in [('windows','model_inputs'),('forward_batches','forward_batches'),
                            ('input_tokens','input_tokens'),('padded_tokens','padded_tokens')]:
            assert sum(r[name] for r in values)==bank['new_cost'][source]
        costs[arm]=dict(process=clock,scoring=bank['new_cost'],per_query=values,
                single_gpu_process_hours_per_1000=clock['wall_seconds']/len(values)*1000/3600,
                throughput_queries_per_second=len(values)/clock['wall_seconds'])
    assert all(len(topics[d])==task[2] for d,task in TASKS.items())
    return topics,ranked['sha256'],costs


def analyze(qrels_path,topics,domain,catalog_path=None):
    import pyndeval
    relations=defaultdict(lambda:defaultdict(dict))
    for line in qrels_path.read_text(encoding='utf8').splitlines():
        q,s,d,grade=line.split()
        assert q in topics,(domain,q)
        val=int(grade)
        existing=relations[q][s].get(d)
        assert existing is None or existing==val,(q,s,d)
        relations[q][s][d]=val
    assert set(topics)==relations.keys()
    qids=list(topics)
    steps={q:[{d for d,v in docs.items() if v>0} for docs in relations[q].values()] for q in qids}
    catalog={}
    if catalog_path:
        for line in catalog_path.read_text(encoding='utf8').splitlines():
            entry=json.loads(line)
            if entry['id'] in topics:
                assert entry['id'] not in catalog
                catalog[entry['id']]=len(entry['subquestions'])
        assert catalog.keys()==topics.keys()
        for q in qids:
            assert all(1<=int(s)<=catalog[q] for s in relations[q])
    positive={q:set.union(*steps[q]) for q in qids}
    assert all(positive.values())
    binary=[pyndeval.SubtopicQrel(q,s,d,int(grade>0)) for q in qids for s,docs in relations[q].items()
            for d,grade in docs.items()]
    evaluator=pyndeval.RelevanceEvaluator(binary,measures=['alpha-nDCG@20','strec@20'])
    clusters=components([dict(corpus_sha256='crux-shared',positive_ids=positive[q]) for q in qids])
    arms=list(topics[qids[0]])
    measures=('alpha_ndcg20','subtopic_recall20','binary_ndcg10')
    values={arm:[] for arm in arms}
    mechanism,full_catalog=[],[]
    for i,q in enumerate(qids):
        for arm in arms:
            rank=topics[q][arm]
            x=evaluator.evaluate([pyndeval.ScoredDoc(q,d,float(100-j)) for j,d in enumerate(rank[:20])])[q]
            values[arm].append([x['alpha-nDCG@20'],x['strec@20'],ndcg(rank,positive[q])])
        arms_for_choice={a:topics[q][a] for a in ('zero/fusion','tuned/fusion')}
        mechanism.append(record(domain,q,int(clusters[i]),arms_for_choice,positive[q],steps[q],True))
        if catalog:
            all_steps=steps[q]+[set() for _ in range(catalog[q]-len(steps[q]))]
            full_catalog.append(record(domain,q,int(clusters[i]),arms_for_choice,positive[q],all_steps,True))
    delta=np.asarray(values['tuned/fusion'])-np.asarray(values['zero/fusion'])
    inference=paired_intervals(mechanism,[np.arange(len(qids))],delta,[domain],measures,clusters)
    if len(set(clusters))==1:
        for entry in inference['estimates'].values():
            entry['shared_support_ci95']=None
    arm_names=('zero/fusion','tuned/fusion')
    within=np.array([[r['arms'][a]['within_breadth_selection'] for a in arm_names] for r in mechanism])
    absolute_residual=paired_intervals(mechanism,[np.arange(len(qids))],within,[domain],arm_names,clusters)
    if len(set(clusters))==1:
        for entry in absolute_residual['estimates'].values():
            entry['shared_support_ci95']=None
    result=dict(qids=qids,measures=measures,per_query=values,means={a:dict(zip(measures,np.mean(v,axis=0).tolist(),strict=True))
                for a,v in values.items()},paired=inference,component_sizes=np.bincount(clusters).tolist(),
                within_breadth_by_arm=absolute_residual, evidence_choice=dict(all=summarize(mechanism,True),
                    multiple=summarize([r for r in mechanism if r['multiple']],True),per_query=mechanism))
    if full_catalog:
        result['catalog_sensitivity']=dict(annotated_subquestions=sum(catalog.values()),
                judged_subquestions=sum(len(v) for v in steps.values()),
                topics_with_unjudged_subquestions=sum(r['empty_steps']>0 for r in full_catalog),
                all=summarize(full_catalog,True),multiple=summarize([r for r in full_catalog if r['multiple']],True),
                per_query=full_catalog)
    return result


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--work',type=Path,default=Path('D:/RETECO/experiments/coveragebench-crux-20261203'))
    cli.add_argument('--public',type=Path,default=Path(__file__).resolve().parents[1]/'results/analysis')
    a=cli.parse_args()
    topics,rank_sha,costs=verify(a.public,a.work)
    names={d:'qrels/crux_'+d+'.qrels' for d in TASKS}
    catalogs={'duc04':'nuggets/duc04.jsonl','multinews':'nuggets/multinews.jsonl.'}
    sources=download(a.work,BENCH,[*names.values(),*catalogs.values()])
    reports={d:analyze(a.work/'raw'/path,topics[d],d,a.work/'raw'/catalogs[d].rstrip('.')) for d,path in names.items()}
    result=dict(scope='Independent CoverageBench, fixed released Qwen3 candidates, new matched RETECO reranking',
                rank_sha256=rank_sha,sources=sources,reports=reports,measured_reranker_cost=costs)
    save(a.public/'coveragebench_crux_results_20261203.json.gz',result)
    for domain,r in reports.items():
        print(domain,r['means']['dense'],r['paired']['estimates']['alpha_ndcg20'])


if __name__=='__main__':
    main()
