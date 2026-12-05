"""Evaluate locked text-paragraph retrieval under QASPER's published reference annotations."""
import argparse
from collections import Counter, defaultdict

import numpy as np

from conditional_residual_retrieval import DOMAINS,load,save
from ir_metrics import ndcg_at_k
from prepare_qasper_paragraph_transfer import paragraphs_id, read_release, PUBLIC, WORK
from score_query_fusion_ce import digest
from search_dense_residual_switches import INTERACTION_CELLS
from search_qasper_paragraph_transfer import GLOBAL_RANKS,MARGIN_ARMS,MARGIN_RANKS,RANKS,SAMPLED_RANKS


def report(rows,cells,contrasts):
    if not rows:
        return dict(questions=0)
    values={c:np.array([r['metrics'][c] for r in rows]) for c in cells}
    names=('best_reference_ndcg10','any_reference_complete10')
    data=np.column_stack([values[a]-values[b] for a,b in contrasts])
    labels,groups=np.unique([r['paper'] for r in rows],return_inverse=True)
    sizes=np.bincount(groups)
    sums=np.zeros((len(labels),data.shape[1]));np.add.at(sums,groups,data)
    rng=np.random.default_rng(20261203)
    stats=[]
    for _ in range(100):
        indices=rng.integers(0,len(labels),(100,len(labels)))
        stats.append(sums[indices].sum(1)/sizes[indices].sum(1)[:,None])
    draws=np.concatenate(stats)
    delta=data.mean(0)
    radius=np.quantile(np.max(np.abs(np.divide(draws-delta,draws.std(0),out=np.zeros_like(draws),
                                               where=draws.std(0)>0)),axis=1),.95)*draws.std(0)
    effects={}
    for i,(a,b) in enumerate(contrasts):
        effects[a+'_minus_'+b]={}
        for j,metric in enumerate(names):
            col=i*2+j
            effects[a+'_minus_'+b][metric]=dict(point=float(delta[col]),paper_ci95=np.quantile(draws[:,col],[.025,.975]).tolist(),
                 simultaneous_paper_ci95=[float(delta[col]-radius[col]),float(delta[col]+radius[col])])
    return dict(questions=len(rows),papers=len(labels),mean={c:dict(zip(names,v.mean(0).tolist())) for c,v in values.items()},
                per_checkpoint={f:{c:np.mean([r['by_fold'][f][c] for r in rows],0).tolist() for c in cells}
                                for f in rows[0]['by_fold']},contrasts=effects)


def grade(work,competition=False,boundary=False,all_papers=False):
    if boundary:
        path=GLOBAL_RANKS if all_papers else MARGIN_RANKS
        cells=MARGIN_ARMS
        contrasts=[('query_dynamic_boundary',a) for a in ('query_fixed_boundary','query_weighted','00')]
        folds=DOMAINS
    else:
        path=SAMPLED_RANKS if competition else RANKS
        cells=('00','query_unweighted','query_weighted') if competition else INTERACTION_CELLS
        contrasts=([('query_weighted','00'),('query_weighted','query_unweighted')] if competition else
                   [('additive_full','11'),('additive_full','00'),('additive_full','01'),('additive_half','joint_half')])
        folds=range(3)
    p=load(path)
    assert len(p['rows'])==1451*len(folds) and digest(p['rows'])==p['sha256']
    inputs=load(work/'legal-inputs.private.json.gz')
    assert digest(inputs['corpus'])==p['corpus_sha256'] and digest(inputs['topics'])==p['query_sha256']
    available=defaultdict(set)
    for r in inputs['corpus']:available[r['paper']].add(r['doc'])
    if all_papers:
        global_pool=set().union(*available.values())
        assert p['global_document_count']==len(global_pool)
    predicted=defaultdict(dict)
    for r in p['rows']:
        assert r['fold'] not in predicted[r['paper'],r['qid']] and set(r['ranks'])==set(cells)
        legal=global_pool if all_papers else available[r['paper']]
        for rank in r['ranks'].values():
            assert len(set(rank))==len(rank)==min(10,len(legal)) and set(rank)<=legal
        predicted[r['paper'],r['qid']][r['fold']]=r['ranks']
    rows=[];categories=Counter()
    for paper,record in read_release(work).items():
        for q in record['qas']:
            qid=q['question_id'];fits=predicted[paper,qid]
            assert set(fits)==set(folds)
            refs=[];float_only=False;all_unanswerable=True
            for annotation in q['answers']:
                answer=annotation['answer']
                if answer['unanswerable']:
                    continue
                all_unanswerable=False
                evidence=[s for s in answer['evidence'] if s.strip()]
                text={paragraphs_id(s) for s in evidence if 'FLOAT SELECTED' not in s}
                if text:
                    refs.append(text)
                elif evidence:
                    float_only=True
            if not refs:
                key='all_unanswerable' if all_unanswerable and q['answers'] else 'figure_only' if float_only else 'no_text_reference'
                categories[key]+=1
                continue
            categories['has_text_reference']+=1
            by_fold={}
            for f,rankings in fits.items():
                by_fold[f]={c:[max(ndcg_at_k(rank,t) for t in refs),float(any(t<=set(rank) for t in refs))]
                            for c,rank in rankings.items()}
            metrics={c:np.mean([by_fold[f][c] for f in fits],0).tolist() for c in cells}
            record=dict(paper=paper,qid=qid,metrics=metrics,by_fold=by_fold,multi=all(len(t)>=2 for t in refs),
                             any_unmatched=any(t-available[paper] for t in refs),all_references_unreachable=all(t-available[paper] for t in refs),
                             references=len(refs))
            if all_papers:
                union=set().union(*refs)
                record['head_counts']={c:np.mean([
                    [len(set(f[c])&available[paper]),len(set(f[c])&union)] for f in fits.values()
                ],axis=0).tolist() for c in cells}
            rows.append(record)
    assert sum(categories.values())==1451
    reports={'all_text':report(rows,cells,contrasts),'multi':report([r for r in rows if r['multi']],cells,contrasts),
             'any_unmatched':report([r for r in rows if r['any_unmatched']],cells,contrasts)}
    result=dict(rows=rows,reports=reports,question_categories=categories,prediction_sha256=p['sha256'])
    if all_papers:
        previous=load(MARGIN_RANKS.with_name(MARGIN_RANKS.name.replace('_ranks_','_results_')))
        local={(r['paper'],r['qid']):r for r in previous['rows']}
        differences=[]
        for r in rows:
            old=local[r['paper'],r['qid']]
            delta={c:(np.array(r['metrics'][c])-old['metrics'][c]).tolist() for c in cells}
            by_fold={f:{c:(np.array(vals[c])-old['by_fold'][str(f)][c]).tolist() for c in cells}
                     for f,vals in r['by_fold'].items()}
            differences.append(dict(paper=r['paper'],metrics=delta,by_fold=by_fold))
        result['global_minus_local']=report(differences,cells,contrasts)
        result['mean_head_counts']={c:np.mean([r['head_counts'][c] for r in rows],axis=0).tolist() for c in cells}
    save(path.with_name(path.name.replace('_ranks_','_results_')),result)
    print('Independent QASPER',categories,reports['all_text']['mean'],flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    from pathlib import Path
    cli.add_argument('--work',type=Path,default=WORK)
    mode=cli.add_mutually_exclusive_group()
    mode.add_argument('--corpus-competition',action='store_true')
    mode.add_argument('--boundary',action='store_true')
    mode.add_argument('--all-papers',action='store_true')
    args=cli.parse_args();grade(args.work,args.corpus_competition,args.boundary or args.all_papers,args.all_papers)
