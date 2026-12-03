"""Run FreshStack's pinned metrics after all Godot4 predictions and costs are frozen."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from conditional_residual_retrieval import file_sha, load, save
from evaluate_bright_full_pipeline import components, ndcg
from score_query_fusion_ce import digest


def load_nugget_judgments(source, expected_sha):
    import pyarrow.parquet as pq
    from freshstack.datasets.util import nuggets_to_query_qrels

    assert file_sha(source)==expected_sha
    nugget_rels={}
    for item in pq.read_table(source,columns=['nuggets']).column('nuggets').to_pylist():
        for nugget in item:
            rel=nugget_rels.setdefault(str(nugget['_id']),{})
            rel.update(dict.fromkeys(nugget['relevant_corpus_ids'],1))
            rel.update(dict.fromkeys(nugget['non_relevant_corpus_ids'],0))
    mapping,gold=nuggets_to_query_qrels(nugget_rels)
    return nugget_rels,mapping,gold


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--work',type=Path,default=Path('D:/RETECO/experiments/freshstack-godot-20261203'))
    cli.add_argument('--public',type=Path,default=Path(__file__).resolve().parents[1]/'results/analysis')
    cli.add_argument('--fp16',action='store_true',help='Grade the registered GPU precision replication')
    a=cli.parse_args()
    def path(suffix,ext):
        label='fp16_' if a.fp16 and suffix not in ('evaluator','lock') else ''
        return a.public/f'freshstack_godot_{label}{suffix}_20261203.{ext}'
    required={'rankings':'json.gz','retrieval':'json.gz','dense_cost':'json','zero_scores':'json.gz',
              'zero_clock':'json','tuned_scores':'json.gz','tuned_clock':'json'}
    if not all(path(s,e).exists() for s,e in required.items()):
        raise SystemExit('Awaiting all fixed Godot4 predictions and costs; nugget labels remain closed.')
    lock=json.loads(path('lock','json').read_text())
    bank=load(path('rankings','json.gz'))
    retrieval=load(path('retrieval','json.gz'))
    assert bank['sha256']==digest(bank['rows']) and bank['retrieval_sha256']==retrieval['sha256']==digest(retrieval['rows'])
    assert len(bank['rows'])==len(retrieval['rows'])==99 and len(set(r['qid'] for r in bank['rows']))==99
    for row,src in zip(bank['rows'],retrieval['rows'],strict=True):
        assert row['qid']==src['qid'] and row['dense']==src['docs'] and row['qid'] in lock['query_text_hashes']
        assert len(set(row['dense']))==len(row['dense'])==100
        assert set(row['ranks'])=={'zero/ce','tuned/ce','zero/fusion','tuned/fusion'}
        assert all(len(v)==100 and set(v)==set(row['dense']) for v in row['ranks'].values())
    ce_cost={}
    for arm in ('zero','tuned'):
        score_path=path(arm+'_scores','json.gz')
        assert file_sha(score_path)==bank['score_sha256'][arm]
        scores=load(score_path)
        assert scores['model_sha256']==lock[arm+'_sha256'] and scores['row_sha256']==digest(scores['rows'])
        if a.fp16:
            assert scores['new_cost'].get('inference_dtype','float16')=='float16' and scores['new_cost']['gpu']
        else:
            assert scores['new_cost']['inference_dtype']=='float32' and scores['new_cost']['gpu'] is None
        clock=json.loads(path(arm+'_clock','json').read_text())
        assert clock['exit_code']==0
        ce_cost[arm]=dict(actual=scores['new_cost'],process=clock,per_query_neural_seconds={
            r['qid']:r['new_scoring_seconds'] for r in scores['rows']})

    # Gold-dependent imports and source-column access start after all fixed rank checks.
    from freshstack.retrieval.evaluation import EvaluateRetrieval
    import pyndeval
    work=a.work
    provenance=json.loads(path('evaluator','json').read_text())
    assert provenance['commit']=='a1c8c45bb8e6b0d5ec2b61852977b67207f0c9d4'
    import freshstack.retrieval.evaluation as upstream
    official_root=Path(upstream.__file__).resolve().parents[2]
    for filename,sha in provenance['official_files'].items():
        assert file_sha(official_root/filename)==sha
    source=work/'raw/queries.parquet'
    # Match the pinned loader's precedence if a doc occurs in both source lists.
    nugget_rels,mapping,gold=load_nugget_judgments(source,lock['source']['queries']['archive_sha256'])
    assert set(mapping)==set(gold) and set(gold)<=set(lock['query_text_hashes'])
    qids=sorted(gold)
    pyqrels=[pyndeval.SubtopicQrel(q,n,d,y) for q in qids for n in mapping[q] for d,y in nugget_rels[n].items()]
    alpha=pyndeval.RelevanceEvaluator(pyqrels,measures=['alpha-nDCG@10'])
    evaluator=EvaluateRetrieval(k_values=[10,20,50])
    by_id={r['qid']:r for r in bank['rows']}
    reports={}
    measures=('alpha_ndcg10','coverage20','recall50','binary_document_ndcg10','complete10')
    outcomes={}
    for arm in ('dense','zero/ce','tuned/ce','zero/fusion','tuned/fusion'):
        ranked={q:row['dense'] if arm=='dense' else row['ranks'][arm] for q,row in by_id.items()}
        runs={q:{d:float(100-i) for i,d in enumerate(seq)} for q,seq in ranked.items()}
        of_alpha,of_coverage,of_recall=evaluator.evaluate(nugget_rels,mapping,gold,runs)
        per_query=[]
        for q in qids:
            seq=ranked[q]
            result=alpha.evaluate([pyndeval.ScoredDoc(q,d,runs[q][d]) for d in seq[:10]])
            positive={d for d,v in gold[q].items() if v>0}
            subsets=[{d for d,v in nugget_rels[n].items() if v>0} for n in mapping[q]]
            coverage=lambda k:sum(bool(s.intersection(seq[:k])) for s in subsets)/len(subsets)
            per_query.append([result[q].get('alpha-nDCG@10',0.),coverage(20),
                              len(positive.intersection(seq[:50]))/len(positive) if positive else 0.,
                              ndcg(seq,positive),float(coverage(10)==1.)])
        vals=np.array(per_query)
        values=dict(zip(measures,vals.mean(axis=0).tolist(),strict=True))
        for own,of in [('alpha_ndcg10',of_alpha['alpha-nDCG@10']),('coverage20',of_coverage['Coverage@20']),
                       ('recall50',of_recall['Recall@50'])]:
            assert abs(values[own]-of)<=.000056,(own,values[own],of)
        reports[arm]=dict(official_alpha=of_alpha,official_coverage=of_coverage,official_recall=of_recall,
                          mean=values,per_query=per_query)
        outcomes[arm]=vals
    difference=outcomes['tuned/fusion']-outcomes['zero/fusion']
    rows=[dict(corpus_sha256=lock['corpus_sha256'],positive_ids=[d for d,v in gold[q].items() if v>0]) for q in qids]
    _,labels=np.unique(components(rows),return_inverse=True)
    sizes=np.bincount(labels)
    n=len(sizes)
    rng=np.random.default_rng(20261203)
    query_draws=rng.integers(len(qids),size=(10000,len(qids)))
    query_ci=np.quantile(difference[query_draws].mean(axis=1),[.025,.975],axis=0).T.tolist()
    cluster_ci=None
    if n>1:
        totals=np.array([difference[labels==i].sum(axis=0) for i in range(n)])
        draws=rng.integers(n,size=(10000,n))
        cluster_ci=np.quantile(totals[draws].sum(axis=1)/sizes[draws].sum(axis=1)[:,None],[.025,.975],axis=0).T.tolist()
    result=dict(scope='Full FreshStack Godot4 only, no competition labels or external model selection',
                rank_sha256=bank['sha256'],official_evaluator=provenance,measures=measures,eligible_qids=qids,
                released_queries=99,excluded_without_qrels=sorted(set(by_id)-set(qids)),
                nuggets=len(nugget_rels),nuggets_with_no_positive=sum(not any(r.values()) for r in nugget_rels.values()),
                arms=reports,primary_contrast=dict(point=difference.mean(axis=0).tolist(),query_ci95=query_ci,
                shared_positive_ci95=cluster_ci,component_sizes=sorted(sizes.tolist(),reverse=True)),
                dense_cost=json.loads(path('dense_cost','json').read_text()),ce_cost=ce_cost,
                reranker_precision='GPU FP16' if a.fp16 else 'CPU FP32')
    save(path('results','json.gz'),result)
    print('Godot4 eligible',len(qids),'primary delta',difference[:,0].mean(),'components',Counter(labels).most_common(5))


if __name__=='__main__':
    main()
