"""Freeze all four query variants, then evaluate URL-level Chinese news retrieval."""
import argparse
from collections import Counter,defaultdict
import json
from pathlib import Path

import numpy as np

from analyze_bright_boundary_transfer import paired_intervals
from conditional_residual_retrieval import load,save
from evaluate_bright_full_pipeline import components
from evaluate_fixed_pool_cutoff import PUBLIC
from ir_metrics import ndcg_at_k
from native_fixed_budget_nomination import z
from prepare_chronoqa_years import article_id,checksum,QA_MD5,sha
from score_query_fusion_ce import digest


LOCK=PUBLIC/'chronoqa_year_query_lock_20261203.json'
PREDICTIONS=PUBLIC/'chronoqa_year_rankings_20261203.json.gz'
VIEWS=('original','resolved','wrong','appended')


def freeze(work):
    lock=json.loads(LOCK.read_text(encoding='utf8'))
    retrieval=load(work/'retrieval.json.gz');ce=load(work/'scores.json.gz')
    assert digest(retrieval['rows'])==retrieval['sha256'] and digest(ce['rows'])==ce['row_sha256']
    assert retrieval['query_sha256']==ce['query_sha256']
    native_model=json.loads((PUBLIC/'scifact_cutoff_query_lock_20261203.json').read_text(encoding='utf8'))['model_sha256']
    assert ce['model_sha256']==native_model['tuned_sha256']
    assert len(retrieval['rows'])==len(ce['rows'])==len(lock['rows'])*4
    by_query=defaultdict(dict)
    for ret,b in zip(retrieval['rows'],ce['rows'],strict=True):
        q,view=ret['qid'],ret['view']
        assert b['qid']==q+'-'+view and view not in by_query[q]
        if view=='original':
            by_query[q]['pool']=ret['docs'][:100]
            by_query[q]['dense']=ret['scores'][:100]
        grouped=by_query[q]
        assert b['docs']==grouped['pool'] and len(set(b['docs']))==100
        values=z(np.array(grouped['dense']))+z(np.array([x['score'] for x in b['documents']]))
        final=[b['docs'][i] for i in np.argsort(-values,kind='stable')]
        grouped[view]=dict(full_dense=ret['docs'][:100],fused=final,
                           ce_inputs=sum(x['model_inputs'] for x in b['documents']),
                           ce_tokens=sum(x['input_tokens'] for x in b['documents']),resident_seconds=b['resident_request_seconds'])
    rows=[]
    for r in lock['rows']:
        grouped=by_query[r['qid']]
        assert set(grouped)=={'dense','pool',*VIEWS}
        rows.append(dict(qid=r['qid'],views={v:grouped[v] for v in VIEWS}))
    assert len(rows)==len(by_query)==230
    save(PREDICTIONS,dict(rows=rows,sha256=digest(rows),source_hashes=dict(search=retrieval['sha256'],scores=ce['row_sha256'],
         input=lock['input_sha256'],corpus=retrieval['corpus_sha256']),cost=dict(encoder=retrieval['encoder'],
         search_seconds=retrieval['search_seconds'],ce=ce['new_cost'])))


def grade(work):
    corpus=set(load(work/'article-ids.json.gz'))
    manifest=json.loads((work/'corpus-manifest.json').read_text(encoding='utf8'))
    assert len(corpus)==manifest['documents']
    pred=load(PREDICTIONS)
    assert digest(pred['rows'])==pred['sha256'] and manifest['corpus_sha256']==pred['source_hashes']['corpus']
    records={r['qid']:r for r in pred['rows']}
    source=work/'chronoqa.jsonl'
    assert checksum(source,'md5')==QA_MD5
    annotations=defaultdict(set)
    for line in source.open(encoding='utf8'):
        r=json.loads(line);key=sha(r['question'].strip()+'|'+r['question_date'])
        if key not in records:continue
        urls=r['golden_chunks_urls']
        if isinstance(urls,str):urls=[urls]
        assert isinstance(urls,list) and all(isinstance(url,str) for url in urls)
        annotations[key].update(article_id(u) for u in urls if article_id(u))
    rows=[]
    for q,ranking in records.items():
        gold=annotations[q];metrics={}
        for view in VIEWS:
            for model,field in [('dense','full_dense'),('fused','fused')]:
                ranked=ranking['views'][view][field]
                assert set(ranked)<=corpus
                hits=set(ranked[:10])&gold;prefix=model+'/'+view+'/'
                metrics[prefix+'ndcg']=ndcg_at_k(ranked,gold) if gold else 0.
                metrics[prefix+'complete']=float(bool(gold) and hits==gold)
                metrics[prefix+'recall100']=len(set(ranked)&gold)/len(gold) if gold else 0.
        rows.append(dict(qid=q,positive_ids=sorted(gold),corpus_sha256=manifest['corpus_sha256'],
                         published_urls=len(gold),reachable=len(gold&corpus),metrics=metrics))
    groups={'all_with_published_urls':[r for r in rows if r['published_urls']>0],
            'single_article':[r for r in rows if r['published_urls']==1],
            'multiple_articles':[r for r in rows if r['published_urls']>1],
            'all_urls_reachable':[r for r in rows if r['published_urls']>0 and r['reachable']==r['published_urls']],
            'at_least_one_missing_url':[r for r in rows if r['reachable']<r['published_urls']]}
    reports={}
    for name,subset in groups.items():
        if not subset:
            reports[name]=dict(queries=0);continue
        metrics=list(subset[0]['metrics'])
        array=np.array([[r['metrics'][k] for k in metrics] for r in subset])
        names=[];effects=[]
        for model in ('fused','dense'):
            for v in ('original','appended','wrong'):
                for m in ('ndcg','complete'):
                    names.append(f'{model}/resolved_minus_{v}/{m}')
                    effects.append(array[:,metrics.index(f'{model}/resolved/{m}')]-array[:,metrics.index(f'{model}/{v}/{m}')])
        label=components(subset)
        inferred=paired_intervals(subset,[np.arange(len(subset))],np.stack(effects,axis=1),[name],names,label)
        if len(set(label))==1:
            for estimate in inferred['estimates'].values():estimate['shared_support_ci95']=None
        reports[name]=dict(queries=len(subset),largest_component=max(Counter(label).values()),macro=dict(zip(metrics,array.mean(0).tolist())),inference=inferred)
    save(PUBLIC/'chronoqa_year_results_20261203.json.gz',dict(rows=rows,groups=reports,judgment_missing=sum(not r['published_urls'] for r in rows),
         corpus_articles=manifest['documents'],prediction_sha256=pred['sha256'],cost=pred['cost']))
    print('Graded ChronoQA',len(rows),{k:v['queries'] for k,v in reports.items()})


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('freeze','grade'))
    cli.add_argument('--work',type=Path,default=Path('D:/RETECO/experiments/chronoqa-temporal-20261203'))
    a=cli.parse_args()
    if a.stage=='freeze':freeze(a.work)
    else:grade(a.work)
