"""Grade each locked external retrieval replica and average outcomes over the three fits."""
import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytrec_eval

from analyze_bright_boundary_transfer import paired_intervals
from conditional_residual_retrieval import file_sha, load, save
from evaluate_bright_full_pipeline import components
from ir_metrics import ndcg_at_k
from prepare_bright_full_pipeline import DOMAINS
from score_query_fusion_ce import digest
from search_bright_two_sided import ARMS, PUBLIC, RANKINGS


def summarize(rows):
    groups = [np.array([i for i,r in enumerate(rows) if r['domain']==d]) for d in DOMAINS]
    measures = ('ndcg10','recall100')
    values = {tag: np.array([r['metrics'][tag] for r in rows]) for tag in rows[0]['metrics']}
    for arch in ARMS:
        values[arch] = np.mean([values[f'fold{i}-{arch}'] for i in range(3)], axis=0)
    per = {d:{arm:dict(zip(measures, x[g].mean(0).tolist())) for arm,x in values.items()} for d,g in zip(DOMAINS,groups)}
    macro = {arm:dict(zip(measures,np.mean([x[g].mean(0) for g in groups],0).tolist())) for arm,x in values.items()}
    pairs = [('query_taught','frozen'),('both_taught','frozen'),('both_taught','query_taught')]
    names = [f'{a}_minus_{b}/{m}' for a,b in pairs for m in measures]
    effects = np.column_stack([values[a]-values[b] for a,b in pairs])
    cluster = components(rows)
    inferred = paired_intervals(rows,groups,effects,DOMAINS,names,cluster)
    return dict(queries=len(rows),components=len(set(cluster)),macro=macro,per_collection=per,inference=inferred)


def grade(work):
    ranks = load(RANKINGS)
    assert len(ranks['rows'])==1384 and digest(ranks['rows'])==ranks['sha256']
    prior = load(work/'graded-query-metrics.private.json.gz')
    assert digest(prior['rows'])==prior['sha256']
    flags = {(r['domain'],r['qid']):r for r in prior['rows']}
    sources = json.loads((PUBLIC/'bright_full_pipeline_sources_20261202.json').read_text(encoding='utf8'))['sources']
    rows, worst = [], 0.
    for domain in DOMAINS:
        cohort = [r for r in ranks['rows'] if r['domain']==domain]
        path = work/domain/'examples.private.parquet'
        assert file_sha(path)==next(r['sha256'] for r in sources if r['domain']==domain and r['kind']=='examples')
        records = pq.read_table(path, columns=['id','gold_ids','excluded_ids']).to_pylist()
        official = {str(r['id']):{d:1 for d in r['gold_ids']} for r in records}
        excluded = {str(r['id']):set(r['excluded_ids'] or []) for r in records}
        assert set(official)=={r['qid'] for r in cohort}
        evaluator = pytrec_eval.RelevanceEvaluator(official,{'ndcg_cut.10','recall.100'})
        results = {r['qid']:{} for r in cohort}
        for arm in cohort[0]['ranks']:
            run = {}
            for r in cohort:
                q,rank = r['qid'],r['ranks'][arm]
                assert len(rank)==len(set(rank))==100 and excluded[q].isdisjoint(rank)
                run[q] = {d:-float(i) for i,d in enumerate(rank)}
            scores = evaluator.evaluate(run)
            for r in cohort:
                q,rank = r['qid'],r['ranks'][arm]
                gold = set(official[q])
                metrics = [scores[q]['ndcg_cut_10'],scores[q]['recall_100']]
                worst = max(worst,abs(ndcg_at_k(rank,gold)-metrics[0]),abs(len(gold&set(rank))/len(gold)-metrics[1]))
                results[q][arm]=metrics
        for r in cohort:
            q = r['qid']
            ref = flags[domain,q]
            assert set(ref['positive_ids'])==set(official[q]) and ref['corpus_sha256']==ranks['costs'][domain]['corpus_sha256']
            rows.append(dict(domain=domain,qid=q,corpus_sha256=ref['corpus_sha256'],positive_ids=ref['positive_ids'],
                             flagged=ref['native_exact_overlap'] or ref['lexical_source_overlap'],metrics=results[q]))
    assert worst<1e-12
    clean = [r for r in rows if not r['flagged']]
    assert len(clean)==1377
    output = dict(queries=len(rows),full=summarize(rows),overlap_removed=summarize(clean),metric_max_error=worst,
                  rows=[{k:v for k,v in r.items() if k not in ('positive_ids','corpus_sha256')} for r in rows],
                  predictions=ranks['sha256'],teacher_training_only='RETECO TRAIN',costs=ranks['costs'])
    save(PUBLIC/'bright_two_sided_results_20261203.json.gz',output)
    print('Independent BRIGHT', {k:output['full']['macro'][k] for k in ('frozen',*ARMS)}, flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--work',type=Path,default=Path('D:/RETECO/experiments/bright-full-pipeline-20261202'))
    grade(cli.parse_args().work)
