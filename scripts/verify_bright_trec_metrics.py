"""Cross-check every BRIGHT rank with the TREC evaluator used by BRIGHT."""
import argparse
import importlib.metadata
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytrec_eval

from conditional_residual_retrieval import file_sha, load
from prepare_bright_full_pipeline import DOMAINS


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--work', type=Path, default=Path('D:/RETECO/experiments/bright-full-pipeline-20261202'))
    cli.add_argument('--public', type=Path, default=Path(__file__).resolve().parents[1]/'results/analysis')
    cli.add_argument('--output', type=Path, required=True)
    a = cli.parse_args()
    report = load(a.public/'bright_full_pipeline_results_20261202.json.gz')
    rows = load(a.work/'graded-query-metrics.private.json.gz')['rows']
    source = json.loads((a.public/'bright_full_pipeline_sources_20261202.json').read_text())['sources']
    max_ndcg, max_recall, n = 0., 0., 0
    per_collection = {}
    for domain in DOMAINS:
        path = a.work/domain/'examples.private.parquet'
        assert file_sha(path) == next(r['sha256'] for r in source if r['domain']==domain and r['kind']=='examples')
        examples = pq.read_table(path, columns=['id','gold_ids']).to_pylist()
        qrels = {str(r['id']):{doc:1 for doc in r['gold_ids']} for r in examples}
        scorer = pytrec_eval.RelevanceEvaluator(qrels, {'ndcg_cut.10','recall.100'})
        rankfile = a.public/f'bright_full_pipeline_{domain}_rankings_20261202.json.gz'
        assert file_sha(rankfile) == report['frozen_file_sha256'][domain]
        predictions = load(rankfile)['rows']
        refs = {r['qid']:r for r in rows if r['domain']==domain}
        assert set(refs)==set(qrels)
        per_collection[domain] = {}
        for arm in predictions[0]['ranks']:
            runs = {r['qid']:{d:float(100-i) for i,d in enumerate(r['ranks'][arm])} for r in predictions}
            evaluated = scorer.evaluate(runs)
            assert set(evaluated)==set(refs)
            for q,m in evaluated.items():
                max_ndcg = max(max_ndcg,abs(m['ndcg_cut_10']-refs[q]['ndcg10'][arm]))
                max_recall = max(max_recall,abs(m['recall_100']-refs[q]['recall100'][arm.split('/')[0]]))
            avg = np.mean([m['ndcg_cut_10'] for m in evaluated.values()])
            assert abs(avg-report['full']['per_collection_ndcg10'][domain][arm])<1e-12
            per_collection[domain][arm] = round(float(avg),5)
            n += len(evaluated)
    assert n==13840 and max(max_ndcg,max_recall)<1e-12
    official_source = json.loads((a.public/'bright_official_metric_source_20261202.json').read_text())
    result = dict(queries=len(rows),query_arm_comparisons=n,maximum_absolute_ndcg10_difference=max_ndcg,
        maximum_absolute_recall100_difference=max_recall,per_collection_rounded_five=per_collection,
        evaluator='pytrec_eval from pytrec-eval-terrier',version=importlib.metadata.version('pytrec_eval_terrier'),
        reference_implementation=official_source['retrievers'],rank_scores='Unique descending integers preserve frozen decision order',
        scope='Independent implementation check over all supplied rankings, same official relevance files')
    a.output.write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
    print('Verified',n,'query-arm combinations',max_ndcg,max_recall)


if __name__=='__main__':
    main()
