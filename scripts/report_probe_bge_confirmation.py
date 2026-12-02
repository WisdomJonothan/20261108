"""Summarize the frozen fresh confirmation without selecting a new policy."""
import gzip
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/analysis'


def load(path):
    opener = gzip.open if str(path).endswith('.gz') else open
    with opener(path, 'rt', encoding='utf8') as stream:
        return json.load(stream)


def main():
    datasets = {}
    for name, n in [('musique', 192), ('multihop_news', 42)]:
        prefix = OUT / f'probe_bge_confirmation_{name}'
        result = load(str(prefix) + '_results_20261202.json.gz')
        metrics = next(iter(result['panels'].values()))
        scores = load(str(prefix) + '_scores_20261202.json.gz')
        retrieval = load(str(prefix) + '_retrieval_20261202.json.gz')
        cost = scores['new_cost']
        logical = {}
        for arm in ('original', 'one_centroid', 'two_probe'):
            counts = dict(model_inputs=0, input_tokens=0)
            for r, c in zip(retrieval['rows'], scores['rows'], strict=True):
                assert r['qid'] == c['qid'] and r['docs'] == c['docs']
                bank = dict(zip(c['docs'], c['documents'], strict=True))
                for doc in r['pools'][arm]:
                    for key in counts:
                        counts[key] += bank[doc][key]
            logical[arm] = {k: v / n for k, v in counts.items()}
        datasets[name] = dict(n=n, prediction_sha256=result['prediction_sha256'],
            metrics={k: v for k, v in metrics.items() if k.endswith('/ndcg') or
                     k.endswith('/recall100') or k.endswith('/all10') or
                     'minus_' in k or k.endswith('_delta') or 'candidate_effect' in k},
            shared_execution=cost, logical_per_query=logical,
            shared_scoring_seconds_per_query=cost['scoring_seconds']/n,
            shared_windows_per_second=cost['model_inputs']/cost['scoring_seconds'],
            shared_gpu_hours_per_1000=cost['scoring_seconds']/n/3.6,
            monetary_cost='No paid API calls. Multiply measured GPU-hours by an explicitly supplied hourly tariff; electricity/depreciation unmeasured.',
            calls='No generative calls; one query-encoder input per question, BGE window inputs as reported. Shared batched forwards are research execution, not per-question API calls.',
            prompt_tokens=0, generated_tokens=0)
    changes = [d['metrics']['two_probe/local_minus_original']['point'] for d in datasets.values()]
    direction = [d['metrics']['two_probe/local_minus_one_centroid']['point'] for d in datasets.values()]
    report = dict(datasets=datasets,
        joint_primary_gate=all(v > 0 for v in changes) and max(changes) >= .005,
        direction_specific_gate=all(v > 0 for v in direction),
        protocol='PROBE_BGE_FRESH_CONFIRMATION_PROTOCOL_20261202.md',
        official_dev_unchanged=.40674178096988606,
        scope='Independent project-unseen questions in fixed external corpora, not the native competition metric or untouched pretraining data.')
    path = OUT / 'probe_bge_confirmation_summary_20261202.json'
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n', encoding='utf8')
    print('Joint gate', report['joint_primary_gate'], 'direction', report['direction_specific_gate'])
    for name, d in datasets.items():
        print(name, 'cost', d['logical_per_query'], 'seconds/query', d['shared_scoring_seconds_per_query'],
              'GPUhours/1000', d['shared_gpu_hours_per_1000'])


if __name__ == '__main__':
    main()
