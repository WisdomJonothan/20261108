"""Archive measured multi-seed encoder, retrieval and fixed-CE inference costs.

Actual latency is reported for the frozen baseline and a separately executed
positive-guard seed-431 joint arm. Other arms retain exact logical counts in
the fusion summary. Cached experimental work is separate from deployed cost.
"""

import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path

import numpy as np

from fuse_scores import norm


def read(path):
    source = gzip.open if str(path).endswith('.gz') else open
    with source(path, 'rt', encoding='utf-8') as stream:
        return json.load(stream)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--experiment', type=Path, required=True)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    if args.output.exists():
        cli.error('Use a fresh output')
    root = args.experiment
    stability = read(root/'stability-summary.json')
    meta = stability['adapter_summary']
    cache = read(root/'fusion-union-ce.json.gz')
    query = read(root/'external-query-reference/summary.json')
    ce_runs = {'frozen': read(root/'fusion-baseline-ce.json.gz'),
               'positive_guard_s431': read(root/'positive431-timing-ce.json.gz')}
    shared = {(r['dataset'], r['qid']): dict(zip(r['docs'], r['documents'])) for r in cache['rows']}
    profiled = {}
    for arm, bank in ce_runs.items():
        assert len(bank['rows']) == 128
        qprofile = (query['query_profiles']['frozen'] if arm == 'frozen' else
                    next(p for p in meta['query_profiles'][arm] if p['fold'] == 'transfer'))
        assert qprofile['model_inputs'] == 128
        qseconds = qprofile['seconds']
        search_seconds = sum(p['search_seconds'][arm] for p in stability['search_profiles']
                             if p['dataset'] in ('musique', 'multihop_news'))
        ce_cost = bank['new_cost']
        grouped = defaultdict(list)
        for row in bank['rows']:
            assert len(row['docs']) == len(row['documents']) == row['new_documents'] == 100
            grouped[row['dataset']].append(row)
            for docid, doc in zip(row['docs'], row['documents']):
                reference = shared[row['dataset'], row['qid']][docid]
                assert doc['model_inputs'] == reference['model_inputs']
                assert doc['input_tokens'] == reference['input_tokens']
                if 'window_input_lengths' not in doc:
                    doc['window_input_lengths'] = reference['window_input_lengths']
                assert len(doc['window_input_lengths']) == doc['model_inputs']
                assert sum(doc['window_input_lengths']) == doc['input_tokens']
        def aggregate(rows):
            docs = [d for row in rows for d in row['documents']]
            n = len(rows)
            secs = sum(row['new_scoring_seconds'] for row in rows)
            forwards = sum((sum(d['model_inputs'] for d in row['documents'])+31)//32 for row in rows)
            return {'questions': n, 'ce_documents_per_query': len(docs)/n,
                    'ce_window_model_inputs_per_query': sum(d['model_inputs'] for d in docs)/n,
                    'ce_forward_batches_per_query': forwards/n,
                    'ce_input_tokens_per_query': sum(d['input_tokens'] for d in docs)/n,
                    'ce_padded_tokens_per_query': sum(d['shared_batch_padded_tokens'] for d in docs)/n,
                    'ce_scoring_seconds_per_query': secs/n,
                    'ce_seconds_p50': float(np.median([r['new_scoring_seconds'] for r in rows])),
                    'ce_seconds_p95': float(np.quantile([r['new_scoring_seconds'] for r in rows], .95)),
                    'ce_queries_per_second': n/secs}
        combined = aggregate(bank['rows'])
        assert round(combined['ce_forward_batches_per_query']*128) == ce_cost['forward_batches']
        n = combined['questions']
        compute = qseconds+search_seconds+ce_cost['scoring_seconds']
        combined.update({'query_model_inputs_per_query': 1,
                         'query_forward_batches_per_query_amortized': qprofile['forward_batches']/n,
                         'query_input_tokens_per_query': qprofile['input_tokens']/n,
                         'query_padded_tokens_per_query': qprofile['padded_tokens']/n,
                         'generated_tokens_per_query': 0, 'api_charge': 0,
                         'encoding_seconds_per_query_amortized': qseconds/n,
                         'search_seconds_per_query_amortized': search_seconds/n,
                         'compute_seconds_per_query_amortized': compute/n,
                         'sequential_pipeline_queries_per_second': n/compute,
                         'gpu_3090_compute_hours_per_1000': (qseconds+ce_cost['scoring_seconds'])/n*1000/3600,
                         'gpu_4060_search_hours_per_1000': search_seconds/n*1000/3600,
                         'query_peak_allocated_mib': qprofile['peak_allocated_mib'],
                         'ce_peak_allocated_mib': ce_cost['peak_allocated_mib'],
                         'ce_job_seconds_per_query_including_load_and_preparation': ce_cost['total_seconds']/n})
        profiled[arm] = {'combined': combined,
                         'by_dataset': {d: aggregate(rows) for d, rows in grouped.items()},
                         'raw_query_profile': qprofile, 'raw_ce_profile': ce_cost}
    errors = []
    for row in ce_runs['positive_guard_s431']['rows']:
        for docid, doc in zip(row['docs'], row['documents']):
            reference = shared[row['dataset'], row['qid']][docid]
            assert doc['model_inputs'] == reference['model_inputs']
            assert doc['input_tokens'] == reference['input_tokens']
            errors.append(abs(doc['score']-reference['score']))
    inputs = {(r['dataset'], r['qid']): r for r in read(root/'fusion-union-inputs.private.json.gz')['rows']}
    locked = {(r['dataset'], r['qid']): r for r in read(root/'fusion-ranks.json.gz')['rows']}
    rank_checks = defaultdict(lambda: {'queries': 0, 'identical_top10_order': 0,
                                      'identical_top10_set': 0, 'top10_set_overlap_sum': 0.})
    for row in ce_runs['positive_guard_s431']['rows']:
        key = row['dataset'], row['qid']
        source = inputs[key]
        assert source['candidate_sets']['positive_guard_s431'] == row['docs']
        dense = dict(zip(source['docs'], source['dense_scores']['positive_guard_s431']))
        fused = norm([dense[d] for d in row['docs']], 'z')+norm([d['score'] for d in row['documents']], 'z')
        order = [row['docs'][i] for i in sorted(range(100), key=lambda i: -fused[i])]
        before = locked[key]['rankings']['positive_guard_s431_joint']
        check = rank_checks[row['dataset']]
        check['queries'] += 1
        check['identical_top10_order'] += order[:10] == before[:10]
        check['identical_top10_set'] += set(order[:10]) == set(before[:10])
        check['top10_set_overlap_sum'] += len(set(order[:10]) & set(before[:10]))/10
    training = {}
    for seed in (431, 432, 433):
        fits = [f for f in meta['fits'] if f['seed'] == seed]
        assert len(fits) == 9
        for fold in ('0', '1', 'transfer'):
            matched = [f for f in fits if f['fold'] == fold]
            assert len(matched) == 3
            for field in ('initial_adapter_sha256', 'updates', 'epochs', 'model_inputs',
                          'forward_batches', 'input_tokens', 'padded_tokens', 'fit_questions', 'domains'):
                assert all(f[field] == matched[0][field] for f in matched), (seed, fold, field)
        training[str(seed)] = {'checkpoints': len(fits), 'new_fits': 0 if seed == 431 else 9,
                              'new_training_seconds': sum(f.get('training_seconds_this_invocation', f['seconds']) for f in fits),
                              'peak_allocated_mib': max(f['peak_allocated_mib'] for f in fits)}
    prepared = read(root/'prepared-v2/prepared.json.gz')
    output = {'rank_sha256': stability['rank_sha256'], 'query_sha256': meta['query_sha256'],
              'measured_deployed_arms': profiled, 'training': training,
              'search_profiles': stability['search_profiles'], 'all_query_profiles': meta['query_profiles'],
              'matched_within_seed_budgets_verified': True,
              'seed_execution_profiles': {str(s): {k:v for k,v in read(root/f'seed{s}/summary.json').items()
                                                  if k in ('seed', 'reused_fits', 'query_profiles', 'gpu', 'query_dtype')}
                                          for s in (431, 432, 433)},
              'verification_profiles': {'external_reference': {k:v for k,v in query.items() if k != 'queries'},
                                         'same_batch_reference': {k:v for k,v in read(root/'all-query-reference/summary.json').items() if k != 'queries'},
                                         'canonical_rerank': {n: read(root/f'canonical-{n}-meta.json')
                                                              for n in ('musique', 'multihop_news')}},
              'shared_experimental_ce_cost': {'baseline': ce_runs['frozen']['new_cost'],
                                              'additional_union': cache['new_cost'],
                                              'representative_uncached_timing': ce_runs['positive_guard_s431']['new_cost']},
              'validation': {n: read(root/(n+'.json')) for n in
                             ('corpus-content-audit', 'reference-batching-audit', 'canonical-validation')},
              'timing_repeat_score_audit': {'documents': len(errors), 'max_absolute_logit_error': max(errors),
                                           'mean_absolute_logit_error': float(np.mean(errors)),
                                           'top10_agreement': dict(rank_checks),
                                           'scope': 'FP16 packing numerical check. Locked union-cache predictions remain the evaluation inputs.'},
              'external_manifest': [{k: r[k] for k in ('dataset', 'domain', 'qid')}
                                     for r in prepared['queries'] if r['dataset'] != 'reteco'],
              'transfer_plans': {n: read(root/n/'transfer-plan.json') for n in ('musique', 'multihop_news')},
              'definitions': {'model_inputs': 'One encoder query or one CE query/window pair; no generated tokens.',
                              'forward_batches': 'Actual batched model executions; distinct from document and window counts.',
                              'time': 'Observed scoring/batched encoding amortization; not a simultaneous single-request service benchmark.',
                              'warmup': 'Frozen external-only encoding starts a fresh process; adapted transfer follows native encoding. No speedup attribution is made.',
                              'cost': '1000-question cost = 3090 GPU-hours * actual 3090 hourly rate + 4060 GPU-hours * actual 4060 rate. API charge is zero.',
                              'memory': 'Peak CUDA allocator tensors/reservation, excluding CUDA context; query and CE stages load separately.',
                              'scope': 'Measured uncached latency for baseline and seed431 joint only; logical counts for all other cells are in fusion-summary.json.'}}
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    print(json.dumps({'training': training, 'measured_arms': {a: p['combined'] for a,p in profiled.items()},
                      'timing_score_check': output['timing_repeat_score_audit']}, indent=2))


if __name__ == '__main__':
    main()
