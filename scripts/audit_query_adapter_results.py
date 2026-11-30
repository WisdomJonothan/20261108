"""Audit matched query training and summarize measured inference costs without labels."""

import argparse
import json
from pathlib import Path

import numpy as np

from replay_independent_evidence_tail import file_digest, read, write


def costs(summary, search):
    result = {}
    queries = len(summary['queries'])
    for arm, raw in summary['query_profiles'].items():
        profiles = raw if isinstance(raw, list) else [raw]
        n = sum(p['model_inputs'] for p in profiles)
        if n != queries:
            raise ValueError('The query cost does not cover the vector population')
        seconds = sum(p['seconds'] for p in profiles)
        batches = sum(p['forward_batches'] for p in profiles)
        tokens = sum(p['input_tokens'] for p in profiles)
        seconds_search = sum(p['search_seconds'][arm] for p in search)
        result[arm] = {
            'queries': n, 'model_inputs_per_query': 1, 'forward_batches': batches,
            'forward_batches_per_query': batches/n, 'input_tokens_per_query': tokens/n,
            'padded_tokens_per_query': sum(p['padded_tokens'] for p in profiles)/n,
            'generated_tokens_per_query': 0, 'query_encode_seconds_per_query': seconds/n,
            'query_encode_queries_per_second': n/seconds,
            'query_encode_gpu_hours_per_1000': seconds*1000/n/3600,
            'search_seconds_per_query': seconds_search/n,
            'search_gpu_hours_per_1000': seconds_search*1000/n/3600,
            'peak_query_allocated_mib': max(p['peak_allocated_mib'] for p in profiles),
            'peak_query_reserved_mib': max(p['peak_reserved_mib'] for p in profiles),
            'encoder_gpu': summary['gpu'], 'search_gpu': search[0]['gpu'],
            'cash_api_charge': 0,
            'money_conversion': 'GPU hours times the actual rate for the corresponding GPU',
        }
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('initial', 'budget', 'output'):
        cli.add_argument('--'+name, required=True, type=Path)
    args = cli.parse_args()
    if args.output.exists():
        cli.error('Use a fresh output')
    import torch

    roots = {'two_epoch': args.initial, 'budget': args.budget}
    summaries = {k: json.loads((p/'server-results/summary.json').read_text(encoding='utf-8'))
                 for k, p in roots.items()}
    if summaries['two_epoch']['fit_sha256'] != summaries['budget']['fit_sha256']:
        raise ValueError('Different fitting questions')
    fitting, telemetry, displacement = {}, {}, {}
    for name, root in roots.items():
        summary = summaries[name]
        directory = root/'server-results'
        fits = summary['fits']
        for fold in ('0', '1', 'transfer'):
            same = [r for r in fits if r['fold'] == fold]
            for field in ('initial_adapter_sha256', 'domains', 'held_domains', 'input_tokens',
                          'padded_tokens', 'updates', 'trainable_parameters'):
                if any(r[field] != same[0][field] for r in same):
                    raise ValueError('Objective training budgets differ: '+field)
            if set(same[0]['domains']) & set(same[0]['held_domains']):
                raise ValueError('A held domain entered training')
        fitting[name] = fits
        ranks = read(root/'retrieval-ranks.json.gz')
        telemetry[name] = costs(summary, ranks['search_profiles'])
        baseline = np.load(directory/'vectors-frozen.npy').astype(np.float64)
        displacement[name] = {}
        for arm in summary['query_profiles']:
            vectors = np.load(directory/f'vectors-{arm}.npy').astype(np.float64)
            delta = 1-(vectors*baseline).sum(axis=-1)
            displacement[name][arm] = {'mean_cosine_distance': float(delta.mean()),
                                       'median_cosine_distance': float(np.median(delta)),
                                       'max_cosine_distance': float(delta.max())}
    initial = args.initial/'server-results'
    budget = args.budget/'server-results'
    prefix = {}
    for objective in ('pooled', 'steps'):
        for fold in ('0', '1', 'transfer'):
            a = torch.load(initial/f'{objective}-{fold}.pt', map_location='cpu', weights_only=True)
            b = torch.load(budget/f'{objective}-{fold}-e2.pt', map_location='cpu', weights_only=True)
            if a.keys() != b.keys():
                raise ValueError('Different adapter layouts')
            prefix[f'{objective}-{fold}'] = {
                'bitwise_identical': all(torch.equal(a[k], b[k]) for k in a),
                'max_absolute_tensor_error': max(float((a[k]-b[k]).abs().max()) for k in a),
                'initial_file_sha256': file_digest(initial/f'{objective}-{fold}.pt'),
                'snapshot_file_sha256': file_digest(budget/f'{objective}-{fold}-e2.pt'),
            }
        a = np.load(initial/f'vectors-{objective}.npy')[:883].astype(np.float64)
        b = np.load(budget/f'vectors-{objective}_e2.npy')[:883].astype(np.float64)
        prefix['native-vectors-'+objective] = {
            'bitwise_identical': bool(np.array_equal(a, b)), 'max_absolute_error': float(abs(a-b).max()),
            'mean_cosine_distance': float(np.mean(1-(a*b).sum(axis=-1))),
        }
    a = np.load(initial/'vectors-frozen.npy')[:883]
    b = np.load(budget/'vectors-frozen.npy')[:883]
    if not np.array_equal(a, b):
        raise ValueError('The two frozen encoders differ on the common native questions')
    write(args.output, {'matched_training_checks': True, 'frozen_native_vectors_identical': True,
                        'prefix_audit': prefix, 'fits': fitting, 'query_displacement': displacement,
                        'inference_cost': telemetry,
                        'cost_scope': 'Measured batched query encoding and full-corpus vector search. '
                                      'Document encoding, disk transfer, process startup and model load '
                                      'are separate setup costs. Encoder and search GPUs differ.'})
    print('Matched training verified; independently retrained prefix differences retained', flush=True)


if __name__ == '__main__':
    main()
