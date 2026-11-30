"""Match each guarded query's angular displacement while retaining the pooled update direction."""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from replay_independent_evidence_tail import file_digest


def unit(x):
    return x/np.linalg.norm(x, axis=-1, keepdims=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--experiment', type=Path, required=True)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    begun = perf_counter()
    source = args.experiment/'merged-vectors'
    summary = json.loads((source/'summary.json').read_text(encoding='utf-8'))
    output = args.output/'vectors'
    output.mkdir(parents=True, exist_ok=False)
    for arm in summary['arms']:
        os.link(source/f'vectors-{arm}.npy', output/f'vectors-{arm}.npy')
    base = unit(np.load(source/'vectors-frozen.npy').astype(np.float64))
    pooled = unit(np.load(source/'vectors-pooled_e8.npy').astype(np.float64))
    cosine = np.clip((base*pooled).sum(axis=-1), -1, 1)
    direction = pooled-cosine[:, None]*base
    lengths = np.linalg.norm(direction, axis=-1)
    if np.any(lengths < 1e-12):
        raise ValueError('A pooled update has no defined direction')
    direction /= lengths[:, None]
    stats, comparisons = {}, []
    for objective in ('kl_guard', 'positive_guard', 'step_guard', 'embedding_guard'):
        original = objective+'_e8'
        arm = objective+'_radius_e8'
        guarded = unit(np.load(source/f'vectors-{original}.npy').astype(np.float64))
        target_cosine = np.clip((guarded*base).sum(axis=-1), -1, 1)
        matched = (target_cosine[:, None]*base
                   +np.sqrt(np.maximum(0, 1-target_cosine**2))[:, None]*direction).astype(np.float32)
        error = float(np.max(abs((matched*base).sum(axis=-1)-target_cosine)))
        if error > 1e-6 or not np.allclose(np.linalg.norm(matched, axis=-1), 1, atol=1e-6):
            raise ValueError('The counterfactual has a different radius or norm')
        np.save(output/f'vectors-{arm}.npy', matched)
        summary['arms'].append(arm)
        comparisons.append((original, arm))
        stats[arm] = {'mean_cosine_displacement': float((1-target_cosine).mean()),
                      'maximum_radius_error': error,
                      'guarded_vector_sha256': file_digest(source/f'vectors-{original}.npy'),
                      'counterfactual_sha256': file_digest(output/f'vectors-{arm}.npy')}
    summary['extra_contrasts'] = comparisons
    summary['direction_audit'] = {
        'role': 'Exploratory direction/radius intervention on already assessed cohorts; no fitting or parameter selection.',
        'matched_vectors': stats, 'vector_construction_seconds': perf_counter()-begun,
        'diagnostic_encoder_inputs_per_query_if_recomputed': 3,
        'cached_encoder_inputs_added_this_audit': 0,
        'cost_scope': 'Each diagnostic uses the frozen, pooled and corresponding guarded query outputs. '
                      'Their measured encoding costs are in the guard report. Search remains separately profiled.',
    }
    (output/'summary.json').write_text(json.dumps(summary, indent=2)+'\n', encoding='utf-8')
    print('Locked radius-matched pooled directions', json.dumps(stats), flush=True)


if __name__ == '__main__':
    main()
