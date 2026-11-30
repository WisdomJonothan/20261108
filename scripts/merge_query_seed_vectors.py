"""Join registered seed outputs after verifying their common queries and frozen encoder."""

import argparse
import json
import os
from pathlib import Path

import numpy as np


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--seed-vectors', type=Path, nargs=3, required=True)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    summary, frozen, seeds = None, None, []
    arms, profiles, fits, sources = ['frozen'], {}, [], {}
    extras = []
    for directory in args.seed_vectors:
        current = json.loads((directory/'summary.json').read_text(encoding='utf-8'))
        seed = current['seed']
        if seed in seeds:
            raise ValueError('Repeated training seed')
        seeds.append(seed)
        original = np.load(directory/'vectors-frozen.npy')
        if summary is None:
            summary, frozen = current.copy(), original
            os.link(directory/'vectors-frozen.npy', args.output/'vectors-frozen.npy')
            profiles['frozen'] = current['query_profiles']['frozen']
        else:
            for field in ('query_sha256', 'fit_sha256', 'queries', 'gpu', 'query_dtype', 'document_space'):
                if summary[field] != current[field]:
                    raise ValueError('Seed manifests differ: '+field)
            if not np.array_equal(frozen, original):
                raise ValueError('The frozen query encoders differ between seeds')
        for objective in ('pooled', 'positive_guard', 'kl_guard'):
            source = objective+'_e8'
            arm = objective+'_s'+str(seed)
            os.link(directory/f'vectors-{source}.npy', args.output/f'vectors-{arm}.npy')
            profiles[arm] = current['query_profiles'][source]
            arms.append(arm)
        extras.extend([(f'positive_guard_s{seed}', f'pooled_s{seed}'),
                       (f'positive_guard_s{seed}', f'kl_guard_s{seed}'),
                       (f'kl_guard_s{seed}', f'pooled_s{seed}')])
        fits.extend(current['fits'])
        sources[str(seed)] = {'reused': current['reused_fits'], 'query_sha256': current['query_sha256']}
    if sorted(seeds) != [431, 432, 433]:
        raise ValueError('The registered seeds are 431, 432 and 433')
    summary.update(arms=arms, query_profiles=profiles, fits=fits, seeds=seeds, extra_contrasts=extras,
                   seed_sources=sources, frozen_vectors_bitwise_equal=True)
    summary.pop('seed', None)
    summary.pop('reused_fits', None)
    (args.output/'summary.json').write_text(json.dumps(summary, indent=2)+'\n', encoding='utf-8')
    print('Merged matched seeds', seeds, len(arms), 'retrieval arms', flush=True)


if __name__ == '__main__':
    main()
