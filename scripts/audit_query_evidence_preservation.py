"""Audit query protection using domain-excluded vectors and fixed fitting-pool evidence."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

from audit_query_adapter_results import costs
from replay_independent_evidence_tail import digest, file_digest, read, write


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('experiment', 'output'):
        cli.add_argument('--'+name, required=True, type=Path)
    args = cli.parse_args()
    if args.output.exists():
        cli.error('Use a fresh output')
    root = args.experiment
    meta = read(root/'prepared/prepared.json.gz')
    summary = json.loads((root/'merged-vectors/summary.json').read_text(encoding='utf-8'))
    ranks = read(root/'retrieval-ranks.json.gz')
    if (summary['fit_sha256'] != meta['fit_sha256'] or summary['query_sha256'] != meta['query_sha256'] or
            digest(ranks['rows']) != ranks['rank_sha256']):
        raise ValueError('The fitting or inference manifest changed')
    for fold in ('0', '1', 'transfer'):
        fits = [f for f in summary['fits'] if f['fold'] == fold]
        if len(fits) != 5:
            raise ValueError('Expected all five objectives')
        for field in ('domains', 'held_domains', 'input_tokens', 'padded_tokens',
                      'initial_adapter_sha256', 'trainable_parameters', 'epochs', 'updates'):
            if any(f[field] != fits[0][field] for f in fits):
                raise ValueError('The fitting budgets differ: '+field)
        if set(fits[0]['domains']) & set(fits[0]['held_domains']):
            raise ValueError('Domain exclusion failed')
    with np.load(root/'prepared/fitting-vectors.npz', allow_pickle=False) as saved:
        documents = saved['vectors'].astype(np.float64)
        positives, step_masks = saved['positives'], saved['steps']
    lookup = {(r['domain'], r['qid']): i for i, r in enumerate(meta['queries']) if r['dataset'] == 'reteco'}
    indices = [lookup[r['domain'], r['qid']] for r in meta['fit_rows']]
    if len(indices) != 450:
        raise ValueError('Expected the original 450-question diagnostic pool')
    baseline = np.load(root/'merged-vectors/vectors-frozen.npy').astype(np.float64)

    def logp(vectors):
        logits = 20*np.einsum('qnd,qd->qn', documents, vectors[indices])
        return logits-logsumexp(logits, axis=-1, keepdims=True)

    original = logp(baseline)
    arms = summary['arms']
    targets = {}
    for arm in arms:
        vectors = np.load(root/f'merged-vectors/vectors-{arm}.npy').astype(np.float64)
        values = logp(vectors)
        grouped = defaultdict(lambda: defaultdict(list))
        for i, row in enumerate(meta['fit_rows']):
            steps = step_masks[i][step_masks[i].any(axis=-1)]
            groups = steps if len(steps) else positives[i][None]
            old = np.array([logsumexp(original[i, mask]) for mask in groups])
            new = np.array([logsumexp(values[i, mask]) for mask in groups])
            row_metrics = {
                'mean_step_log_mass_violation': float(np.maximum(old-new, 0).mean()),
                'step_fraction_regressed': float(np.mean(old-new > 1e-6)),
                'query_any_step_regressed': float(np.any(old-new > 1e-6)),
                'mean_step_probability_change': float((np.exp(new)-np.exp(old)).mean()),
                'aggregate_positive_log_mass_change': float(
                    logsumexp(values[i, positives[i]])-logsumexp(original[i, positives[i]])),
                'query_cosine_displacement': float(1-vectors[indices[i]] @ baseline[indices[i]]),
            }
            for metric, value in row_metrics.items():
                grouped[metric][row['domain']].append(value)
        targets[arm] = {metric: {'macro': float(np.mean([np.mean(v) for v in domains.values()])),
                                 'per_domain': {d: float(np.mean(v)) for d, v in domains.items()}}
                        for metric, domains in grouped.items()}
    write(args.output, {
        'matched_training_verified': True, 'fits': summary['fits'],
        'cost': costs(summary, ranks['search_profiles']),
        'diagnostic_pool': '450 original fitting pools, evaluated with whole-domain-excluded query vectors; '
                           '128 fixed documents including supplied positives. This conditional probability '
                           'audit is separate from complete-corpus retrieval coverage.',
        'queries': 450, 'domains': 13, 'pool_step_metrics': targets,
        'query_sha256': meta['query_sha256'], 'fit_sha256': meta['fit_sha256'],
        'rank_sha256': ranks['rank_sha256'], 'vector_provenance': summary.get('merged_sources'),
        'reference_vectors_sha256': file_digest(root/'merged-vectors/vectors-frozen.npy'),
    })
    print('Verified all five matched objectives; saved conditional evidence-mass and cost audit', flush=True)


if __name__ == '__main__':
    main()
