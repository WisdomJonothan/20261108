"""Measure evidence-mass increases that coexist with actual top-100 support loss."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

from replay_independent_evidence_tail import digest, read, write


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--experiment', type=Path, required=True)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    if args.output.exists():
        cli.error('Use a fresh output')
    root = args.experiment
    prepared = read(root/'prepared-v2/prepared.json.gz')
    bank = read(root/'retrieval-ranks.json.gz')
    if digest(bank['rows']) != bank['rank_sha256']:
        raise ValueError('The frozen prediction matrix changed')
    meta = json.loads((root/'merged-vectors/summary.json').read_text(encoding='utf-8'))
    lookup = {(r['domain'], r['qid']): i for i, r in enumerate(meta['queries']) if r['dataset'] == 'reteco'}
    selected = [lookup[r['domain'], r['qid']] for r in prepared['fit_rows']]
    rankings = {(r['domain'], r['qid']): r['rankings'] for r in bank['rows']
                if r['dataset'] == 'reteco' and r['size'] == 450}
    with np.load(root/'prepared-v2/fitting-vectors.npz', allow_pickle=False) as archive:
        documents = archive['vectors'].astype(np.float64)
        masks = archive['steps']

    def probabilities(arm):
        query = np.load(root/f'merged-vectors/vectors-{arm}.npy')[selected].astype(np.float64)
        score = 20*np.einsum('qnd,qd->qn', documents, query)
        return score-logsumexp(score, axis=-1, keepdims=True)

    frozen = probabilities('frozen')
    results = {}
    for model in ('pooled', 'positive_guard', 'kl_guard'):
        results[model] = {}
        for seed in (431, 432, 433):
            arm = f'{model}_s{seed}'
            adapted = probabilities(arm)
            per_domain = defaultdict(lambda: defaultdict(list))
            counts = defaultdict(int)
            examples = []
            for i, row in enumerate(prepared['fit_rows']):
                groups = masks[i][masks[i].any(axis=-1)]
                if not len(groups):
                    continue
                domain, qid = row['domain'], row['qid']
                original = rankings[domain, qid]['frozen']
                new = rankings[domain, qid][arm]
                before, after = set(original[:100]), set(new[:100])
                values = defaultdict(list)
                counts['annotated_queries'] += 1
                for index, mask in enumerate(groups):
                    support = {d for d, yes in zip(row['candidate_ids'], mask) if yes}
                    old_mass = logsumexp(frozen[i, mask])
                    new_mass = logsumexp(adapted[i, mask])
                    lost = bool(before & support) and not bool(after & support)
                    gained = not bool(before & support) and bool(after & support)
                    metrics = {'lost': lost, 'gained': gained,
                               'mass_up_and_lost': lost and new_mass-old_mass > 1e-6,
                               'mass_up_005_and_lost': lost and new_mass-old_mass >= .05}
                    counts['annotated_steps'] += 1
                    for name, yes in metrics.items():
                        counts[name] += int(yes)
                        values[name].append(int(yes))
                    if metrics['mass_up_005_and_lost'] and len(examples) < 3:
                        examples.append({'domain': domain, 'qid': qid, 'step_index': index,
                                         'log_probability_mass_change': float(new_mass-old_mass),
                                         'support_documents': sorted(support),
                                         'best_original_rank': min(original.index(d)+1 for d in support if d in before),
                                         'best_adapted_rank': min([new.index(d)+1 for d in support if d in new] or [1001])})
                for name, raw in values.items():
                    per_domain[name][domain].append(float(np.mean(raw)))
            results[model][str(seed)] = {'counts': dict(counts), 'macro_step_fraction': {
                name: float(np.mean([np.mean(v) for v in domains.values()])) for name, domains in per_domain.items()},
                                         'first_qualifying_examples': examples}
    write(args.output, {'models': results, 'rank_sha256': bank['rank_sha256'],
                        'role': 'Exploratory diagnostic using 450 original pools and whole-domain-excluded vectors.',
                        'definition': 'Per-step probability is conditional on the fixed 128-document pool; coverage uses full-corpus top 100.',
                        'thresholds': {'positive_log_mass_change_tolerance': 1e-6, 'substantial_log_mass_increase': .05},
                        'weighting': 'Queries weighted equally inside domains; steps averaged inside each annotated query.'})
    print('Completed probability versus actual retrieval-boundary audit', flush=True)


if __name__ == '__main__':
    main()
