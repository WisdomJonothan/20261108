"""Paired seed/source uncertainty without treating repeated questions as independent."""

import numpy as np


def joint_effect(groups, draws=10000):
    """groups[domain][source] contains per-question vectors of paired seed gains."""
    first = next(iter(next(iter(groups.values())).values()))
    seeds = len(first[0])
    rng = np.random.default_rng(431)
    seed_samples = rng.integers(0, seeds, size=(draws, seeds))
    joint, conditional = np.zeros(draws), np.zeros(draws)
    per_seed, per_group = np.zeros(seeds), {}
    for domain, sources in groups.items():
        values = [np.asarray(v, dtype=float) for _, v in sorted(sources.items())]
        sums = np.stack([v.sum(axis=0) for v in values])
        counts = np.array([len(v) for v in values])
        point = sums.sum(axis=0)/counts.sum()
        per_seed += point/len(groups)
        per_group[domain] = float(point.mean())
        samples = rng.integers(0, len(values), size=(draws, len(values)))
        boot = sums[samples].sum(axis=1)/counts[samples].sum(axis=1)[:, None]
        conditional += boot.mean(axis=1)/len(groups)
        joint += np.take_along_axis(boot, seed_samples, axis=1).mean(axis=1)/len(groups)
    return {'point': float(per_seed.mean()), 'per_seed': per_seed.tolist(),
            'seed_sd': float(per_seed.std(ddof=1)), 'min_seed': float(per_seed.min()),
            'max_seed': float(per_seed.max()), 'per_domain_or_hop': per_group,
            'source_cluster_ci95': np.quantile(conditional, [.025, .975]).tolist(),
            'joint_seed_source_ci95': np.quantile(joint, [.025, .975]).tolist(),
            'bootstrap_draws': draws, 'resampling_seed': 431}
