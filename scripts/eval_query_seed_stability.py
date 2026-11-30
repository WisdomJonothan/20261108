"""Grade all registered seed effects on the same questions and fixed domains."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from check_head_release import label_bank
from coverage_cf_bound import read_steps
from eval_step_query_adapter import METRICS, row_scores
from query_seed_statistics import joint_effect
from replay_independent_evidence_tail import digest, read, write


SEEDS = (431, 432, 433)
MODELS = ('frozen', 'pooled', 'positive_guard', 'kl_guard')
CONTRASTS = (('positive_guard', 'pooled'), ('positive_guard', 'kl_guard'),
             ('kl_guard', 'pooled'), ('positive_guard', 'frozen'),
             ('pooled', 'frozen'), ('kl_guard', 'frozen'))


def grade_panel(rows, labels, steps):
    scores = {m: {a: defaultdict(list) for a in MODELS} for m in METRICS}
    effects = {m: {a+'_vs_'+b: defaultdict(lambda: defaultdict(list)) for a, b in CONTRASTS}
               for m in METRICS}
    for row in rows:
        domain, qid = row['domain'], row['qid']
        gold = labels[domain, qid]
        supports = list(steps.get((domain, qid), {}).values()) if steps is not None else [{d} for d in gold]
        values = {a: {metric: [] for metric in METRICS} for a in MODELS}
        for model in MODELS:
            for seed in SEEDS:
                name = 'frozen' if model == 'frozen' else f'{model}_s{seed}'
                metrics = row_scores(row['rankings'][name], gold, supports)
                for metric in METRICS:
                    values[model][metric].append(metrics[metric])
        source = qid.rsplit('_', 1)[0] if steps is not None else qid
        for metric in METRICS:
            for model in MODELS:
                if values[model][metric][0] is not None:
                    scores[metric][model][domain].append(values[model][metric])
            for a, b in CONTRASTS:
                if values[a][metric][0] is not None:
                    delta = np.asarray(values[a][metric])-values[b][metric]
                    effects[metric][a+'_vs_'+b][domain][source].append(delta)
    result = {}
    for metric, models in scores.items():
        result[metric] = {}
        for model, domains in models.items():
            if not domains:
                continue
            values = np.mean([np.mean(v, axis=0) for v in domains.values()], axis=0)
            result[metric][model] = {'mean': float(values.mean()), 'per_seed': dict(zip(map(str, SEEDS), values.tolist())),
                                     'seed_sd': float(values.std(ddof=1))}
    return {'queries': len(rows), 'domains_or_hop_strata': len({r['domain'] for r in rows}),
            'scores': result, 'effects': {m: {name: joint_effect(v) for name, v in comparisons.items() if v}
                                         for m, comparisons in effects.items()}}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('ranks', 'data', 'external', 'output'):
        cli.add_argument('--'+name, type=Path, required=True)
    args = cli.parse_args()
    if args.output.exists():
        cli.error('Use a fresh output')
    content = read(args.ranks)
    if digest(content['rows']) != content['rank_sha256']:
        raise ValueError('The frozen rankings changed')
    native = [r for r in content['rows'] if r['dataset'] == 'reteco']
    labels = label_bank(native, args.data, None, 'reteco')
    bank = {d: read_steps(args.data/d/'qrels_steps_train.txt') for d in {r['domain'] for r in native}}
    steps = {(r['domain'], r['qid']): bank[r['domain']].get(r['qid'], {}) for r in native}
    panels = {str(n): grade_panel([r for r in native if r['size'] == n], labels, steps) for n in (450, 242, 191)}
    for dataset in ('musique', 'multihop_news'):
        rows = [r for r in content['rows'] if r['dataset'] == dataset]
        panels[dataset] = grade_panel(rows, label_bank(rows, None, args.external, dataset), None)
    write(args.output, {k: v for k, v in content.items() if k != 'rows'} | {'panels': panels, 'seeds': SEEDS,
                        'uncertainty': 'Seeds resampled globally; query source clusters independently within fixed domains/strata.'})
    for name, panel in panels.items():
        print(name, {m: {a: round(v['mean'], 6) for a, v in models.items()}
                     for m, models in panel['scores'].items()}, flush=True)


if __name__ == '__main__':
    main()
