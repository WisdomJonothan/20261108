"""Compare step and qrel supervision for vetoing the same frozen head edits."""

import argparse
from collections import Counter
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np

from coverage_cf_bound import ndcg10, read_qrels, read_steps
from eval_evidence_preview_routing import FIT_PANELS, bootstrap, digest, group_by, read, write
from eval_factorized_head_outcomes import DISCOUNTS, estimator, row_features


ARMS = ('maintained', 'frozen_exchange', 'step_veto', 'qrel_veto', 'matched_quota')


def fit_heads(data, rows):
    features, steps, general, group = [], [], [], []
    for g, batch in group_by(rows).items():
        root = data / g
        s = read_steps(root / 'qrels_steps_train.txt')
        q = read_qrels(root / 'qrels_train.txt')
        for row in batch:
            relatives = s.get(row['qid'])
            if not relatives:
                continue
            judged_steps = set().union(*relatives.values())
            relevant = q[row['qid']]
            features.extend(row_features(row))
            steps.extend(d in judged_steps for d in row['base'][:4])
            general.extend(d in relevant for d in row['base'][:4])
            group.extend([g] * 4)
    count = Counter(group)
    weights = np.asarray([1 / count[g] for g in group])
    x = np.asarray(features)
    return {'step': estimator(x, np.asarray(steps), weights), 'qrel': estimator(x, np.asarray(general), weights)}, len(group) // 4


def examples(args, rows):
    source = {(r['group'], r['qid']): r for r in rows}
    panels = {}
    for name, data in read(args.old_panels)['results'].items():
        population = []
        for r in data['per_query']:
            features = source[r['group'], r['qid']]
            prior = r['rankings']['current']
            if prior != features['base'] or features['panel'] != name:
                raise ValueError('Archived proposals and source features disagree')
            population.append(features | {'proposed': r['rankings']['joint'], 'joint_probabilities': r['probabilities']['joint']})
        panels[name] = population
    history = read(args.history)['rows']
    if len(history) != 165 or any((r['group'], r['qid']) in source for r in history):
        raise ValueError('Expected the separate History population')
    panels['history-165'] = [r | {'base': r['rankings']['base'], 'proposed': r['rankings']['joint']} for r in history]
    if {k: len(v) for k, v in panels.items()} != {'reserve-242': 242, 'reserve-191': 191, 'history-165': 165}:
        raise ValueError('Evaluation population changed')
    return panels


def decide(row, fit):
    x = row_features(row)
    probability = {k: pred(x)[:, 1].tolist() for k, pred in fit.items()}
    base, ranked = row['base'], row['proposed']
    challenger = base.index(ranked[0])
    margin = None
    ranks = {'maintained': base, 'frozen_exchange': ranked}
    if base != ranked:
        if not 1 <= challenger < 4 or any(ranked[i] != base[i] for i in range(1, 10) if i != challenger):
            raise ValueError('Expected a single head exchange')
        risk = row['joint_probabilities'][challenger - 1]
        margin = float((risk[2] - risk[0]) * (DISCOUNTS[0] - DISCOUNTS[challenger]))
    for k,p in probability.items():
        veto = bool(challenger and p[0] >= .5 and p[challenger] < .5)
        ranks[k + '_veto'] = base if veto else ranked
    return {k: row[k] for k in ('group', 'qid')} | {'ranking': ranks, 'probabilities': probability,
            'margin': margin, 'challenger': challenger}


def frozen_groups(panels, heads):
    result = {}
    for name, rows in panels.items():
        scored = [decide(r, heads[r['group']]) for r in rows]
        for batch in group_by(scored).values():
            candidate = sorted((r for r in batch if r['challenger']), key=lambda x: (x['margin'], x['qid']))
            k = sum(r['ranking']['step_veto'] != r['ranking']['frozen_exchange'] for r in candidate)
            vetoed = {r['qid'] for r in candidate[:k]}
            for r in batch:
                r['ranking']['matched_quota'] = r['ranking']['maintained' if r['qid'] in vetoed else 'frozen_exchange']
        result[name] = scored
    return result


def paired(values):
    if len(values) > 1:
        return bootstrap(values)
    v = np.asarray(next(iter(values.values())))
    idx = np.random.default_rng(20261129).integers(len(v), size=(5000, len(v)))
    return {'point': float(v.mean()), 'ci95': np.quantile(v[idx].mean(axis=1), [.025, .975]).tolist()}


def grades(root, rows):
    outcomes = {a: Counter() for a in ARMS}
    grouped = group_by(rows)
    for g, batch in grouped.items():
        gold = read_qrels(root / g / 'qrels_train.txt')
        for row in batch:
            scored = {a: ndcg10(v, gold[row['qid']]) for a, v in row['ranking'].items()}
            row['scores'] = scored
            d = scored['frozen_exchange'] - scored['maintained']
            direction = 'helpful' if d > 1.e-12 else 'harmful' if d < -1.e-12 else 'neutral'
            for a in ARMS[2:]:
                if row['ranking'][a] != row['ranking']['frozen_exchange']:
                    outcomes[a][direction] += 1
    means = {a: mean(mean(r['scores'][a] for r in b) for b in grouped.values()) for a in ARMS}
    effects = {ref: paired({g: [r['scores']['step_veto'] - r['scores'][ref] for r in b] for g,b in grouped.items()})
               for ref in ('frozen_exchange', 'qrel_veto', 'matched_quota')}
    return {'macro_ndcg10': means, 'step_minus': effects, 'blocked': {a: dict(outcomes[a]) for a in ARMS[2:]}, 'rows': rows}


def execute(args):
    native = read(args.prepared)['rows']
    if len(native) != 883:
        raise ValueError('Expected 883 feature rows')
    fit = [r for r in native if r['panel'] in FIT_PANELS]
    if len(fit) != 450:
        raise ValueError('Expected original 450 discovery questions')
    panels = examples(args, native)
    targets = {r['group'] for rows in panels.values() for r in rows}
    start = perf_counter()
    heads, counts = {}, {}
    for g in sorted(targets):
        heads[g], counts[g] = fit_heads(args.data, [r for r in fit if r['group'] != g])
    fit_seconds = perf_counter() - start
    started = perf_counter()
    locked = frozen_groups(panels, heads)
    cpu_seconds = perf_counter() - started
    hashes = {k: digest(v) for k, v in locked.items()}
    print('Frozen veto rankings', hashes, flush=True)
    result = {p: grades(args.data, rows) for p, rows in locked.items()}
    passed = all(min(x['ci95'][0] for x in result[p]['step_minus'].values()) > 0 for p in ('reserve-242', 'reserve-191')) and min(
        x['point'] for x in result['history-165']['step_minus'].values()) > 0
    for p, s in result.items():
        print(p, s['macro_ndcg10'], s['blocked'], s['step_minus'], flush=True)
    return {'fits': counts, 'fitting_seconds': fit_seconds, 'prediction_cpu_seconds': cpu_seconds,
            'rank_sha256': hashes, 'passes': passed, 'panels': result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ('prepared', 'data', 'old-panels', 'history', 'output'):
        parser.add_argument('--' + k, type=Path, required=True)
    a = parser.parse_args()
    if a.output.exists():
        parser.error('Use a fresh output path')
    write(a.output, execute(a))


if __name__ == '__main__':
    main()
