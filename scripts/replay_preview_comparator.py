"""Fit a displacement comparator on frozen top-three nominations and fixed budgets."""

import argparse
from pathlib import Path
from statistics import mean

import numpy as np
from sklearn.linear_model import Ridge

from eval_evidence_preview_routing import (
    DEPTH, FIT_PANELS, HEAD, HOLDOUT_PANELS, INCUMBENT, bootstrap, digest, group_by,
    labels_native, ndcg10, plan, read, swap, write,
)


ARMS = ('raw', 'calibrated', 'head_conditioned')
SCHEDULES = ('random_expected', 'gap')


def candidates(row):
    raw = np.asarray(row['raw'])
    score = (raw - raw.mean()) / max(float(raw.std()), 1e-8)
    matrix = np.asarray(row['coverage'])
    others = matrix[[0, 2, 3], 1:].max(axis=0)
    exclusive = np.maximum(matrix[:, 1:] - others, 0.).mean(axis=1)
    clauses = matrix[:, 1:].mean(axis=1)
    tail = sorted(range(HEAD, DEPTH), key=lambda i: -raw[i])[:3]
    features = [[score[i] - score[INCUMBENT], np.log2(i+2) - np.log2(INCUMBENT+2),
                 matrix[i, 0] - matrix[INCUMBENT, 0], clauses[i] - clauses[INCUMBENT],
                 exclusive[i] - exclusive[INCUMBENT]] for i in tail]
    return tail, np.asarray(features)


def fit(rows, labels):
    grouped = group_by(rows)
    features, changes, weights = [], [], []
    for group, batch in grouped.items():
        for row in batch:
            candidate_ids, x = candidates(row)
            base = row['base']
            rel = labels[(group, row['qid'])]
            before = ndcg10(base, rel)
            for item, i in zip(x, candidate_ids):
                features.append(item)
                changes.append(ndcg10(swap(base, INCUMBENT, i), rel) - before)
                weights.append(1 / (len(batch) * len(x)))
    x = np.asarray(features)
    weights = np.asarray(weights)
    weights /= weights.mean()
    center = np.average(x, axis=0, weights=weights)
    scale = np.sqrt(np.average((x - center) ** 2, axis=0, weights=weights)).clip(min=1e-8)
    z = (x - center) / scale
    return center, scale, (Ridge(alpha=10).fit(z[:, :-1], changes, sample_weight=weights),
                           Ridge(alpha=10).fit(z, changes, sample_weight=weights))


def ranking(rows, train, labels):
    reference = plan(rows, [], {})
    for domain, batch in group_by(reference['rows']).items():
        model_train = [r for r in train if r['group'] != domain]
        center, scale, (plain, context) = fit(model_train, labels)
        for row in batch:
            tail, x = candidates(row)
            z = (x-center)/scale
            estimates = {'calibrated': plain.predict(z[:, :-1]), 'head_conditioned': context.predict(z)}
            row['comparisons'] = {'current': row['base'], 'raw': row['actor']}
            row['predicted_gain'] = {}
            for arm, predicted in estimates.items():
                winner = int(np.argmax(predicted))
                row['predicted_gain'][arm] = predicted.tolist()
                row['comparisons'][arm] = (swap(row['base'], INCUMBENT, tail[winner])
                                           if predicted[winner] > 0 else row['base'])
            row['nominees'] = [row['base'][i] for i in tail]
    return reference['rows']


def evaluate(rows, labels):
    groups = group_by(rows)
    for row in rows:
        key = row['group'], row['qid']
        exact = {arm: ndcg10(order, labels[key]) for arm, order in row['comparisons'].items()}
        before = exact['current']
        row['scores'] = {schedule: {'current': before} for schedule in SCHEDULES}
        for arm in ARMS:
            row['scores']['gap'][arm] = exact[arm] if row['selected']['gap'] else before
            row['scores']['random_expected'][arm] = before + row['random_probability']*(exact[arm]-before)
    macro, effects = {}, {}
    for schedule in SCHEDULES:
        macro[schedule] = {arm: mean(mean(r['scores'][schedule][arm] for r in batch) for batch in groups.values())
                           for arm in ('current', *ARMS)}
        effects[schedule] = {f'{a}_minus_{b}': bootstrap({
            g: [r['scores'][schedule][a] - r['scores'][schedule][b] for r in batch] for g, batch in groups.items()})
            for a,b in (('calibrated', 'raw'), ('head_conditioned', 'calibrated'), ('head_conditioned', 'current'))}
    output = [{k: r[k] for k in ('group', 'qid', 'nominees', 'comparisons', 'predicted_gain', 'scores')}
               | {'gap_selected': r['selected']['gap'], 'random_probability': r['random_probability']} for r in rows]
    return {'macro': macro, 'contrasts': effects, 'per_query': output,
            'proposals': {a: sum(r['comparisons'][a] != r['comparisons']['current'] for r in rows) for a in ARMS}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for path in ('prepared', 'data', 'output'):
        parser.add_argument(f'--{path}', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Use a fresh output path')
    native = read(args.prepared)
    if native['dataset'] != 'reteco_train':
        parser.error('Use the native training archive')
    rows = native['rows']
    train = [r for r in rows if r['panel'] in FIT_PANELS]
    train_labels = labels_native(args.data, train)
    locked = {p: ranking([r for r in rows if r['panel'] == p], train, train_labels) for p in HOLDOUT_PANELS}
    signatures = {p: digest([(r['group'], r['qid'], r['comparisons'], r['selected']['gap'], r['random_probability'])
                             for r in test]) for p,test in locked.items()}
    print('Frozen comparator hashes', signatures, flush=True)
    reports = {p: evaluate(test, labels_native(args.data, test)) for p, test in locked.items()}
    for p, report in reports.items():
        print(p, report['macro'], 'proposals', report['proposals'], flush=True)
    write(args.output, {'rank_hashes': signatures, 'reports': reports})


if __name__ == '__main__':
    main()
