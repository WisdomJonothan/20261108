"""Freeze text-reader swaps and grade the registered controls and action quotas."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.metrics import roc_auc_score

from check_head_release import label_bank
from coverage_cf_bound import read_steps
from ir_metrics import ndcg_at_k
from replay_first_nomination import coverage, exact_swap, fit_nomination, nomination_features, predict
from replay_head_release import aggregate, choose_order
from replay_independent_evidence_tail import digest, qrels, read, write
from replay_same_ten_discount import DISCOUNTS, evaluate_logit, grouped_effect, native_inputs
from train_text_swap import HELD_GROUPS


ARMS = ('uniform', 'score_only', 'support', 'gain')
MODES = ('fixed_queries', 'same_count')


def key(row):
    return row['domain'], row['qid']


def checked_index(packet):
    rows = packet['rows']
    if digest(rows) != packet['row_sha256'] or len({key(r) for r in rows}) != len(rows):
        raise ValueError('The scored text archive changed or contains repeated topics')
    return {key(r): r for r in rows}


def freeze(args):
    start = perf_counter()
    fitted_archive = read(args.reference)
    text_banks = {a: read(getattr(args, a)) for a in ('support', 'gain')}
    text = {a: checked_index(v) for a, v in text_banks.items()}
    if text['support'].keys() != text['gain'].keys():
        raise ValueError('The two text policies must score the same questions')
    native, provenance = native_inputs(argparse.Namespace(archive_dir=args.archive))
    fit = [r for r in native if r['size'] == 450]
    encoded = {key(r): nomination_features(r) for r in native}
    labels = qrels(args.data, fit)
    models = {str(i): fit_nomination([r for r in fit if r['domain'] not in group], labels, encoded)
              for i, group in enumerate(HELD_GROUPS)}
    models['transfer'] = fit_nomination(fit, labels, encoded)
    old = {key(r): r for group in fitted_archive['rows'].values() for r in group}
    base_cost = None
    if args.external:
        scored = read(args.external)
        source = [r | {'size': 'external'} for r in scored['rows']]
        encoded = {key(r): nomination_features(r) for r in source}
        base_cost = {k: v for k, v in scored.items() if k != 'rows'}
    else:
        source = native
    if set(text['support']) != {key(r) for r in source}:
        raise ValueError('Text model scores do not cover the exact evaluation population')
    output = defaultdict(list)
    for row in source:
        topic = key(row)
        fold = 'transfer' if args.external else next(str(i) for i, group in enumerate(HELD_GROUPS)
                                                    if row['domain'] in group)
        features = encoded[topic]
        if args.external:
            order = choose_order(features[3], fitted_archive['frozen_nominator'])
        else:
            reference = old[topic]
            nominee = reference['nominations']['uniform']
            order = [nominee, 0] if reference['proposed_by_original'] else [0, nominee]
            order.extend(i for i in range(10) if i not in order)
        model = models[fold]
        legacy = predict(row, model, features, order)
        packed = {k: legacy[k] for k in ('domain', 'qid', 'current', 'proposed_by_original')}
        packed['nominations'] = {'uniform': legacy['nominations']['uniform'],
                                  'score_only': legacy['nominations']['marginal']}
        packed['priorities'] = {'uniform': legacy['priorities']['uniform'],
                                'score_only': legacy['priorities']['marginal']}
        inverse = float(np.clip(evaluate_logit(features[0], model['idcg_inverse']), 0, 1))
        for arm in ('support', 'gain'):
            scores = text[arm][topic]
            if scores['current'] != row['current']:
                raise ValueError('The ten candidate IDs changed')
            values = np.asarray(scores['gain']) * (DISCOUNTS[0] - DISCOUNTS[1:]) * inverse
            nominee = int(values.argmax())+1
            packed['nominations'][arm] = nominee
            packed['priorities'][arm] = float(values[nominee-1])
        output[str(row['size'])].append(packed)
    for group in output.values():
        domains = defaultdict(list)
        for row in group:
            domains[row['domain']].append(row)
        for members in domains.values():
            count = sum(r['proposed_by_original'] for r in members)
            for row in members:
                row['same_count'] = dict.fromkeys(ARMS, False)
            for arm in ARMS:
                ordered = sorted(members, key=lambda r: (-r['priorities'][arm], r['qid']))
                for row in ordered[:count]:
                    row['same_count'][arm] = True
    profiles = {a: text_banks[a]['profiles'] for a in text_banks}
    bias = {a: float(np.mean([np.mean(np.prod(v['forward_reverse'], axis=-1) > 0)
                             for v in text_banks[a]['rows']])) for a in text_banks}
    write(args.output, {'rows': output, 'rank_sha256': digest(output), 'source_scores': provenance,
                        'text_row_sha256': {a: v['row_sha256'] for a, v in text_banks.items()},
                        'text_profiles': profiles, 'orientation_disagreement_rate': bias,
                        'text_driver_seconds': {a: b['driver_seconds'] for a, b in text_banks.items()},
                        'base_cost': base_cost, 'dataset': 'musique' if args.external else 'reteco',
                        'fit_and_predict_cpu_seconds': perf_counter()-start})
    print('Rankings frozen', digest(output), {k: len(v) for k, v in output.items()}, flush=True)


def panel_grade(rows, labels, steps, *, arms=ARMS, contrasts=None, agreement=('gain', 'support')):
    if contrasts is None:
        contrasts = (('gain', 'support'), ('gain', 'score_only'),
                     ('gain', 'uniform'), ('support', 'uniform'), ('score_only', 'uniform'))
    original, start_recall = defaultdict(list), defaultdict(list)
    scores = {m: {a: defaultdict(list) for a in arms} for m in MODES}
    recalls = {m: {a: defaultdict(list) for a in arms} for m in MODES}
    effects = {m: defaultdict(lambda: defaultdict(lambda: defaultdict(list))) for m in MODES}
    counts = {m: {a: Counter() for a in arms} for m in MODES}
    domain_counts = defaultdict(Counter)
    repairable = Counter()
    choice_accuracy = {a: Counter() for a in arms}
    detection = {a: defaultdict(list) for a in arms}
    same_nominees = Counter()
    for row in rows:
        d, q = key(row)
        ids, gold = row['current'], labels[d, q]
        before = ndcg_at_k(ids, gold, 10)
        original[d].append(before)
        supports = list(steps.get((d, q), {}).values()) if steps is not None else [{doc} for doc in gold]
        if supports:
            start_recall[d].append(coverage(ids, supports))
        action = {a: exact_swap(ids, row['nominations'][a], gold, before) for a in arms}
        possible = ids[0] not in gold and bool(set(ids[1:]) & gold)
        repairable.update(questions=1, repairable=possible,
                          in_fixed_mask=possible and row['proposed_by_original'])
        same_nominees.update(text_agree=row['nominations'][agreement[0]] == row['nominations'][agreement[1]])
        for arm in arms:
            detection[arm][d].append((int(possible), row['priorities'][arm]))
            choice_accuracy[arm].update(repairable_queries=possible,
                                        useful_nominee=possible and action[arm][1] > 1e-12)
        src = q.rsplit('_', 1)[0] if steps is not None else q
        changes = {m: {} for m in MODES}
        domain_counts[d].update(questions=1, old_edits=row['proposed_by_original'])
        for mode in MODES:
            for arm in arms:
                apply = row['proposed_by_original'] if mode == 'fixed_queries' else row['same_count'][arm]
                ranking, delta = action[arm]
                delta = delta if apply else 0.
                changes[mode][arm] = delta
                scores[mode][arm][d].append(before+delta)
                if supports:
                    recalls[mode][arm][d].append(coverage(ranking if apply else ids, supports))
                counts[mode][arm].update(edits=apply, beneficial=delta > 1e-12, harmful=delta < -1e-12,
                                         neutral=apply and abs(delta) <= 1e-12,
                                         repairable_activated=apply and possible)
                effects[mode][arm+'_vs_current'][d][src].append(delta)
                if mode == 'same_count':
                    domain_counts[d].update({arm: apply})
            for arm, reference in contrasts:
                effects[mode][arm+'_vs_'+reference][d][src].append(
                    changes[mode][arm]-changes[mode][reference])
    if any(v[a] != v['old_edits'] for v in domain_counts.values() for a in arms):
        raise ValueError('The action budgets do not match')
    for mode in MODES:
        for arm in arms:
            value = counts[mode][arm]
            value['repairable_query_recall'] = (value['repairable_activated']/repairable['repairable']
                                                 if repairable['repairable'] else 0.)
    aucs = {}
    for arm, bank in detection.items():
        aucs[arm] = {}
        for domain, observations in bank.items():
            y, values = zip(*observations)
            if len(set(y)) == 2:
                aucs[arm][domain] = float(roc_auc_score(y, values))
    return {'queries': len(rows), 'original_ndcg': aggregate(original),
            'original_evidence_recall2': aggregate(start_recall) if start_recall else None,
            'repairable': repairable, 'nomination_counts': choice_accuracy,
            'text_same_nominee': same_nominees['text_agree'], 'repairability_auc_per_domain': aucs,
            'per_domain_counts': domain_counts, 'modes': {
                m: {'scores': {a: aggregate(v) for a, v in scores[m].items()},
                    'evidence_recall2': {a: aggregate(v) if v else None for a, v in recalls[m].items()},
                    'counts': counts[m], 'effects': {k: grouped_effect(v) for k, v in effects[m].items()}}
                for m in MODES}}


def grade(args):
    bank = read(args.ranks)
    if digest(bank['rows']) != bank['rank_sha256']:
        raise ValueError('The frozen rankings changed')
    rows = [r for group in bank['rows'].values() for r in group]
    labels = label_bank(rows, args.data, args.external, bank['dataset'])
    steps = None
    if args.data:
        step_files = {d: read_steps(args.data/d/'qrels_steps_train.txt') for d in {r['domain'] for r in rows}}
        steps = {key(r): step_files[r['domain']].get(r['qid'], {}) for r in rows}
    panels = {k: panel_grade(v, labels, steps) for k, v in bank['rows'].items()}
    out = {k: v for k, v in bank.items() if k != 'rows'}
    out.update(panels=panels, independent_ndcg_check=True)
    write(args.output, out)
    for name, values in panels.items():
        print(name, round(values['original_ndcg'], 6),
              {m: {a: round(s, 6) for a, s in v['scores'].items()} for m, v in values['modes'].items()},
              flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    modes = cli.add_subparsers(dest='mode', required=True)
    rank = modes.add_parser('rank')
    for name in ('archive', 'data', 'reference', 'support', 'gain'):
        rank.add_argument('--'+name, required=True, type=Path)
    rank.add_argument('--external', type=Path)
    assess = modes.add_parser('grade')
    assess.add_argument('--ranks', type=Path, required=True)
    assess.add_argument('--data', type=Path)
    assess.add_argument('--external', type=Path)
    for p in (rank, assess):
        p.add_argument('--output', required=True, type=Path)
    args = cli.parse_args()
    if args.output.exists():
        cli.error('Use a fresh output file')
    (freeze if args.mode == 'rank' else grade)(args)


if __name__ == '__main__':
    main()
