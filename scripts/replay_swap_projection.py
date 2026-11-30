"""Freeze and grade the registered reversal and frozen-state exchange probes."""

import argparse
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from check_head_release import label_bank
from coverage_cf_bound import read_steps
from probe_reranker_state import (fit as fit_probe, predict as predict_probe, state_bank,
                                  fit_centered, predict_centered)
from replay_first_nomination import fit_nomination, nomination_features, predict as predict_scalar
from replay_head_release import choose_order
from replay_independent_evidence_tail import digest, qrels, read, write
from replay_same_ten_discount import DISCOUNTS, evaluate_logit
from replay_text_swap import panel_grade
from train_text_swap import HELD_GROUPS


STRONG = ('uniform', 'score_marginal', 'score_pair', 'full_pair', 'null_pair', 'shuffled_pair', 'null_point')
WEAK = ('paired_probability', 'paired_logit', 'projected_probability', 'projected_logit')
CENTERED = ('global_centered_pair', 'within_pair', 'within_shuffled_pair', 'within_point')


def key(row):
    return row['domain'], row['qid']


def serializable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {k: serializable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [serializable(v) for v in value]
    return value


def weak_scores(args, rows):
    result, costs = {}, {}
    for variant in ('paired', 'projected'):
        path = getattr(args, variant)
        if path is None:
            continue
        content = read(path)
        if digest(content['rows']) != content['row_sha256']:
            raise ValueError('The paired-reader score bank changed')
        indexed = {key(r): r for r in content['rows']}
        if indexed.keys() != {key(r) for r in rows}:
            raise ValueError('The paired-reader population differs from the frozen state manifest')
        for row in rows:
            if indexed[key(row)]['current'] != row['current']:
                raise ValueError('The paired reader uses a different candidate list')
        for view in ('probability', 'logit'):
            result[variant+'_'+view] = {k: np.asarray(r[view+'_gain']) for k, r in indexed.items()}
        costs[variant] = {k: v for k, v in content.items() if k != 'rows'}
    if bool(args.paired) != bool(args.projected):
        raise ValueError('Include both paired-reader objectives in a full comparison')
    return result, costs


def freeze(args):
    begun = perf_counter()
    meta, banks, audit = state_bank(args.states)
    rows = meta['rows']
    encoded = {key(r): nomination_features(r) for r in rows}
    weak, weak_cost = weak_scores(args, rows)
    arms = STRONG+WEAK if weak else STRONG
    if args.centered:
        arms += CENTERED
    fitted, old_rows = {}, {}
    if args.native_fitted:
        native = read(args.native_fitted)
        if digest(native['fitted']) != native['fit_sha256']:
            raise ValueError('The native frozen fits changed')
        if audit['classifier_weight_sha256'] != native['state_projection']['classifier_weight_sha256']:
            raise ValueError('The scalar classifier differs from the native fit')
        fitted = native['fitted']
        proposer = native['frozen_nominator']
    else:
        if meta['dataset'] != 'reteco' or len(rows) != 883 or args.data is None:
            raise ValueError('Native fitting requires the original 883 lists and training qrels')
        fit_rows = [r for r in rows if r['size'] == 450]
        labels = qrels(args.data, fit_rows)
        cached = read(args.native_cache) if args.native_cache else None
        if cached and (digest(cached['fitted']) != cached['fit_sha256'] or
                       cached['state_projection']['classifier_weight_sha256'] != audit['classifier_weight_sha256']):
            raise ValueError('The cached native models or scalar classifier changed')
        for name, group in [(str(i), g) for i, g in enumerate(HELD_GROUPS)]+[('transfer', ())]:
            fit = [r for r in fit_rows if r['domain'] not in group]
            if cached and cached['fitted'][name]['probe']['fit_topic_sha256'] != digest([key(r) for r in fit]):
                raise ValueError('The cached fit uses a different whole-domain exclusion')
            with threadpool_limits(limits=3):
                fitted[name] = cached['fitted'][name] if cached else {
                    'probe': fit_probe(fit, labels, banks), 'scalar': fit_nomination(fit, labels, encoded)}
                if args.centered:
                    fitted[name]['centered'] = fit_centered(fit, labels, banks,
                                                          fitted[name]['probe']['pcas']['null'])
            print('State probes fitted', name, len(fit), flush=True)
        original = read(args.reference)
        old_rows = {key(r): r for group in original['rows'].values() for r in group}
        proposer = original['frozen_nominator']
    cohorts = defaultdict(list)
    for row in rows:
        if args.native_fitted:
            fold = 'transfer'
            old_order = choose_order(encoded[key(row)][3], proposer)
        else:
            fold = next(str(i) for i, group in enumerate(HELD_GROUPS) if row['domain'] in group)
            original = old_rows[key(row)]
            candidate = original['nominations']['uniform']
            old_order = [candidate, 0] if original['proposed_by_original'] else [0, candidate]
            old_order.extend(i for i in range(10) if i not in old_order)
        model = fitted[fold]
        baseline = predict_scalar(row, model['scalar'], encoded[key(row)], old_order)
        inverse = float(np.clip(evaluate_logit(encoded[key(row)][0], model['scalar']['idcg_inverse']), 0, 1))
        values = predict_probe(row, banks, model['probe'])
        if args.centered:
            values.update(predict_centered(row, banks, model['centered']))
        values.update({a: bank[key(row)] for a, bank in weak.items()})
        output = {k: baseline[k] for k in ('domain', 'qid', 'current', 'proposed_by_original')}
        output['nominations'] = {'uniform': baseline['nominations']['uniform'],
                                 'score_marginal': baseline['nominations']['marginal']}
        output['priorities'] = {'uniform': baseline['priorities']['uniform'],
                               'score_marginal': baseline['priorities']['marginal']}
        for arm, signed in values.items():
            utilities = signed*(DISCOUNTS[0]-DISCOUNTS[1:])*inverse
            choice = int(utilities.argmax())+1
            output['nominations'][arm] = choice
            output['priorities'][arm] = float(utilities[choice-1])
        cohorts[str(row['size'])].append(output)
    for group in cohorts.values():
        domains = defaultdict(list)
        for row in group:
            domains[row['domain']].append(row)
        for members in domains.values():
            count = sum(r['proposed_by_original'] for r in members)
            for row in members:
                row['same_count'] = dict.fromkeys(arms, False)
            for arm in arms:
                ordered = sorted(members, key=lambda r: (-r['priorities'][arm], r['qid']))
                for row in ordered[:count]:
                    row['same_count'][arm] = True
    fitted = serializable(fitted)
    write(args.output, {'rows': cohorts, 'rank_sha256': digest(cohorts), 'arms': arms,
                        'fitted': fitted, 'fit_sha256': digest(fitted), 'frozen_nominator': proposer,
                        'state_projection': audit, 'state_metadata': {k: v for k, v in meta.items() if k != 'rows'},
                        'weak_cost': weak_cost, 'dataset': meta['dataset'],
                        'fit_and_predict_seconds': perf_counter()-begun})
    print('Rankings frozen', digest(cohorts), {k: len(v) for k, v in cohorts.items()}, flush=True)


def grade(args):
    bank = read(args.ranks)
    if digest(bank['rows']) != bank['rank_sha256']:
        raise ValueError('Frozen choices changed')
    rows = [r for group in bank['rows'].values() for r in group]
    labels = label_bank(rows, args.data, args.external, bank['dataset'])
    steps = None
    if args.data:
        source = {d: read_steps(args.data/d/'qrels_steps_train.txt') for d in {r['domain'] for r in rows}}
        steps = {key(r): source[r['domain']].get(r['qid'], {}) for r in rows}
    arms = tuple(bank['arms'])
    contrasts = [(a, 'uniform') for a in arms if a != 'uniform']
    contrasts += [('null_pair', a) for a in ('score_pair', 'score_marginal', 'shuffled_pair', 'null_point', 'full_pair')]
    if 'projected_logit' in arms:
        contrasts += [('projected_logit', a) for a in ('paired_probability', 'paired_logit',
                                                      'projected_probability', 'score_marginal')]
    if 'within_pair' in arms:
        contrasts += [('within_pair', a) for a in ('global_centered_pair', 'null_pair',
                                                  'within_shuffled_pair', 'within_point', 'score_marginal')]
    panels = {k: panel_grade(v, labels, steps, arms=arms, contrasts=contrasts,
                             agreement=('null_pair', 'score_pair')) for k, v in bank['rows'].items()}
    summaries = {name: {'fit_questions': m['probe']['fit_questions'], 'domains': m['probe']['domains'],
                       'fit_topic_sha256': m['probe']['fit_topic_sha256'],
                       'pair_iterations': {a: p['iterations'] for a, p in m['probe']['models'].items()},
                       'pca_singular_values': {a: p['singular'] for a, p in m['probe']['pcas'].items()}}
                 for name, m in bank['fitted'].items()}
    out = {k: v for k, v in bank.items() if k not in ('rows', 'fitted', 'frozen_nominator')}
    if 'within_pair' in arms:
        out['centering_audit'] = {k: v['centered']['retained_within_variance'] for k, v in bank['fitted'].items()}
    write(args.output, out | {'panels': panels, 'fitted_summary': summaries, 'independent_ndcg_check': True})
    for name, value in panels.items():
        print(name, round(value['original_ndcg'], 6),
              {m: {a: round(s, 6) for a, s in v['scores'].items()} for m, v in value['modes'].items()}, flush=True)


def augment(args):
    bank = read(args.ranks)
    if digest(bank['rows']) != bank['rank_sha256'] or tuple(bank['arms']) != STRONG:
        raise ValueError('Expected the frozen strong-only ranking bank')
    metadata = read(args.states)
    raw = {key(r): r for r in metadata['rows']}
    weak, cost = weak_scores(args, metadata['rows'])
    if len(weak) != len(WEAK):
        raise ValueError('All four reversal views are required')
    for group in bank['rows'].values():
        domains = defaultdict(list)
        for row in group:
            domains[row['domain']].append(row)
            fold = next(str(i) for i, held in enumerate(HELD_GROUPS) if row['domain'] in held)
            features = nomination_features(raw[key(row)])
            scalar = bank['fitted'][fold]['scalar']
            inverse = float(np.clip(evaluate_logit(features[0], scalar['idcg_inverse']), 0, 1))
            for arm, values in weak.items():
                utility = values[key(row)]*(DISCOUNTS[0]-DISCOUNTS[1:])*inverse
                slot = int(utility.argmax())+1
                row['nominations'][arm] = slot
                row['priorities'][arm] = float(utility[slot-1])
                row['same_count'][arm] = False
        for members in domains.values():
            count = sum(r['proposed_by_original'] for r in members)
            for arm in WEAK:
                ordered = sorted(members, key=lambda r: (-r['priorities'][arm], r['qid']))
                for row in ordered[:count]:
                    row['same_count'][arm] = True
    bank.update(source_strong_rank_sha256=bank['rank_sha256'], rank_sha256=digest(bank['rows']),
                weak_cost=cost, arms=STRONG+WEAK)
    write(args.output, bank)
    print('Complete ranking matrix frozen', bank['rank_sha256'], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    rank = commands.add_parser('rank')
    rank.add_argument('--states', required=True, type=Path)
    rank.add_argument('--reference', type=Path)
    rank.add_argument('--native-fitted', type=Path)
    rank.add_argument('--native-cache', type=Path)
    rank.add_argument('--centered', action='store_true')
    rank.add_argument('--data', type=Path)
    rank.add_argument('--paired', type=Path)
    rank.add_argument('--projected', type=Path)
    assessment = commands.add_parser('grade')
    assessment.add_argument('--ranks', type=Path, required=True)
    assessment.add_argument('--data', type=Path)
    assessment.add_argument('--external', type=Path)
    combine = commands.add_parser('augment')
    for name in ('ranks', 'states', 'paired', 'projected'):
        combine.add_argument('--'+name, required=True, type=Path)
    for p in (rank, assessment, combine):
        p.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Use a fresh output')
    with threadpool_limits(limits=3):
        {'rank': freeze, 'grade': grade, 'augment': augment}[args.command](args)


if __name__ == '__main__':
    main()
