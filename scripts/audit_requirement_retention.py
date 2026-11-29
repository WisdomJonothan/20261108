"""Audit exactly which annotated requirements a RETECO rank edit would displace."""

import argparse
from collections import Counter
from math import log2
from pathlib import Path
from statistics import mean
from time import perf_counter

from coverage_cf_bound import ndcg10, read_qrels, read_steps
from eval_evidence_preview_routing import bootstrap, digest, group_by, read, swap, write


DISCOUNT = [1 / log2(k + 2) for k in range(10)]
POLICIES = ('maintained', 'qrel_oracle', 'step_gain', 'preserve_counts', 'preserve_ids')


def prefix_changes(sets, target, source):
    alternative = swap(sets, target, source)
    changes = []
    for last in range(target + 1, source + 1):
        before = set().union(*sets[:last])
        after = set().union(*alternative[:last])
        changes.append({'depth': last, 'lost': sorted(before - after), 'gained': sorted(after - before)})
    return changes


def action(sets, ranks, target, source, gold, current):
    changes = prefix_changes(sets, target, source)
    score = ndcg10(swap(ranks, target, source), gold)
    numerator = sum((DISCOUNT[x['depth'] - 1] - DISCOUNT[x['depth']]) * (len(x['gained']) - len(x['lost']))
                    for x in changes)
    return {'candidate_rank': source + 1, 'prefixes': changes, 'score': score, 'delta': score - current,
            'discounted_step_gain': numerator,
            'preserves_count': all(len(x['lost']) <= len(x['gained']) for x in changes),
            'preserves_ids': all(not x['lost'] for x in changes)}


def select_actions(actions, base):
    summary = {'maintained': {'rank': None, 'score': base}}
    for arm, key, allowed in (
            ('qrel_oracle', 'delta', actions), ('step_gain', 'discounted_step_gain', actions),
            ('preserve_counts', 'discounted_step_gain', [a for a in actions if a['preserves_count']]),
            ('preserve_ids', 'discounted_step_gain', [a for a in actions if a['preserves_ids']])):
        choice = max(allowed, key=lambda x: x[key], default=None)
        summary[arm] = {'rank': choice['candidate_rank'], 'score': choice['score']} if choice and choice[key] > 1.e-12 else summary['maintained']
    return summary


def scope_summary(rows, slot):
    groups = group_by(rows)
    counts = Counter()
    use = {arm: Counter() for arm in POLICIES}
    for row in rows:
        base = row['score']
        for x in row['slots'][slot]['actions']:
            result = 'beneficial' if x['delta'] > 1.e-12 else 'harmful' if x['delta'] < -1.e-12 else 'neutral'
            counts[result] += 1
            if not x['preserves_count']:
                counts['counts_block_' + result] += 1
            if not x['preserves_ids']:
                counts['ids_block_' + result] += 1
            if not x['preserves_ids'] and x['preserves_count']:
                counts['identity_only_block_' + result] += 1
        for arm, outcome in row['slots'][slot]['policies'].items():
            if outcome['rank'] is not None:
                use[arm]['swaps'] += 1
                if outcome['score'] > base + 1.e-12:
                    use[arm]['helped'] += 1
                if outcome['score'] < base - 1.e-12:
                    use[arm]['harmed'] += 1
    macro = {arm: mean(mean(r['slots'][slot]['policies'][arm]['score'] for r in batch)
                       for batch in groups.values()) for arm in POLICIES}
    effect = bootstrap({g: [r['slots'][slot]['policies']['preserve_ids']['score'] -
                            r['slots'][slot]['policies']['preserve_counts']['score'] for r in batch]
                        for g, batch in groups.items()})
    return {'macro_ndcg10': macro, 'action_counts': dict(counts), 'selected': {k: dict(v) for k, v in use.items()},
            'identity_minus_count': effect}


def observed(rows, archive):
    key = {(x['group'], x['qid']): x for x in rows}
    results = {}
    for panel, panel_result in archive['results'].items():
        picked = []
        for r in panel_result['per_query']:
            row = key[r['group'], r['qid']]
            baseline, learned = r['rankings']['current'], r['rankings']['joint']
            if row['base'] != baseline:
                raise ValueError('Baseline drift in the exact learned exchange audit')
            index = baseline.index(learned[0])
            old = row['score']
            if abs(old - r['scores']['current']) > 1.e-10:
                raise ValueError('Score drift')
            chosen = row['slots']['rank_one']['actions'][index - 1] if index else None
            edited = r['scores']['joint']
            if chosen and (learned != swap(baseline, 0, index) or abs(chosen['score'] - edited) > 1.e-10):
                raise ValueError('Rank-one swap archive changed')
            picked.append({'group': r['group'], 'qid': r['qid'], 'base': old, 'original_exchange': edited,
                           'counts': edited if chosen and chosen['preserves_count'] else old,
                           'identity': edited if chosen and chosen['preserves_ids'] else old,
                           'chosen': chosen['candidate_rank'] if chosen else None,
                           'counts_block': bool(chosen and not chosen['preserves_count']),
                           'identity_block': bool(chosen and not chosen['preserves_ids'])})
        groups = group_by(picked)
        counts = Counter()
        for x in picked:
            if x['chosen'] is None:
                continue
            d = x['original_exchange'] - x['base']
            label = 'helpful' if d > 1.e-12 else 'harmful' if d < -1.e-12 else 'neutral'
            counts[label] += 1
            if x['counts_block']:
                counts['count_block_' + label] += 1
            if x['identity_block']:
                counts['identity_block_' + label] += 1
        results[panel] = {'counts': dict(counts), 'macro': {a: mean(mean(x[a] for x in g) for g in groups.values())
                          for a in ('base', 'original_exchange', 'counts', 'identity')}, 'rows': picked}
    return results


def execute(args):
    start = perf_counter()
    old = [r for p in args.inputs for r in read(p)['per_query']]
    fixed = [{'group': r['domain'], 'qid': r['qid'], 'panel': r['panel'], 'base': r['current']} for r in old]
    if len(fixed) != 883 or len({(r['group'], r['qid']) for r in fixed}) != 883 or any(len(set(r['base'])) != 10 for r in fixed):
        raise ValueError('Expected the exact 883 archived top tens')
    fixed_hash = digest(fixed)
    print('Locked candidate digest', fixed_hash, flush=True)
    rows, label_agreement = [], Counter()
    for domain, topics in group_by(fixed).items():
        qrels = read_qrels(args.data / domain / 'qrels_train.txt')
        step_qrels = read_steps(args.data / domain / 'qrels_steps_train.txt')
        for r in topics:
            qid, base = r['qid'], r['base']
            gold, steps = qrels[qid], step_qrels.get(qid, {})
            sets = [{s for s, docs in steps.items() if doc in docs} for doc in base[:4]]
            current = ndcg10(base, gold)
            heads = {}
            for name, i in (('rank_one', 0), ('rank_two', 1)):
                candidates = [action(sets, base, i, j, gold, current) for j in range(i + 1, 4)]
                heads[name] = {'actions': candidates, 'policies': select_actions(candidates, current)}
            for d, ids in zip(base[:4], sets):
                if steps:
                    label_agreement[f'qrel_{int(d in gold)}_has_step_{int(bool(ids))}'] += 1
            rows.append(r | {'step_count': len(steps), 'head_steps': [sorted(x) for x in sets],
                             'score': current, 'relevant_ids': [d for d in base[:4] if d in gold], 'n_qrels': len(gold),
                             'slots': heads})
    audited = observed(rows, read(args.predictions))
    summaries = {k: scope_summary(rows, k) for k in ('rank_one', 'rank_two')}
    print('Step annotations', sum(bool(r['step_count']) for r in rows), 'agreement', dict(label_agreement), flush=True)
    for slot, s in summaries.items():
        print(slot, s, flush=True)
    for panel, s in audited.items():
        print(panel, s['counts'], s['macro'], flush=True)
    return {'input_sha256': fixed_hash, 'source_counts': dict(label_agreement),
            'annotated_topics': sum(bool(r['step_count']) for r in rows),
            'topics': len(rows), 'summaries': summaries, 'observed': audited, 'rows': rows,
            'seconds': perf_counter() - start}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inputs', nargs=3, type=Path, required=True)
    for k in ('data', 'predictions', 'output'):
        p.add_argument('--' + k, type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        p.error('Use a fresh output path')
    write(a.output, execute(a))


if __name__ == '__main__':
    main()
