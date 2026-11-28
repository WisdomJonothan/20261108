"""Test whether contrasting real questions helps choose the first result."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from math import isfinite
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from eval_event_date_windows import write_gz
from replay_anchor_cap import z
from replay_conditional_rank_fusion import key, labels, measure, rank_feature
from replay_contrastive_evidence_admission import read
from replay_incumbent_evidence import effect, macro


PANELS = {'initial-186': 186, 'confirm-155': 155, 'reserve-109': 109,
          'reserve-242': 242, 'reserve-191': 191}
FOILS = ('near', 'distant')
METRIC_ARMS = ('current', 'direct', *FOILS)
HEAD = 4


def digest(rows):
    return hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()


def input_sets(paths):
    rows = [r for path in paths for r in read(path)['per_query']]
    panels = Counter(r['panel'] for r in rows)
    if any(PANELS[p] != size for p, size in panels.items()) or len({key(r) for r in rows}) != len(rows):
        raise ValueError('Expected complete, disjoint panels')
    return rows


def select_foils(rows, bank):
    vectors = TfidfVectorizer(ngram_range=(1, 2), stop_words='english', sublinear_tf=True)
    matrix = vectors.fit_transform([r['query'] for r in bank])
    targets = vectors.transform([r['query'] for r in rows])
    similarities = (targets @ matrix.T).toarray()
    for row, values in zip(rows, similarities, strict=True):
        source = row['qid'].split('_', 1)[0]
        eligible = [i for i, r in enumerate(bank) if r['panel'] != row['panel']
                    and source != r['qid'].split('_', 1)[0] and row['query'] != r['query']]
        ordered = sorted(eligible, key=lambda i: (-values[i], bank[i]['qid']))
        if len(ordered) < 2 or values[ordered[0]] <= values[ordered[-1]]:
            yield row, {}
            continue
        nearest = ordered[0]
        target_words = len(bank[nearest]['query'].split())
        farthest = min(ordered[len(ordered)//2:],
                       key=lambda i: (abs(len(bank[i]['query'].split())-target_words),
                                      values[i], bank[i]['qid']))
        if values[nearest] == values[farthest]:
            yield row, {}
            continue
        yield row, {view: {'qid': bank[i]['qid'], 'text': bank[i]['query'], 'similarity': float(values[i]),
                           'panel': bank[i]['panel']}
                    for view, i in zip(FOILS, (nearest, farthest), strict=True)}


def prepare(args):
    bank = input_sets(args.bank)
    target = set(args.panels)
    if set(PANELS) != {r['panel'] for r in bank}:
        raise ValueError('Use all five panels as the text bank and explicitly name the target panels')
    groups = defaultdict(list)
    for row in bank:
        groups[row['domain']].append(row)
    rows, prompts = [], []
    for group in groups.values():
        topics = [r for r in group if r['panel'] in target]
        if not topics:
            continue
        for row, foils in select_foils(topics, group):
            current = row['current']
            head = current[:HEAD]
            excerpts = dict(zip(row['docs'], row['excerpts'], strict=True))
            base = {k: row[k] for k in ('domain', 'qid', 'panel', 'current', 'prior_score')}
            rows.append(base | {'foils': {f: {k:v for k,v in choice.items() if k != 'text'}
                                          for f,choice in foils.items()}})
            for foil, chosen in foils.items():
                prompts.append(base | {'view': foil, 'foil_qid': chosen['qid'], 'docs': head, 'sources': [],
                                       'query': chosen['text'], 'excerpts': [excerpts[d] for d in head]})
    fingerprint = digest(prompts)
    print(len(rows), 'queries;', len(prompts)//2, 'active;', len(prompts)*HEAD, 'pairs;', fingerprint, flush=True)
    write_gz(args.score_inputs, {'queries': len(prompts), 'per_query': prompts})
    return {'input_hash': fingerprint, 'per_query': rows}


def swap(current, values):
    head = current[:HEAD]
    prior = z(rank_feature(head, head))
    idx = int(np.argmax(prior + z(values)))
    order = current.copy()
    order[0], order[idx] = order[idx], order[0]
    return order


def freeze(fixed, originals, foil_scores):
    targets = {key(row) for row in fixed}
    active = {key(row) for row in fixed if row['foils']}
    foil_index = {(key(row), row['view']): row for row in foil_scores}
    if not targets <= originals.keys() or foil_index.keys() != {(k,f) for k in active for f in FOILS}:
        raise ValueError('Score caches and prepared inputs disagree')
    if len(foil_index) != len(foil_scores):
        raise ValueError('Duplicate foil score')
    audit, ranks = [], []
    for row in fixed:
        topic, current = key(row), row['current']
        source = originals[topic]
        if current != source['current'] or row['panel'] != source['panel']:
            raise ValueError(f'Changed baseline on {topic}')
        vector = dict(zip(source['docs'], source['new_scores'], strict=True))
        raw = np.array([vector[d] for d in current[:HEAD]])
        order = {'current': current, 'direct': swap(current, raw)}
        evidence = {'direct': raw.tolist()}
        for view in FOILS:
            order[view] = order['direct']
            if row['foils']:
                cached = foil_index[topic, view]
                if (cached['docs'] != current[:HEAD] or cached['current'] != current
                        or cached['foil_qid'] != row['foils'][view]['qid']):
                    raise ValueError(f'Changed candidate or foil on {topic}')
                values = cached['new_scores']
                if len(values) != HEAD or not all(map(isfinite, values)):
                    raise ValueError(f'Invalid foil logits on {topic}')
                evidence[view] = values
                order[view] = swap(current, raw - values)
        ranks.append(row | {'rankings': order})
        audit.append({'domain': topic[0], 'qid': topic[1], 'logits': evidence})
    return ranks, audit


def summary(rows, arms):
    references = [a for a in ('current', 'direct', 'distant') if a in arms]
    comparisons = {a: {b: effect(rows, a, b) for b in references if a != b}
                   for a in arms if a != 'current'}
    return {'queries': len(rows), 'active': sum(bool(r['foils']) for r in rows),
            'scores': {a: macro(rows, a) for a in arms},
            'swaps': {a: sum(r['rankings'][a][0] != r['current'][0] for r in rows) for a in arms},
            'contrasts': comparisons}


def evaluate(args):
    fixed, contrast = read(args.fixed), read(args.scores)
    prepared = read(args.score_inputs)['per_query']
    if digest(prepared) != fixed['input_hash']:
        raise ValueError('The prepared inference manifest changed')
    reference = {}
    for path in args.originals:
        packet = read(path)
        if packet['model'] != contrast['model'] or packet.get('truncation', 'first192') != 'first192':
            raise ValueError('Original cache must use the same checkpoint and truncation')
        for r in packet['per_query']:
            if key(r) in reference:
                raise ValueError('Duplicate original score')
            reference[key(r)] = r
    rows, audit = freeze(fixed['per_query'], reference, contrast['per_query'])
    selected = args.confirmation
    arms = METRIC_ARMS
    if selected:
        discovery = read(selected)
        panels = {r['panel'] for r in rows}
        if not discovery['eligible'] or panels != {'reserve-242'} or discovery['model'] != contrast['model']:
            raise ValueError('Locked transfer requires a passing discovery result and untouched transfer panels')
    else:
        if {r['panel'] for r in rows} != {'initial-186', 'confirm-155', 'reserve-109'}:
            raise ValueError('Expected the 450 discovery queries')
    locked = digest(rows)
    gold = labels(rows, args.data_root)
    rows = measure(rows, gold)
    full = summary(rows, arms)
    by_panel = {p: summary([r for r in rows if r['panel'] == p], arms)
                for p in sorted({r['panel'] for r in rows})}
    pairs = {a: Counter(win=0, loss=0, tie=0) for a in arms if a != 'current'}
    direct_v_near = Counter()
    for row in rows:
        relevant = gold[key(row)]
        before = row['current'][0] in relevant
        for a in pairs:
            after = row['rankings'][a][0] in relevant
            pairs[a].update(['win' if after and not before else 'loss' if before and not after else 'tie'])
        direct = row['rankings']['direct'][0]
        near = row['rankings']['near'][0]
        if direct != near:
            direct_v_near.update(['direct_only_positive' if direct in relevant and near not in relevant else
                                  'near_only_positive' if near in relevant and direct not in relevant else 'same_label'])
    gate = all(min(full['contrasts']['near'][a]['point'],
                   full['contrasts']['near'][a]['minimum_leave_one_domain_out']) > 0
               and all(panel['contrasts']['near'][a]['point'] > 0 for panel in by_panel.values())
               for a in ('current', 'direct', 'distant'))
    print(json.dumps({'summary': full, 'paired_top1': pairs, 'disagreement': direct_v_near,
                      'eligible': gate}, indent=2), flush=True)
    return {'model': contrast['model'], 'rank_hash': locked, 'input_hash': fixed['input_hash'],
            'summary': full, 'by_panel': by_panel, 'paired_top1': pairs,
            'direct_near_head_disagreement': direct_v_near,
            'eligible': gate, 'per_query': rows, 'scores': audit,
            'inference_seconds': contrast['inference_seconds']}


def visibility(args):
    from transformers import AutoTokenizer

    report = read(args.report)
    prepared = read(args.score_inputs)['per_query']
    if digest(prepared) != report['input_hash'] or args.model.name != report['model']:
        raise ValueError('The audit requires the matching scorer and inference manifest')
    origins = {key(r): r for r in read(args.target_inputs)['per_query']}
    token = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    special = token.num_special_tokens_to_add(pair=True)
    clipped = set()
    for row in prepared:
        origin = origins[key(row)]
        excerpts = dict(zip(origin['docs'], origin['excerpts'], strict=True))
        if [excerpts[d] for d in row['docs']] != row['excerpts']:
            raise ValueError('The contrast changed the source excerpt')
        lengths = []
        for text in (row['query'], origin['query']):
            ids = token.encode(text, add_special_tokens=False, truncation=True, max_length=192)
            cut = token.decode(ids, skip_special_tokens=True)
            lengths.append(len(token.encode(cut, add_special_tokens=False)))
        body = token(row['excerpts'], add_special_tokens=False, verbose=False)['input_ids']
        if max(lengths) + max(map(len, body)) + special > 512:
            clipped.add(key(row))
    included = [row for row in report['per_query'] if row['foils'] and key(row) not in clipped]
    summary_view = summary(included, METRIC_ARMS)
    print('Fully visible:', summary_view['queries'], summary_view['scores'], flush=True)
    return {'full_passage_summary': summary_view, 'excluded_possible_truncation': sorted(clipped),
            'input_hash': report['input_hash']}


def assignments(args):
    reports = {}
    for path in args.pair_scores:
        source = json.loads(path.read_text(encoding='utf-8'))
        experiments = {}
        if 'kind' in source:
            for arm in ('both_dates', 'hide_other_date', 'hide_target_date'):
                pairs = []
                for row in source['results'][arm]['per_case']:
                    for target in dict.fromkeys(t['target'] for t in row['trials']):
                        trials = [t for t in row['trials'] if t['target'] == target]
                        if len(trials) != 2 or {t['gold'] for t in trials} != {0, 1}:
                            raise ValueError('Expected opposing assignments for the same target')
                        pairs.append({'case': row['family'], 'order': row['first_subject'], 'target': target,
                                      'margins': [t['margin'] for t in trials]})
                experiments[arm] = pairs
        else:
            for model, data in source['results'].items():
                experiments[model] = [{'case': r['case'], 'margins': list(r['correct_document_margins'].values())}
                                      for r in data['per_case']]
        results = {}
        for name, pairs in experiments.items():
            for row in pairs:
                a, b = row['margins']
                row['direct_flip'] = min(a, b) > 0
                row['assignment'] = 'correct' if a+b > 0 else 'wrong' if a+b < 0 else 'tie'
            totals = Counter(row['assignment'] for row in pairs)
            totals['strict_direct_flips'] = sum(row['direct_flip'] for row in pairs)
            totals['correct_assignment_without_direct_flip'] = sum(
                row['assignment'] == 'correct' and not row['direct_flip'] for row in pairs)
            results[name] = {'pairs': len(pairs), 'outcomes': totals, 'per_case': pairs}
        reports[path.name] = results
        print(path.name, {name: data['outcomes'] for name, data in results.items()}, flush=True)
    return {'files': reports}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest='stage', required=True)
    prep = stages.add_parser('prepare')
    prep.add_argument('--bank', type=Path, nargs=3, required=True)
    prep.add_argument('--panels', choices=tuple(PANELS), nargs='+', required=True)
    grade = stages.add_parser('evaluate')
    grade.add_argument('--data-root', type=Path, required=True)
    grade.add_argument('--scores', type=Path, required=True)
    grade.add_argument('--fixed', type=Path, required=True)
    grade.add_argument('--originals', type=Path, nargs='+', required=True)
    grade.add_argument('--confirmation', type=Path)
    audit = stages.add_parser('visibility')
    for name in ('report', 'target-inputs', 'model'):
        audit.add_argument(f'--{name}', type=Path, required=True)
    assignment = stages.add_parser('assignment')
    assignment.add_argument('--pair-scores', type=Path, nargs='+', required=True)
    for stage in (prep, grade, audit):
        stage.add_argument('--score-inputs', type=Path, required=True)
    for stage in (prep, grade, audit, assignment):
        stage.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.stage == 'prepare' and args.score_inputs.exists():
        parser.error('Use fresh output paths.')
    actions = {'prepare': prepare, 'evaluate': evaluate, 'visibility': visibility, 'assignment': assignments}
    write_gz(args.output, actions[args.stage](args))


if __name__ == '__main__':
    main()
