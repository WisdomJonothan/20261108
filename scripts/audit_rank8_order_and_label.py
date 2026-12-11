"""Replay rank-eight choices after pooling two fixed presentations."""

import argparse
from collections import Counter, defaultdict
from math import log
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import numpy as np

from analyze_bright_boundary_transfer import paired_intervals
from audit_head_evidence_gate import approves, winners
from audit_retained_evidence_pair import decide, key
from conditional_residual_retrieval import file_sha, load, save
from ir_metrics import ndcg_at_k
from official.scorer import load_qrels


ARMS = ('both_orders', 'mean_probability', 'mean_log_probability')
NATIVE_PANELS = ('reserve-109', 'reserve-242')
CONTRASTS = (
    ('mean_probability', 'both_orders'),
    ('mean_log_probability', 'both_orders'),
    ('mean_log_probability', 'mean_probability'),
)


def log_probability(value):
    return log(max(value, 1e-300))


def choice_margin(pair, transform):
    scores = {name: mean(transform(view[name]) for view in pair.values()) for name in pair['fwd']}
    return scores['challenger'] - max(scores['incumbent'], scores['abstain'])


def freeze(args):
    started = perf_counter()
    bundle = load(args.input)
    if not bundle['pinned'] or len({key(r) for r in bundle['rows']}) != len(bundle['rows']) or len(bundle['rows']) != 351:
        raise ValueError('Expected the pinned 351-query direct-relevance predictions')
    rows, groups = [], defaultdict(list)
    for source in bundle['rows']:
        d, q = key(source)
        prior = source['current']
        choices = dict(current=prior, both_orders=decide(source, 'direct', approves))
        row = dict(domain=d, qid=q, panel=source['panel'], rankings=choices, offers=source['offers'])
        rows.append(row)
        groups[d, source['panel']].append((row, source['direct']))

    for group in groups.values():
        quota = sum(row['rankings']['both_orders'] != row['rankings']['current'] for row, _ in group)
        for name, transform in zip(ARMS[1:], (float, log_probability), strict=True):
            eligible = []
            for row, scores in group:
                margin, doc = max(((choice_margin(pair, transform), d) for d, pair in
                                   zip(row['offers'], scores, strict=True)), key=lambda r: r[0])
                row['rankings'][name] = row['rankings']['current']
                eligible.append((margin, doc, row))
            for margin, doc, row in sorted(eligible, key=lambda r: r[0], reverse=True)[:quota]:
                if margin <= 0:
                    raise ValueError('The fixed budget should contain enough positive pooled margins')
                base = row['rankings']['current']
                row['rankings'][name] = [*base[:7], doc, *base[8:]]
    save(args.output, dict(rows=rows, input_sha256=file_sha(args.input), cpu_seconds=perf_counter()-started))


def presentation(source, relevant):
    examples = []
    incumbent_positive = source['current'][7] in relevant
    for doc, pair in zip(source['offers'], source['direct'], strict=True):
        forward, reverse = winners(pair)
        m_b = log_probability(pair['fwd']['challenger']) - log_probability(pair['fwd']['incumbent'])
        m_a = log_probability(pair['rev']['challenger']) - log_probability(pair['rev']['incumbent'])
        examples.append(dict(challenger=doc, positive_challenger=doc in relevant,
                             positive_incumbent=incumbent_positive, challenger_a_winner=reverse,
                             challenger_b_winner=forward, preference=(m_a+m_b)/2, layout_effect=(m_a-m_b)/2))
    return examples


def count_layout(pairs):
    a = Counter(pair['challenger_a_winner'] for pair in pairs)
    b = Counter(pair['challenger_b_winner'] for pair in pairs)
    patterns = Counter(f"{pair['challenger_a_winner']}/{pair['challenger_b_winner']}" for pair in pairs)
    return dict(pairs=len(pairs), challenger_in_a=dict(a), challenger_in_b=dict(b), patterns=dict(patterns),
                physical_a=a['challenger']+b['incumbent'], physical_b=b['challenger']+a['incumbent'],
                median_layout_effect=median(pair['layout_effect'] for pair in pairs),
                median_absolute_layout_effect=median(abs(pair['layout_effect']) for pair in pairs),
                median_absolute_preference=median(abs(pair['preference']) for pair in pairs))


def summarize(rows, gold):
    domains = sorted({row['domain'] for row in rows})
    groups = [np.array([i for i, row in enumerate(rows) if row['domain'] == d]) for d in domains]
    rewards = np.array([[row['scores'][a] - row['scores'][b] for a, b in CONTRASTS] for row in rows])
    measures = [f'{a}_vs_{b}' for a, b in CONTRASTS]
    blocks = [dict(corpus_sha256=d, positive_ids=['family:'+q.rsplit('_', 1)[0],
              *('doc:'+doc for doc in sorted(gold[d][q]))]) for d, q in (key(row) for row in rows)]
    metrics = paired_intervals(blocks, groups, rewards, domains, measures)
    all_pairs = [pair for row in rows for pair in row['pairs']]
    gain_pairs = [pair for pair in all_pairs if pair['positive_challenger'] and not pair['positive_incumbent']]
    controls = {arm: sum(row['changes'][arm] for row in rows) for arm in ARMS}
    if len(set(controls.values())) != 1:
        raise ValueError('The policies did not use an identical number of edits')
    return dict(queries=len(rows), domains=domains, actions=controls,
                scores={a: mean(mean(rows[i]['scores'][a] for i in group) for group in groups)
                        for a in ('current', *ARMS)}, intervals=metrics,
                helpful={a: sum(row['scores'][a]>row['scores']['current'] for row in rows) for a in ARMS},
                harmful={a: sum(row['scores'][a]<row['scores']['current'] for row in rows) for a in ARMS},
                layouts=count_layout(all_pairs), positive_challenger_layouts=count_layout(gain_pairs))


def score(args):
    started = perf_counter()
    frozen = load(args.predictions)
    if frozen['input_sha256'] != file_sha(args.input):
        raise ValueError('The input probabilities have changed since the freeze')
    sources = {key(row): row for row in load(args.input)['rows']}
    domains = {r['domain'] for r in frozen['rows']}
    files = {d: args.data_root/d/'qrels_train.txt' for d in domains}
    gold = {d: load_qrels(path) for d, path in files.items()}
    rows = []
    for row in frozen['rows']:
        d, q = key(row)
        orders = row['rankings']
        positive = gold[d][q]
        changes = {a: orders[a] != orders['current'] for a in ARMS}
        rows.append(dict(domain=d, qid=q, panel=row['panel'], changes=changes,
                         scores={a: ndcg_at_k(order, positive) for a, order in orders.items()},
                         pairs=presentation(sources[d, q], positive)))
    panels = {name: summarize([r for r in rows if r['panel'] == name or name == 'pooled'], gold)
              for name in ('pooled', *NATIVE_PANELS)}
    primary = ('mean_log_probability_vs_both_orders', 'mean_log_probability_vs_mean_probability')
    advance = all(panels['pooled']['intervals']['estimates'][name]['shared_support_ci95'][0] > 0
                  and all(panels[p]['intervals']['estimates'][name]['point'] > 0 for p in NATIVE_PANELS)
                  for name in primary)
    save(args.output, dict(rows=rows, panels=panels, advance=advance, prediction_sha256=file_sha(args.predictions),
                           qrel_sha256={d: file_sha(p) for d, p in sorted(files.items())},
                           cpu_seconds=perf_counter()-started, model_calls=0, prompt_tokens=0,
                           gpu_seconds=0, api_cost=0))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('freeze', 'score'))
    cli.add_argument('--input', type=Path, required=True)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--predictions', type=Path)
    cli.add_argument('--data-root', type=Path)
    args = cli.parse_args()
    if args.output.exists():
        cli.error('Use a fresh output path')
    if args.stage == 'freeze':
        freeze(args)
    elif args.predictions is None or args.data_root is None:
        cli.error('Scoring needs frozen predictions and the data root')
    else:
        score(args)


if __name__ == '__main__':
    main()
