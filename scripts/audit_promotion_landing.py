"""Replay top-three destinations for frozen, text-approved promotions."""

import argparse
from collections import Counter, defaultdict
from math import isclose
from pathlib import Path
from time import perf_counter

import numpy as np

from analyze_bright_boundary_transfer import paired_intervals
from audit_consensus_promotion import DISCOUNT, position, promote
from audit_head_evidence_gate import approves, fixed_rows
from conditional_residual_retrieval import file_sha, load as load_gzip, save
from eval_external_head_gate import nominations
from ir_metrics import ndcg_at_k
from official.scorer import load_qrels
from score_anchor_inference import load


EXTERNAL = ('multihop_news', 'musique')
NATIVE = ('reteco_506', 'reteco_186')
RANKS = ('first', 'second', 'third')
PARTS = ('nominee', 'removed', 'retained')


def key(row):
    return row['domain'], row['qid']


def checked_predictions(path, lock_path):
    predictions, lock = load(path), load(lock_path)
    if not predictions['pinned'] or predictions['lock_sha256'] != file_sha(lock_path):
        raise ValueError('Use the published pinned judgments and matching lock')
    by_query = {key(r): r for r in predictions['rows']}
    expected = {key(r): r for r in lock['rows']}
    if (len(by_query) != len(predictions['rows']) or by_query.keys() != expected.keys()
            or any(any(by_query[q][k] != v for k, v in row.items()) for q, row in expected.items())):
        raise ValueError('Pair predictions differ from the frozen nominations')
    return by_query, lock


def placement(zero, candidate, current):
    idx = {doc: i for i, doc in enumerate(zero)}
    target = 2
    for rank in (1, 0):
        if idx[candidate] >= idx[current[rank]]:
            break
        target = rank
    return RANKS[target]


def freeze_row(row, current, pair, zero=None):
    candidate = pair['challenger'] if pair and approves(pair['generic']) else None
    rankings = {'current': current}
    rankings.update({name: promote(current, candidate, i) if candidate else current
                     for i, name in enumerate(RANKS)})
    record = dict(domain=row['domain'], qid=row['qid'], nominee=candidate, rankings=rankings)
    if zero is not None:
        target = placement(zero, candidate, current) if candidate else 'current'
        rankings['zero_shot'] = rankings[target]
        record['selected_destination'] = target
    if len(current) != 10 or any(len(set(r)) != 10 for r in rankings.values()):
        raise ValueError('Require ten distinct ranked documents under every placement')
    return record


def freeze(args):
    root = args.archive_dir
    started = perf_counter()
    source = root / 'crossing_gain_predictions_20261211.json.gz'
    lock_path = root / 'head_evidence_gate_lock_20261211.json'
    scores = root / 'head_evidence_gate_4b_20261211.json'
    pair_scores, lock = checked_predictions(scores, lock_path)
    old = load_gzip(source)
    if file_sha(source) != lock['prior_sha256'] or fixed_rows(old) != lock['rows']:
        raise ValueError('Native source differs from the registered proposals')
    panels = {name: [] for name in NATIVE}
    sources = {name: file_sha(path) for name, path in [('native_rankings', source),
                                                       ('native_pairs', scores), ('native_lock', lock_path)]}
    for row in old['rows']:
        panel = 'reteco_186' if row['panel'] == 'archived-186' else 'reteco_506'
        record = freeze_row(row, row['rankings']['current'], pair_scores.get(key(row)))
        if record['nominee'] and record['rankings']['first'] != row['rankings']['context_sum']:
            raise ValueError('First place differs from the released native action')
        panels[panel].append(record)
    if [len(panels[p]) for p in NATIVE] != [506, 186]:
        raise ValueError('Require the full two RETECO TRAIN populations')
    for name in EXTERNAL:
        archive = root / f'boundary_replication_{name}_rankings_20261203.json.gz'
        lock_path = root / f'{name}_external_head_transfer_lock_20261211.json'
        scores = root / f'{name}_external_head_transfer_4b_20261211.json'
        pair_scores, lock = checked_predictions(scores, lock_path)
        if file_sha(archive) != lock['prior_sha256'] or nominations(archive, name) != lock['source_rows']:
            raise ValueError(f'Frozen nomination inputs differ for {name}')
        panels[name] = [freeze_row(row, row['ranks']['tuned'][:10], pair_scores.get(key(row)), row['ranks']['zero'])
                        for row in load_gzip(archive)['rows']]
        sources |= {f'{name}_{key}': file_sha(path) for key, path in
                    [('rankings', archive), ('pairs', scores), ('lock', lock_path)]}
    save(args.output, {'panels': panels, 'sources': sources, 'cpu_seconds': perf_counter()-started})


def effects(row, positive, arm):
    current, changed = (row['rankings'][s] for s in ('current', arm))
    nominee = row['nominee']
    ideal = sum(DISCOUNT[:min(len(positive), 10)])
    if not nominee or not ideal:
        return dict.fromkeys(PARTS, 0.)
    delta = {doc: (DISCOUNT[position(changed, doc)]-DISCOUNT[position(current, doc)])/ideal
             for doc in (set(current) | set(changed)) & positive}
    removed = set(current)-set(changed)-{nominee}
    return dict(nominee=delta.get(nominee, 0.), removed=sum(delta.get(d, 0.) for d in removed),
                retained=sum(delta.get(d, 0.) for d in (set(current) & set(changed))-{nominee}))


def isolated_crossings(row, positive):
    original, candidate = row['rankings']['current'], row['nominee']
    ideal = sum(DISCOUNT[:min(len(positive),10)])
    if not candidate or not ideal:
        return [0., 0.]
    old = position(original, candidate)
    return [(DISCOUNT[i]-DISCOUNT[i+1])*(int(candidate in positive)-int(original[i] in positive))/ideal
            if i < old else 0. for i in range(2)]


def external_labels(root, name):
    path = root / f'{name}_external_head_transfer_results_20261211.json.gz'
    source = load_gzip(path)
    return {key(row): set(row['positive_ids']) for row in source['rows']}, source, {path.name: file_sha(path)}


def native_labels(data, root, domain_names):
    paths = {d: data/d/'qrels_train.txt' for d in set(domain_names)}
    labels = {(d, q): positive for d, path in paths.items() for q, positive in load_qrels(path).items()}
    path = root / 'head_evidence_gate_4b_results_20261211.json.gz'
    return labels, load_gzip(path), ({f'{d}/qrels_train.txt': file_sha(path) for d, path in paths.items()}
                                    | {path.name: file_sha(path)})


def evaluate_panel(name, rows, labels, published):
    external = name in EXTERNAL
    strata = sorted({row['domain'] for row in rows})
    indices = [np.array([i for i, row in enumerate(rows) if row['domain'] == d]) for d in strata]
    clock = perf_counter()
    destinations = defaultdict(Counter)
    for row in rows:
        if external and row['nominee']:
            destinations[row['domain']][row['selected_destination']] += 1
    records, clusters = [], []
    for row in rows:
        d, q = key(row)
        gold = labels[d, q]
        scores = {arm: ndcg_at_k(ranking, gold) for arm, ranking in row['rankings'].items()}
        parts = {arm: effects(row, gold, arm) for arm in row['rankings']}
        for arm in scores:
            if not isclose(sum(parts[arm].values()), scores[arm]-scores['current'], abs_tol=1e-12):
                raise ValueError(f'Document effects do not reproduce {name}/{q}/{arm}')
        crossings = isolated_crossings(row, gold)
        for i, (above, below) in enumerate(zip(RANKS, RANKS[1:])):
            if not isclose(crossings[i], scores[above]-scores[below], abs_tol=1e-12):
                raise ValueError(f'Adjacent crossing does not reproduce {name}/{q}/{above}')
        if external:
            mix = destinations[d]
            scores['rank_mix'] = (sum(n*scores[a] for a, n in mix.items()) / mix.total()
                                  if row['nominee'] else scores['current'])
        scores['best_allowed'] = max(scores[a] for a in (*RANKS, 'current'))
        record = dict(domain=d, qid=q, approved=bool(row['nominee']), scores=scores,
                      effects=parts, crossings=crossings)
        records.append(record)
        if external:
            clusters.append(dict(corpus_sha256=published['rows'][0]['corpus_sha256'], positive_ids=sorted(gold)))
        else:
            clusters.append(dict(corpus_sha256=d, positive_ids=['family:'+q.rsplit('_',1)[0],
                                                               *('doc:'+doc for doc in sorted(gold))]))

    def macro(values):
        values = np.asarray(values)
        return np.mean([values[g].mean(axis=0) for g in indices], axis=0)

    scores = {arm: float(macro([r['scores'][arm] for r in records])) for arm in records[0]['scores']}
    if external:
        expected = {k: published['metrics'][arm]['ndcg'] for k, arm in
                    [('current','current'), ('first','generic_1'), ('third','generic_3')]}
    else:
        old = published['panels'][name.rsplit('_',1)[1]]['scores']
        expected = {'current': old['current'], 'first': old['generic']}
    if any(not isclose(scores[k], val, abs_tol=1e-12) for k, val in expected.items()):
        raise ValueError(f'Failed to reproduce the released scores for {name}')
    contrasts = [('second','first'), ('third','second'), ('third','first'),
                 ('third','current'), ('best_allowed','current')]
    if external:
        contrasts.extend([('zero_shot','third'), ('zero_shot','current'), ('zero_shot','rank_mix')])
    values = np.array([[r['scores'][a]-r['scores'][b] for a,b in contrasts] for r in records])
    intervals = paired_intervals(clusters, indices, values, strata, [f'{a}_vs_{b}' for a,b in contrasts])
    costs = dict(cpu_seconds=perf_counter()-clock, added_model_calls=0, input_tokens=0, gpu_seconds=0., paid_api_cost=0.)
    return dict(questions=len(rows), approvals=sum(r['approved'] for r in records), scores=scores,
                crossing_deltas=macro([r['crossings'] for r in records]).tolist(),
                effects={arm: dict(zip(PARTS, macro([[r['effects'][arm][p] for p in PARTS] for r in records])))
                         for arm in rows[0]['rankings']},
                changes={arm: dict(Counter('win' if diff > 1e-12 else 'loss' if diff < -1e-12 else 'tie'
                                           for r in records if r['approved']
                                           for diff in [r['scores'][arm]-r['scores']['current']]))
                         for arm in scores if arm != 'current'},
                selected_destinations=dict(Counter(p['selected_destination'] for p in rows if external and p['nominee'])),
                intervals=intervals, costs=costs, rows=records)


def evaluate(args):
    frozen = load_gzip(args.predictions)
    root = args.archive_dir
    result, annotation_hashes = {}, {}
    for name, rows in frozen['panels'].items():
        labels, published, hashes = (external_labels(root, name) if name in EXTERNAL else
                                     native_labels(args.data_root, root, [r['domain'] for r in rows]))
        result[name] = evaluate_panel(name, rows, labels, published)
        annotation_hashes.update(hashes)
        print(name, result[name]['scores'], flush=True)
    external = [result[p]['intervals']['estimates']['zero_shot_vs_third'] for p in EXTERNAL]
    advance = all(c['point'] > 0 for c in external) and external[1]['shared_support_ci95'][0] > 0
    save(args.output, dict(panels=result, prediction_sha256=file_sha(args.predictions),
                           label_source_sha256=annotation_hashes, advance=advance))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('freeze', 'score'))
    cli.add_argument('--archive-dir', type=Path, required=True)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--predictions', type=Path)
    cli.add_argument('--data-root', type=Path)
    args = cli.parse_args()
    if args.output.exists():
        cli.error('Use a fresh output path')
    if args.stage == 'score' and not (args.predictions and args.data_root):
        cli.error('Scoring requires predictions and the official data root')
    (freeze if args.stage == 'freeze' else evaluate)(args)


if __name__ == '__main__':
    main()
