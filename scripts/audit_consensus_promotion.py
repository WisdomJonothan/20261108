"""Measure and replay one-document promotions through the four-voter consensus."""

import argparse
from collections import Counter
from math import log2
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np
import psutil
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from analyze_bright_boundary_transfer import paired_intervals
from conditional_residual_retrieval import file_sha, load, save
from official.scorer import load_qrels, ndcg_at_k
from replay_anchor_fallback import discounted_changes
from replay_consensus_head import head
from replay_evidence_ranking_consensus import reciprocal
from replay_incumbent_evidence import PANELS, effect, key, macro
from replay_marginal_fusion_weights import prepare


DISCOUNT = [1 / log2(r + 2) for r in range(10)] + [0.]
SCOPES = {'reasoned': (1,), 'verified': (2,), 'coupled': (1, 2)}


def position(order, doc):
    return order.index(doc) if doc in order else 10


def promote(order, doc, target):
    if position(order, doc) <= target:
        return order
    remaining = [other for other in order if other != doc]
    return (remaining[:target] + [doc] + remaining[target:])[:10]


def proposals(row, scopes=SCOPES):
    votes = [list(order) for group in row['votes'] for order in group]
    original, proof = row['current'], row['proof']
    options = {name: [] for name in (*scopes, 'final')}
    for doc in sorted(proof):
        old = position(original, doc)
        for target in range(old):
            options['final'].append((doc, target, promote(original, doc, target)))
        for name, slots in scopes.items():
            seen = set()
            for target in range(max(position(votes[i], doc) for i in slots)):
                edited = votes.copy()
                for i in slots:
                    edited[i] = promote(votes[i], doc, target)
                ranked = head(reciprocal(edited, 60), row['pointwise'], proof, True, .5)
                signature = tuple(ranked)
                if position(ranked, doc) < old and signature not in seen:
                    options[name].append((doc, target, ranked))
                    seen.add(signature)
    return options


def features(row):
    votes = [order for group in row['votes'] for order in group]
    docs = sorted(row['proof'].keys() | {d for vote in votes for d in vote})
    x = []
    for doc in docs:
        item = row['proof'].get(doc, {})
        x.append([*(vote.get(doc, 0.) for vote in votes), bool(item), item.get('direct', 0.),
                  item.get('reasoned', 0.), item.get('verified', False)])
    return docs, x


def policies(original, actions, probabilities):
    before = sum(DISCOUNT[i]*probabilities[d] for i, d in enumerate(original))
    best = {name: (0., original, None) for name in ('pair', 'full')}
    for doc, target, order in actions:
        old, new = position(original, doc), position(order, doc)
        pair = (probabilities[doc]-probabilities[original[new]])*(DISCOUNT[new]-DISCOUNT[old])
        full = sum(DISCOUNT[i]*probabilities[d] for i, d in enumerate(order))-before
        for name, gain in (('pair', pair), ('full', full)):
            if gain > best[name][0] + 1e-12:
                best[name] = (gain, order, [doc, target, new])
    return best


def fit_domain(material, labels, holdout):
    started = perf_counter()
    fitting = [(row, docs, x) for row, docs, x in material if row['domain'] != holdout]
    counts = Counter(row['domain'] for row, _, _ in fitting)
    x_train, y_train, weights = [], [], []
    for row, docs, x in fitting:
        d, q = key(row)
        x_train.extend(x)
        y_train.extend(doc in labels[d][q] for doc in docs)
        weights.extend([1/(counts[d]*len(docs))]*len(docs))
    weights = np.asarray(weights)
    weights *= len(weights)/weights.sum()
    model = make_pipeline(StandardScaler(), LogisticRegression(C=1, solver='liblinear', random_state=0))
    model.fit(x_train, y_train, standardscaler__sample_weight=weights,
              logisticregression__sample_weight=weights)
    return model, dict(documents=len(y_train), train_queries=len(fitting), fit_seconds=perf_counter()-started)


def freeze(records, labels):
    material = [(row, *features(row)) for row in records]
    results, fits = [], {}
    domains = sorted(labels)
    inference_seconds = 0.
    for holdout in domains:
        model, fits[holdout] = fit_domain(material, labels, holdout)
        started = perf_counter()
        for row, docs, x in material:
            if row['domain'] != holdout:
                continue
            probs = dict(zip(docs, model.predict_proba(x)[:, 1], strict=True))
            orders, choices = {'current': row['current']}, {}
            for name, actions in proposals(row).items():
                if name == 'final':
                    continue
                for objective, (gain, order, action) in policies(row['current'], actions, probs).items():
                    arm = f'{name}_{objective}'
                    orders[arm] = order
                    choices[arm] = dict(predicted_gain=gain, action=action)
            results.append({k: row[k] for k in ('domain', 'qid', 'panel')} | dict(rankings=orders, choices=choices))
        inference_seconds += perf_counter()-started
    return results, fits, inference_seconds


def oracle(row, positive):
    original = row['current']
    options = proposals(row)
    scores = {name: max(ndcg_at_k(original, positive),
                        max((ndcg_at_k(rank, positive) for _, _, rank in actions), default=0.))
              for name, actions in options.items()}
    wider = set(original) | row['proof'].keys()
    scores['graded_plus_head'] = ndcg_at_k(sorted(positive & wider), positive)
    matched = [promote(original, doc, position(rank, doc)) for doc, _, rank in options['coupled']]
    scores['final_at_coupled_destinations'] = max(ndcg_at_k(rank, positive) for rank in [original, *matched])
    outsiders = (positive & row['proof'].keys()) - set(original)
    destinations = {name: {} for name in options}
    for name, actions in options.items():
        for doc, _, order in actions:
            if doc in outsiders:
                destinations[name][doc] = min(position(order, doc)+1, destinations[name].get(doc, 11))
    single = destinations['verified'].keys() | destinations['reasoned'].keys()
    access = dict(graded_outsiders=len(outsiders), either_single=len(single),
                  **{name: len(docs) for name, docs in destinations.items()})
    return scores, access, destinations['coupled']


def evaluate(records, labels, frozen):
    reference = {key(r): r for r in records}
    if reference.keys() != {key(r) for r in frozen} or len(frozen) != len(reference):
        raise ValueError('Frozen ranking IDs do not match the study population')
    results = []
    for row in frozen:
        d, q = key(row)
        r = reference[d, q]
        positive = labels[d][q]
        before = row['rankings']['current']
        if before != r['current'] or not positive:
            raise ValueError(f'Missing baseline ranking or train positives for {key(row)}')
        scores = {name: ndcg_at_k(order, positive) for name, order in row['rankings'].items()}
        effects = {name: discounted_changes(before, order, positive) for name, order in row['rankings'].items()}
        ceiling, access, destinations = oracle(r, positive)
        results.append({k: row[k] for k in ('domain', 'qid', 'panel')} |
                       dict(scores=scores, effects=effects, oracle=ceiling, access=access,
                            coupled_outsider_destinations=destinations))
    contrasts = {f'{scope}_{arm}_vs_{control}': effect(results, f'{scope}_{arm}', control)
                 for scope in SCOPES for arm, control in (('full', 'current'), ('full', f'{scope}_pair'))}
    panels = {}
    for name in sorted({row['panel'] for row in results}):
        group = [row for row in results if row['panel'] == name]
        panels[name] = {arm: macro(group, arm) for arm in ('current', 'coupled_pair', 'coupled_full')}
    domains = sorted(labels)

    def average(group, name):
        return mean(mean(row[group][name] for row in results if row['domain'] == d) for d in domains)

    attribution = {}
    for arm in ('coupled_pair', 'coupled_full'):
        attribution[arm] = {part: mean(mean(r['effects'][arm][part] for r in results if r['domain'] == d)
                                       for d in domains)
                            for part in ('added_documents', 'removed_documents', 'retained_documents')}
    main = contrasts['coupled_full_vs_coupled_pair']
    groups = [np.array([i for i, row in enumerate(results) if row['domain'] == d]) for d in domains]
    clusters = [dict(corpus_sha256=d, positive_ids=['family:'+q.rsplit('_', 1)[0],
                                                   *('doc:'+doc for doc in sorted(labels[d][q]))])
                for d, q in map(key, results)]
    primary = np.array([[r['scores']['coupled_full']-r['scores']['coupled_pair']] for r in results])
    sensitivity = paired_intervals(clusters, groups, primary, domains, ['full_vs_pair'])
    destination_counts = Counter(rank for r in results for rank in r['coupled_outsider_destinations'].values())
    return dict(macro={arm: macro(results, arm) for arm in results[0]['scores']}, domains=domains, panels=panels,
                contrasts=contrasts, shared_support=sensitivity, attribution=attribution,
                oracle={arm: average('oracle', arm) for arm in results[0]['oracle']},
                access={name: sum(r['access'][name] for r in results) for name in results[0]['access']},
                coupled_destination_counts=dict(sorted(destination_counts.items())),
                advance=main['point'] > 0 and main['ci95'][0] > 0 and
                all(panel['coupled_full'] > panel['current'] for panel in panels.values()), rows=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--step', choices=('predict', 'evaluate'), required=True)
    for name in ('archive-dir', 'data-root', 'predictions'):
        parser.add_argument(f'--{name}', required=True, type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    destination = args.predictions if args.step == 'predict' else args.output
    if destination is None or destination.exists():
        parser.error('Use a fresh output path for this step')
    started = perf_counter()
    records = prepare(args.archive_dir)
    if any(len(r['proof']) != 14 for r in records):
        raise ValueError('The matched evidence grader must cover exactly 14 documents per question')
    sources = [args.archive_dir/'paired-membership-20261127.tar.gz',
               *(args.archive_dir/f'{release}.tar.gz' for _, release, _ in PANELS)]
    label_paths = {d: args.data_root/d/'qrels_train.txt' for d in sorted({r['domain'] for r in records})}
    archive_hashes = {p.name: file_sha(p) for p in sources}
    label_hashes = {d: file_sha(p) for d, p in label_paths.items()}
    labels = {d: load_qrels(p) for d, p in label_paths.items()}
    if args.step == 'predict':
        rows, fits, inference_seconds = freeze(records, labels)
        memory = psutil.Process().memory_info()
        result = dict(rows=rows, fits=fits, archives_sha256=archive_hashes, labels_sha256=label_hashes,
                      seconds=perf_counter()-started, inference_seconds=inference_seconds,
                      rss_bytes=memory.rss, peak_working_set_bytes=getattr(memory, 'peak_wset', None),
                      gpu_calls=0, new_model_tokens=0)
    else:
        frozen = load(args.predictions)
        if frozen['archives_sha256'] != archive_hashes or frozen['labels_sha256'] != label_hashes:
            raise ValueError('Source archive or training-qrels hashes changed after predictions were frozen')
        result = evaluate(records, labels, frozen['rows'])
        result.update(predictions_sha256=file_sha(args.predictions), evaluation_cpu_seconds=perf_counter()-started)
        print({k: result[k] for k in ('macro', 'panels', 'oracle', 'access', 'advance')}, flush=True)
    save(destination, result)


if __name__ == '__main__':
    main()
