"""Freeze and evaluate one-document head promotions supported by three fitted rankers."""
import argparse
from collections import defaultdict
from functools import lru_cache
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from analyze_bright_boundary_transfer import paired_intervals
from check_head_release import label_bank
from conditional_residual_retrieval import DOMAINS, file_sha, load, save, top_stable
from ir_metrics import ndcg_at_k
from prepare_qasper_paragraph_transfer import WORK
from qasper_candidate_growth import paper_references
from replay_boundary_seeds import INVENTORY, PUBLIC, RANK_OUTPUT, SEEDS
from score_query_fusion_ce import digest
from search_qasper_paragraph_transfer import GLOBAL_RANKS, MARGIN_RANKS
from search_two_sided_dense import transform, unit


ARMS = ('baseline', 'unanimous', 'matched', 'unrestricted', 'borda', 'rrf')
SCOPES = ('source', 'all_papers')
DISCOUNT = 1 / np.log2(np.arange(10) + 2)


def output(dataset, kind):
    return PUBLIC / f'{dataset}_unanimous_head_promotion_{kind}_20261205.json.gz'


@lru_cache(maxsize=20)
def actions(size):
    weights = np.pad(DISCOUNT[:size], (0, max(size - 10, 0)))
    moves = [(i, j) for i in range(min(10, size)) for j in range(i + 1, size)]
    impact = np.zeros((len(moves), size))
    crossed = np.zeros_like(impact, dtype=bool)
    for k, (dest, src) in enumerate(moves):
        impact[k, src] = weights[dest] - weights[src]
        impact[k, dest:src] = weights[dest + 1:src + 1] - weights[dest:src]
        crossed[k, dest:src] = True
    positions = np.array(moves, dtype=int).reshape(-1, 2)
    return positions, impact, crossed


def apply_policy(baseline, seeds):
    assert len(seeds) == len(SEEDS)
    size = len(baseline)
    index = {doc: i for i, doc in enumerate(baseline)}
    assert len(index) == size and all(len(r) == size and set(r) == index.keys() for r in seeds)
    if size == 1:
        return {name: baseline for name in ARMS}, dict(unanimous=None, matched=None, unrestricted=None)
    positions = np.argsort([[index[d] for d in r] for r in seeds], axis=1)
    utility = 1 - positions.mean(axis=0) / (size - 1)
    moves, weights, crossed = actions(min(size, 20))
    dest, src = moves.T
    votes = np.all(positions[:, src, None] < positions[:, None, :crossed.shape[1]], axis=0)
    agreement = np.all(votes | ~crossed, axis=1)
    gains = weights @ utility[:crossed.shape[1]]

    def best(eligible):
        candidates = np.where(eligible, gains, -np.inf)
        choice = int(np.argmax(candidates))
        return choice if candidates[choice] > 1e-12 else None

    guarded = best(agreement)
    matched = None if guarded is None else best(dest == dest[guarded])
    selected = dict(unanimous=guarded, matched=matched, unrestricted=best(np.ones(len(moves), dtype=bool)))
    ranks = {'baseline': baseline[:10]}
    recorded = {}
    for name, k in selected.items():
        if k is None:
            ranks[name] = baseline[:10]
            recorded[name] = None
        else:
            i, j = (int(x) for x in moves[k])
            ranks[name] = [*baseline[:i], baseline[j], *baseline[i:j], *baseline[j + 1:]][:10]
            recorded[name] = [i + 1, j + 1, float(gains[k]), bool(agreement[k])]
    ranks['borda'] = [baseline[i] for i in np.argsort(-utility, kind='stable')[:10]]
    reciprocal = (1 / (61 + positions)).sum(axis=0)
    ranks['rrf'] = [baseline[i] for i in np.argsort(-reciprocal, kind='stable')[:10]]
    assert (guarded is None) == (matched is None)
    return ranks, recorded


def freeze_native():
    packet = load(RANK_OUTPUT)
    assert digest(packet['rows']) == packet['sha256']
    tick = perf_counter()
    rows = []
    for r in packet['rows']:
        base = r['ranks']['baseline']
        ranked, moves = apply_policy(base, [r['ranks'][str(seed)] for seed in SEEDS])
        rows.append(dict(domain=r['domain'], qid=r['qid'], component=r['component'], ranks=ranked, moves=moves))
    assert len(rows) == 1211
    save(output('native', 'ranks'), dict(rows=rows, sha256=digest(rows), input_sha256=packet['sha256'],
                                       arbitration_seconds=perf_counter() - tick, added_model_calls=0))
    print('Locked native promotions', len(rows), flush=True)


def freeze_qasper(work, features):
    start = perf_counter()
    inputs = load(work / 'legal-inputs.private.json.gz')
    endpoints = {scope: load(path) for scope, path in zip(SCOPES, (MARGIN_RANKS, GLOBAL_RANKS), strict=True)}
    cost = json.loads((work / 'encoding-cost.json').read_text(encoding='utf8'))
    for packet in endpoints.values():
        assert digest(packet['rows']) == packet['sha256']
        assert packet['corpus_sha256'] == digest(inputs['corpus']) and packet['query_sha256'] == digest(inputs['topics'])
    for name in ('documents', 'queries'):
        assert file_sha(work / f'{name}.npy') == cost[name]['sha256']
    frozen_arrays = {scope: {(r['paper'], r['qid']): r['ranks']['00'] for r in packet['rows'] if r['fold'] == DOMAINS[0]}
                     for scope, packet in endpoints.items()}
    unique, by_paper = {}, defaultdict(list)
    for i, row in enumerate(inputs['corpus']):
        col, _ = unique.setdefault(row['doc'], (len(unique), i))
        by_paper[row['paper']].append(col)
    ids = list(unique)
    docs = unit(np.load(work / 'documents.npy')[[i for _, i in unique.values()]])
    queries = unit(np.load(work / 'queries.npy'))
    topics = [(r['paper'], r['qid']) for r in inputs['topics']]
    candidate_ids = {s: [] for s in SCOPES}
    matches = {s: 0 for s in SCOPES}
    tick = perf_counter()
    for first in range(0, len(topics), 128):
        for offset, values in enumerate(queries[first:first + 128] @ docs.T):
            key = topics[first + offset]
            local = np.array(by_paper[key[0]])
            groups = (local[top_stable(values[local], min(20, len(local)))], top_stable(values, 20))
            for scope, chosen in zip(SCOPES, groups, strict=True):
                candidate_ids[scope].append(chosen)
                matches[scope] += [ids[i] for i in chosen[:10]] == frozen_arrays[scope][key]
    assert matches['all_papers'] == len(topics) == 1451
    assert matches['source'] >= .999 * len(topics)
    retrieval_time = perf_counter() - tick
    training = load(RANK_OUTPUT)['training']
    rows = []
    projection_time = rerank_time = 0.0
    for domain in DOMAINS:
        tick = perf_counter()
        projections = []
        for seed in SEEDS:
            folder = 'trained-boundary' if seed == 431 else f'trained-boundary-seed{seed}'
            path = features / folder / f'fold{domain}-query_dynamic_boundary.npz'
            assert file_sha(path) == training[domain][str(seed)]['model_sha256']
            with np.load(path) as w:
                projections.append(transform(queries, {name: w[name] for name in w.files}, 'query'))
        projected = np.array(projections)
        projection_time += perf_counter() - tick
        tick = perf_counter()
        for i, (paper, qid) in enumerate(topics):
            results, actions_taken = {}, {}
            for scope in SCOPES:
                candidate = candidate_ids[scope][i]
                scores = projected[:, i] @ docs[candidate].T
                ranks = [[ids[candidate[j]] for j in order] for order in np.argsort(-scores, axis=1, kind='stable')]
                results[scope], actions_taken[scope] = apply_policy([ids[j] for j in candidate], ranks)
            rows.append(dict(domain=domain, paper=paper, qid=qid, ranks=results, moves=actions_taken))
        rerank_time += perf_counter() - tick
        print('Locked QASPER promotions', domain, flush=True)
    assert len(rows) == 1451 * len(DOMAINS)
    save(output('qasper', 'ranks'), dict(rows=rows, sha256=digest(rows), endpoint_matches=matches,
                                       endpoint_hashes={k: v['sha256'] for k, v in endpoints.items()},
                                       training_digests={d: {s: r['model_sha256'] for s, r in arm.items()}
                                                         for d, arm in training.items()},
                                       retrieval_seconds=retrieval_time, projection_seconds=projection_time,
                                       rerank_seconds=rerank_time, wall_seconds=perf_counter() - start,
                                       added_model_calls=0, additional_input_tokens=0))


def compare(rows, groups, group_names, cluster, column):
    matrix = np.array([row[column] for row in rows], dtype=float)
    means = np.mean([matrix[g].mean(0) for g in groups], axis=0)
    delta = matrix[:, 1:] - matrix[:, :1]
    values = np.column_stack([delta[:, 0] - delta[:, 1], delta])
    effects = ('unanimous_minus_matched', *(f'{arm}_minus_baseline' for arm in ARMS[1:]))
    paired = paired_intervals(rows, groups, values, group_names, effects, cluster)
    return dict(macro=dict(zip(ARMS, means.tolist(), strict=True)), paired=paired)


def native_rep_results(rows, column):
    domains = sorted({r['domain'] for r in rows})
    groups = [np.array([i for i, r in enumerate(rows) if r['domain'] == d]) for d in domains]
    return compare(rows, groups, domains, [r['component'] for r in rows], column)


def grade_native(root):
    packet = load(output('native', 'ranks'))
    assert digest(packet['rows']) == packet['sha256']
    truth = label_bank(packet['rows'], root / 'data/track1_tempo', None, 'reteco')
    inventory = load(INVENTORY)
    assert digest(inventory['rows']) == inventory['rows_sha256']
    steps = {(r['domain'], r['qid']): [set(s) for s in r['steps']] for r in inventory['rows']}
    rows = []
    for r in packet['rows']:
        key = r['domain'], r['qid']
        gold = truth[key]
        ordered = [r['ranks'][name] for name in ARMS]
        values = [ndcg_at_k(head, gold) for head in ordered]
        row = {k: r[k] for k in ('domain', 'qid', 'component', 'moves')}
        row['ndcg'] = values
        membership = []
        idcg = DISCOUNT[:len(gold)].sum()
        old = {doc: w / idcg for doc, w in zip(ordered[0], DISCOUNT) if doc in gold}
        for rank, score in zip(ordered, values, strict=True):
            new = {doc: w / idcg for doc, w in zip(rank, DISCOUNT) if doc in gold}
            net = sum(new[doc] for doc in new.keys() - old.keys()) - sum(old[doc] for doc in old.keys() - new.keys())
            order = sum(new[doc] - old[doc] for doc in new.keys() & old.keys())
            assert abs(net + order - (score - values[0])) < 1e-12
            membership.append([net, order])
        row['attribution'] = membership
        if support := steps.get(key):
            covered = [sum(bool(set(rank) & s) for s in support) for rank in ordered]
            row.update(coverage=[n / len(support) for n in covered], complete=[n == len(support) for n in covered],
                       multiple=bool(all(support) and not set.intersection(*support)))
        rows.append(row)
    changes = {name: [(row['ndcg'][i] - row['ndcg'][0], row['moves'][name]) for row in rows if row['moves'][name]]
               for i, name in enumerate(ARMS) if name in ('unanimous', 'matched', 'unrestricted')}
    counts = {name: dict(acted=len(d), helpful=sum(v > 1e-12 for v, _ in d), harmful=sum(v < -1e-12 for v, _ in d),
                         mean_change_on_acted=float(np.mean([v for v, _ in d])), mean_origin=float(np.mean([a[1] for _, a in d])))
              for name, d in changes.items()}
    score = native_rep_results(rows, 'ndcg')
    evidence = {name: {metric: native_rep_results(subset, metric) for metric in ('coverage', 'complete')}
                for name, subset in [('all', [r for r in rows if 'coverage' in r]), ('multiple', [r for r in rows if r.get('multiple')])]}
    attribution = np.mean([np.mean([r['attribution'] for r in rows if r['domain'] == d], axis=0) for d in DOMAINS], axis=0)
    save(output('native', 'results'), dict(rows=rows, score=score, evidence=evidence, counts=counts,
                                         attribution=dict(zip(ARMS, attribution.tolist(), strict=True)),
                                         rank_sha256=packet['sha256']))
    print('Native promotion', score['macro'], counts, flush=True)


def grade_qasper(work):
    packet = load(output('qasper', 'ranks'))
    assert digest(packet['rows']) == packet['sha256']
    truth = paper_references(work)
    grouped = defaultdict(list)
    for r in packet['rows']:
        grouped[r['paper'], r['qid']].append(r)
    assert len(grouped) == 1451
    reports = {}
    for scope in SCOPES:
        rows = []
        for key, variants in grouped.items():
            assert {r['domain'] for r in variants} == set(DOMAINS)
            refs = [s for s in truth[key] if s]
            if not refs:
                continue
            scored = [[(max(ndcg_at_k(r['ranks'][scope][a], t) for t in refs),
                        any(t.issubset(r['ranks'][scope][a]) for t in refs)) for a in ARMS] for r in variants]
            mean = np.array(scored).mean(axis=0)
            row = dict(paper=key[0], qid=key[1], ndcg=mean[:, 0].tolist(), complete=mean[:, 1].tolist(),
                       acted={a: sum(r['moves'][scope][a] is not None for r in variants) for a in variants[0]['moves'][scope]})
            rows.append(row)
        assert len(rows) == 1310
        scores = {field: compare(rows, [np.arange(len(rows))], ['QASPER'], [r['paper'] for r in rows], field)
                  for field in ('ndcg', 'complete')}
        reports[scope] = dict(rows=rows, scores=scores)
        print('QASPER promotion', scope, scores['ndcg']['macro'], flush=True)
    save(output('qasper', 'results'), dict(reports=reports, rank_sha256=packet['sha256']))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('freeze', 'grade'))
    parser.add_argument('dataset', choices=('native', 'qasper'))
    parser.add_argument('--root', type=Path, default=Path('D:/RETECO'))
    parser.add_argument('--external', type=Path, default=WORK)
    args = parser.parse_args()
    with threadpool_limits(limits=4):
        if args.dataset == 'native' and args.stage == 'freeze':
            freeze_native()
        elif args.dataset == 'native':
            grade_native(args.root)
        elif args.stage == 'freeze':
            freeze_qasper(args.external, args.root / 'experiments/two-sided-dense-20261203')
        else:
            grade_qasper(args.external)
