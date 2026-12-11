"""Attribute the one-promotion oracle ceiling to nested candidate sets."""

import argparse
from collections import defaultdict
import hashlib
import json
from math import isclose
from pathlib import Path
from time import perf_counter

import numpy as np

from analyze_bright_boundary_transfer import paired_intervals
from audit_consensus_promotion import position, promote
from audit_direct_promotion import holdout_records
from audit_head_evidence_gate import fixed_rows
from audit_promotion_landing import EXTERNAL, NATIVE, external_labels, key, native_labels
from conditional_residual_retrieval import file_sha, load as load_gzip, save
from ir_metrics import ndcg_at_k
from replay_incumbent_evidence import PANELS, read_parts
from replay_marginal_fusion_weights import prepare


SLOTS = {'any_1': (0, False), 'admit_2': (1, True), 'admit_8': (7, True)}


def union(left, right):
    return list(dict.fromkeys((*left, *right)))


def load_dense(root, keys):
    domains = defaultdict(set)
    for d, q in keys:
        domains[d].add(q)
    ranks, sources = {}, {}
    for d, queries in sorted(domains.items()):
        path = root / f'dense_mxbai_{d}_train.trec'
        by_query = defaultdict(dict)
        digest = hashlib.sha256()
        with path.open('rb') as stream:
            for line in stream:
                digest.update(line)
                if line.strip():
                    q, _, doc, rank, _, _ = line.decode('utf-8').split()
                    if q in queries:
                        if int(rank) in by_query[q]:
                            raise ValueError(f'Repeated dense rank for {d}/{q}')
                        by_query[q][int(rank)] = doc
        if by_query.keys() != queries:
            raise ValueError(f'Missing archived training retrieval for {d}')
        sources[path.name] = digest.hexdigest()
        for q, ordered in by_query.items():
            if sorted(ordered) != list(range(1, 1001)) or len(set(ordered.values())) != 1000:
                raise ValueError(f'Expected 1,000 distinct dense candidates for {d}/{q}')
            ranks[d, q] = [ordered[i] for i in range(1, 1001)]
    return ranks, sources


def load_sources(archive, runs):
    landing_path = archive / 'promotion_landing_predictions_20261211.json.gz'
    crossing_path = archive / 'crossing_gain_predictions_20261211.json.gz'
    source = load_gzip(landing_path)['panels']
    trials = {key(r): r['challenger'] for r in fixed_rows(load_gzip(crossing_path))}
    native = prepare(archive) + holdout_records(archive)
    original = {key(r): r for r in native}
    ranks, dense_hashes = load_dense(runs, original)
    wide = {}
    for name, release, _ in PANELS:
        if name in ('reserve-109', 'reserve-242'):
            manifest, = read_parts(archive / f'{release}.tar.gz', 'wide60')
            for row in manifest['queries']:
                docs = row['docs']
                if len(docs) != len(set(docs)) or len(docs) != 60 or key(row) in wide:
                    raise ValueError('Require 60 distinct archived candidates per reserve question')
                wide[key(row)] = docs
    rows = {}
    source_files = [landing_path.name, crossing_path.name, 'paired-membership-20261127.tar.gz',
                    'evidence_consensus_head_holdout_20261126.json', 'evidence_ranking_consensus_20261126.tar.gz',
                    'evidence_reasoner_holdout_scores_20261125.tar.gz', *(f'{r}.tar.gz' for _, r, _ in PANELS)]
    for name, panel in source.items():
        if name in EXTERNAL:
            source_file = f'boundary_replication_{name}_rankings_20261203.json.gz'
            source_files.append(source_file)
            pool = {key(row): row['ranks']['tuned'] for row in load_gzip(archive / source_file)['rows']}
            lock_file = f'{name}_external_head_transfer_lock_20261211.json'
            source_files.append(lock_file)
            from score_anchor_inference import load

            lock = {key(row): row['challenger'] for row in load(archive / lock_file)['rows']}
        result = []
        for row in panel:
            ident, current = key(row), row['rankings']['current']
            if name in NATIVE:
                prior = original[ident]
                proof = list(prior['proof'])
                if len(proof) != 14 or prior['current'] != current:
                    raise ValueError(f'Original grades or top ten differ for {ident}')
                nominee = trials.get(ident)
                if nominee and nominee not in proof:
                    raise ValueError(f'The original nominee was not graded for {ident}')
                sets = {'proof': proof, 'dense100': union(proof, ranks[ident][:100]),
                        'dense1000': union(proof, ranks[ident])}
                given = wide.get(ident)
                if given:
                    if not set(proof) <= set(given):
                        raise ValueError(f'Graded document missing from the wide shortlist for {ident}')
                    sets |= {'wide60': given, 'wide_plus_dense100': union(given, ranks[ident][:100])}
            else:
                if len(pool[ident]) != len(set(pool[ident])) or len(pool[ident]) != 100 or pool[ident][:10] != current:
                    raise ValueError(f'External pool or top ten differs for {ident}')
                nominee, sets = lock.get(ident), {'dense100': pool[ident]}
                if nominee and nominee not in pool[ident]:
                    raise ValueError(f'External nomination is outside the recorded pool for {ident}')
            approved = row['nominee']
            if approved and approved != nominee:
                raise ValueError(f'Approved nominee differs from original proposal for {ident}')
            candidates = {'approved': [approved] if approved else [], 'nominated': [nominee] if nominee else []} | sets
            result.append(dict(domain=ident[0], qid=ident[1], current=current, candidates=candidates))
        rows[name] = result
    hashes = {'archives': {name: file_sha(archive/name) for name in source_files}, 'train_retrieval_runs': dense_hashes}
    return rows, hashes


def manifest(rows, sources):
    return dict(sources=sources, query_counts={name: len(p) for name, p in rows.items()},
                ordered_candidate_sha256=hashlib.sha256(json.dumps(rows, separators=(',', ':')).encode()).hexdigest())


def oracle(order, candidates, gold, cutoff, outsiders_only, baseline):
    gain, best = 0., None
    for doc in candidates:
        if doc not in gold or position(order, doc) <= cutoff or (outsiders_only and doc in order):
            continue
        change = ndcg_at_k(promote(order, doc, cutoff), gold)-baseline
        if change > gain+1e-12:
            gain, best = change, doc
    return {'gain': gain, 'document': best}


def evaluate_panel(name, rows, labels, published, comparisons, sets):
    started = perf_counter()
    groups = sorted({row['domain'] for row in rows})
    indices = [np.array([i for i, row in enumerate(rows) if row['domain'] == d]) for d in groups]
    scores, clusters = [], []
    for row in rows:
        d, q = key(row)
        gold = labels[d, q]
        baseline = ndcg_at_k(row['current'], gold)
        suites = {scope: {kind: oracle(row['current'], row['candidates'][scope], gold, cutoff, outsiders, baseline)
                          for kind, (cutoff, outsiders) in SLOTS.items()} for scope in sets}
        scores.append(dict(domain=d, qid=q, baseline=baseline, bounds=suites))
        if name in NATIVE:
            clusters.append(dict(corpus_sha256=d, positive_ids=['family:'+q.rsplit('_',1)[0], *('doc:'+doc for doc in sorted(gold))]))
        else:
            clusters.append(dict(corpus_sha256=published['rows'][0]['corpus_sha256'], positive_ids=sorted(gold)))

    def macro(values):
        values = np.asarray(values)
        return np.mean([values[group].mean(axis=0) for group in indices], axis=0)

    ceiling = {scope: {kind: dict(gain=float(macro([r['bounds'][scope][kind]['gain'] for r in scores])),
                                 queries=sum(r['bounds'][scope][kind]['document'] is not None for r in scores))
                       for kind in SLOTS} for scope in sets}
    contrasts = [(after, before, rule) for after, before in comparisons for rule in SLOTS]
    deltas = np.array([[r['bounds'][after][rule]['gain']-r['bounds'][before][rule]['gain']
                        for after, before, rule in contrasts] for r in scores])
    if (deltas < -1e-12).any():
        raise ValueError('A wider nested candidate set has a lower oracle')
    intervals = paired_intervals(clusters, indices, deltas, groups,
                                 [f'{after}_vs_{before}_{rule}' for after, before, rule in contrasts])
    return dict(queries=len(rows), baseline=float(macro([r['baseline'] for r in scores])), ceilings=ceiling,
                increments=intervals, cpu_seconds=perf_counter()-started, rows=scores)


def evaluate(args, rows, frozen):
    comparisons, results, sources = {}, {}, {}
    landed = load_gzip(args.archive_dir / 'promotion_landing_results_20261211.json.gz')['panels']
    for name, panel in rows.items():
        if name in NATIVE:
            labels, published, hashes = native_labels(args.data_root, args.archive_dir, [r['domain'] for r in panel])
            sets = ('approved', 'nominated', 'proof', 'dense100', 'dense1000')
        else:
            labels, published, hashes = external_labels(args.archive_dir, name)
            sets = ('approved', 'nominated', 'dense100')
        comparisons[name] = list(zip(sets[1:], sets[:-1]))
        result = evaluate_panel(name, panel, labels, published, comparisons[name], sets)
        if not isclose(result['baseline']+result['ceilings']['approved']['any_1']['gain'],
                       landed[name]['scores']['best_allowed'], abs_tol=1e-12):
            raise ValueError(f'Failed the known approved-candidate ceiling for {name}')
        results[name] = result
        sources.update(hashes)
        print(name, 'baseline', result['baseline'], 'ceilings', result['ceilings'], flush=True)
        wide = [row for row in panel if 'wide60' in row['candidates']]
        if wide:
            sets = ('proof', 'wide60', 'wide_plus_dense100')
            results['reteco_reserves_351'] = evaluate_panel(name, wide, labels, published, list(zip(sets[1:], sets[:-1])), sets)
    if results['reteco_reserves_351']['queries'] != 351:
        raise ValueError('Expected the two preserved 60-document reserves')
    save(args.output, dict(panels=results, frozen=frozen, label_sha256=sources,
                           added_model_calls=0, prompt_tokens=0, gpu_seconds=0, api_cost=0))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('freeze', 'score'))
    for name in ('archive-dir', 'train-runs', 'output'):
        cli.add_argument(f'--{name}', type=Path, required=True)
    cli.add_argument('--data-root', type=Path)
    cli.add_argument('--lock', type=Path)
    args = cli.parse_args()
    if args.output.exists() or args.stage == 'score' and not (args.data_root and args.lock):
        cli.error('Use a fresh output and supply the lock and data root for scoring')
    rows, sources = load_sources(args.archive_dir, args.train_runs)
    frozen = manifest(rows, sources)
    if args.stage == 'freeze':
        args.output.write_text(json.dumps(frozen, indent=2)+'\n', encoding='utf-8')
        print(frozen['query_counts'])
    else:
        if json.loads(args.lock.read_bytes()) != frozen:
            raise ValueError('Candidate sets or inputs differ from the frozen manifest')
        evaluate(args, rows, frozen)


if __name__ == '__main__':
    main()
