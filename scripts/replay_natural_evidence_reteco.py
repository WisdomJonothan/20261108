"""Audit interval eligibility and transfer a fixed exchange model on RETECO train."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np

from coverage_cf_bound import ndcg10, read_qrels
from eval_evidence_preview_routing import FIT_PANELS, bootstrap, digest, group_by, labels_native, preview_matrix, read, swap, write
from eval_factorized_head_outcomes import DISCOUNTS, fit, select
from eval_locked_evidence_confirmation import clean, file_hash, normalized, source_group
from eval_natural_interval_selection import MAX_OPTIONS, dates
from fuse_scores import norm
from lib_reteco import read_jsonl, read_trec_run
from replay_temporal_binding import question


ARMS = ('base', 'direct', 'joint')
MAINTAINED_DEV = 0.40674178096988606


def archived_topics(files):
    rows = [r for path in files for r in read(path)['per_query']]
    if len(rows) != 883 or len({(r['domain'], r['qid']) for r in rows}) != len(rows):
        raise ValueError('Expected the distinct 883-topic training archive')
    return rows


def compatible(scope, interval):
    kind, cut = scope[:2]
    lo, hi = interval[:2]
    if kind == 'range':
        return lo <= scope[2] and hi >= cut
    if kind == 'eq':
        return lo <= cut <= hi
    return {'lt': hi < cut, 'le': hi <= cut, 'gt': lo > cut, 'ge': lo >= cut}[kind]


def scope_menu(text):
    separator = '[Additional excerpt]'
    start, menu, seen = 0, [], set()
    for piece in text.split(separator):
        for low, high, a, b in dates(piece):
            if (low, high) not in seen:
                seen.add((low, high))
                menu.append([low, high, start + a, start + b])
                if len(menu) == MAX_OPTIONS:
                    return menu
        start += len(piece) + len(separator)
    return menu


def scope_prepare(args):
    rows = []
    for r in archived_topics(args.archive):
        parsed = question(r['query'])
        scope = parsed[0] if parsed is not None else None
        menu = [scope_menu(excerpt) for excerpt in r['excerpts'][:4]] if scope else [[], [], [], []]
        matches = [any(compatible(scope, interval) for interval in m) for m in menu]
        rows.append({'qid': r['qid'], 'group': r['domain'], 'panel': r['panel'], 'base': r['current'],
                     'scope': scope, 'options': menu, 'has_compatible_pair': matches,
                     'menu_eligible': sum(bool(m) for m in menu) >= 2,
                     'calendar_can_distinguish': any(matches) and not all(matches)})
    print('RETECO scope input', len(rows), digest(rows), flush=True)
    return {'input_sha256': digest(rows), 'rows': rows}


def scope_evaluate(args):
    data = read(args.prepared)
    rows = data['rows']
    if digest(rows) != data['input_sha256']:
        raise ValueError('Frozen date inventory changed')
    gold = labels_native(args.data, rows)
    counts, values = {}, {}
    for r in rows:
        truth = gold[r['group'], r['qid']]
        base = ndcg10(r['base'], truth)
        perfect = max([base, *(ndcg10(swap(r['base'], 0, i), truth) for i in range(1, 4))])
        r['scores'] = {'base': base, 'unrestricted_oracle': perfect,
                       'scoped_oracle': perfect if r['scope'] else base,
                       'menu_oracle': perfect if r['menu_eligible'] else base,
                       'differing_menu_oracle': perfect if r['menu_eligible'] and r['calendar_can_distinguish'] else base}
    for name, subset in (('all', rows), *[(r, [x for x in rows if x['panel'] == r]) for r in sorted({x['panel'] for x in rows})]):
        groups = group_by(subset)
        counts[name] = {'topics': len(subset), 'scopes': dict(Counter(r['scope'][0] for r in subset if r['scope'])),
                        'with_two_menus': sum(r['menu_eligible'] for r in subset),
                        'two_menus_nonuniform_calendar_compatibility': sum(
                            r['menu_eligible'] and r['calendar_can_distinguish'] for r in subset),
                        'groups': {g: {'topics': len(batch), 'scoped': sum(bool(r['scope']) for r in batch),
                                       'menu_eligible': sum(r['menu_eligible'] for r in batch)} for g, batch in groups.items()},
                        'helped_oracle_topics': {metric: sum(r['scores'][metric] > r['scores']['base'] + 1e-12 for r in subset)
                                                 for metric in subset[0]['scores'] if metric != 'base'}}
        values[name] = {k: mean(mean(r['scores'][k] for r in group) for group in groups.values()) for k in subset[0]['scores']}
    print('RETECO scope oracle', {k: v for k, v in counts['all'].items() if k != 'groups'}, values['all'], flush=True)
    return data | {'counts': counts, 'macro_ndcg10': values}


def history_prepare(args):
    from audit_rejected_swap_evidence import read_documents
    from benchmark_pairwise_replacement_v2 import terms
    from score_specialist_shortlists import evidence

    start = perf_counter()
    raw = {r['id']: r['query'] for r in read_jsonl(args.data / 'history' / 'examples_train.jsonl')}
    held = read(args.confirmation)
    archived = {r['qid'] for r in archived_topics(args.archive) if r['domain'] == 'history'}
    excluded = archived | {r['qid'] for r in held['rows']}
    families = {source_group(q) for q in excluded}
    duplicates = {normalized(raw[q]) for q in excluded}
    qids = sorted(q for q in raw if q not in excluded and source_group(q) not in families and normalized(raw[q]) not in duplicates)
    if not (len(raw) == 561 and len(archived) == 233 and len(held['rows']) == 163 and len(qids) == 165):
        raise ValueError('Expected the remaining 165 History questions')
    dense, ce = read_trec_run(args.dense), read_trec_run(args.ce)
    starts = {}
    for q in qids:
        pool = dense[q][:100]
        rank_ids = [d for _, _, d in pool]
        old_scores = {d: s for _, s, d in ce[q]}
        if len(set(rank_ids)) != 100 or set(rank_ids) != old_scores.keys():
            raise ValueError(f'{q} does not have the common 100 candidates')
        value = norm([s for _, s, _ in pool], 'z') + norm([old_scores[d] for d in rank_ids], 'z')
        starts[q] = [d for d, _ in sorted(zip(rank_ids, value), key=lambda item: -item[1])[:10]]
    corpus = read_documents(args.data / 'history' / 'documents.jsonl', {d for rank in starts.values() for d in rank})
    rows = []
    for q in qids:
        query, rank = clean(raw[q]), starts[q]
        vocab = terms(query)
        rows.append({'group': 'history', 'qid': q, 'panel': 'history-complement-165', 'source_group': source_group(q),
                     'base': rank, 'query': query, 'excerpts': [evidence(corpus[d], vocab, 'dispersed') for d in rank]})
    manifest = [{'qid': r['qid'], 'base': r['base'], 'source_group': r['source_group'], 'query_sha256': digest(r['query']),
                 'excerpt_sha256': [digest(x) for x in r['excerpts']]} for r in rows]
    if len({r['source_group'] for r in rows}) != 165:
        raise ValueError('Expected distinct History source groups')
    print('History complement locked', len(rows), digest(rows), flush=True)
    return {'input_sha256': digest(rows), 'manifest': manifest, 'confirmation_input_sha256': held['input_sha256'],
            'run_sha256': {'dense': file_hash(args.dense), 'ce': file_hash(args.ce)}, 'rows': rows,
            'prepare_seconds': perf_counter() - start}


def official_prepare(args):
    start = perf_counter()
    source = read(args.official_inputs)['per_query']
    keys = {(r['domain'], r['qid']) for r in source}
    if len(source) != 519 or len(keys) != 519 or len({g for g, _ in keys}) != 13:
        raise ValueError('Expected the full archived official dev population')
    rows = []
    for r in source:
        if r['panel'] != 'official-519' or r['docs'][:10] != r['current'] or len(set(r['current'])) != 10:
            raise ValueError(f'Maintained official input drift on {r["qid"]}')
        rows.append({'group': r['domain'], 'qid': r['qid'], 'panel': r['panel'], 'source_group': source_group(r['qid']),
                     'query': r['query'], 'base': r['current'], 'excerpts': r['excerpts'][:10]})
    print('Official rank inputs locked', len(rows), digest(rows), flush=True)
    return {'input_sha256': digest(rows), 'protocol_sha256': file_hash(args.protocol),
            'official_archive_sha256': file_hash(args.official_inputs), 'rows': rows,
            'prepare_seconds': perf_counter() - start}


def exchange_score(args):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    data = read(args.prepared)
    if digest(data['rows']) != data['input_sha256']:
        raise ValueError('Prepared exchange inputs changed')
    official = args.stage == 'official-score'
    if official and data['protocol_sha256'] != file_hash(args.protocol):
        raise ValueError('The official protocol changed after preparation')
    native = read(args.native)
    fitting = [r for r in native['rows'] if r['panel'] in FIT_PANELS]
    if len(fitting) != 450:
        raise ValueError('Original model fit population changed')
    start = perf_counter()
    by_target = {g: [r for r in fitting if r['group'] != g] for g in group_by(data['rows'])}
    models = {g: fit(rows, labels_native(args.data, rows)) for g, rows in by_target.items()}
    n_fit = {g: len(rows) for g, rows in by_target.items()} if official else len(by_target['history'])
    fit_seconds = perf_counter() - start
    torch.set_num_threads(2)
    start = perf_counter()
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    enc = AutoModelForSequenceClassification.from_pretrained(args.model, local_files_only=True,
                                                             dtype=torch.bfloat16).to('cuda').eval()
    torch.cuda.synchronize()
    load_seconds = perf_counter() - start
    rows = []
    for r in data['rows']:
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        text = tok.decode(tok.encode(r['query'], max_length=192, truncation=True, add_special_tokens=False),
                          skip_special_tokens=True)
        batch = tok([text] * 10, r['excerpts'], padding=True, truncation='only_second', max_length=512, return_tensors='pt')
        n = int(batch['attention_mask'].sum())
        with torch.inference_mode():
            raw = enc(**batch.to('cuda')).logits[:, 0].float().tolist()
        torch.cuda.synchronize()
        work = {'inputs': 10, 'batches': 1, 'tokens': n, 'seconds': perf_counter() - start,
                'peak_mib': torch.cuda.max_memory_allocated() / 2**20}
        start = perf_counter()
        feat = r | {'raw': raw, 'coverage': preview_matrix(r['query'], r['excerpts']).tolist()}
        choices = select(feat, models[r['group']])
        direct = swap(r['base'], 0, int(np.argmax(norm(raw[:4], 'z') + norm(DISCOUNTS, 'z'))))
        work['decision_seconds'] = perf_counter() - start
        rows.append({k: r[k] for k in ('qid', 'group', 'source_group')} | {'raw': raw, 'coverage': feat['coverage'],
                     'joint_probabilities': choices['probabilities']['joint'],
                     'rankings': {'base': r['base'], 'direct': direct, 'joint': choices['rankings']['joint']}, 'work': work})
        if len(rows) % 30 == 0:
            print('Exchange topics scored', len(rows), '/', len(data['rows']), flush=True)
    return {k: v for k, v in data.items() if k != 'rows'} | {'rows': rows, 'predictions_sha256': digest(rows),
            'model': args.model.name, 'hardware': torch.cuda.get_device_name(), 'load_seconds': load_seconds,
            'fit_seconds': fit_seconds, 'fit_topics': n_fit}


def exchange_cost(rows):
    work = {k: mean(r['work'][k] for r in rows) for k in ('inputs', 'batches', 'tokens', 'seconds', 'decision_seconds')}
    work['peak_mib'] = max(r['work']['peak_mib'] for r in rows)
    work['queries_per_second'] = 1 / work['seconds']
    work['gpu_hours_per_1000'] = work['seconds'] / 3.6
    return work


def history_evaluate(args):
    scores = read(args.scores)
    rows = scores['rows']
    if digest(rows) != scores['predictions_sha256']:
        raise ValueError('Frozen History rankings changed')
    gold = labels_native(args.data, rows)
    for r in rows:
        truth = gold[r['group'], r['qid']]
        r['scores'] = {arm: ndcg10(rank, truth) for arm, rank in r['rankings'].items()}
    groups = defaultdict(list)
    for r in rows:
        groups[r['source_group']].append(r)
    samples = np.random.default_rng(20261129).integers(len(groups), size=(5000, len(groups)))
    effects = {}
    for arm, ref in (('joint', 'base'), ('direct', 'base'), ('joint', 'direct')):
        diff = np.asarray([mean(r['scores'][arm] - r['scores'][ref] for r in part) for part in groups.values()])
        effects[f'{arm}_minus_{ref}'] = {'point': float(diff.mean()),
                'ci95': np.quantile(diff[samples].mean(axis=1), [.025, .975]).tolist(),
                'improved': int((diff > 1e-12).sum()), 'harmed': int((diff < -1e-12).sum())}
    metrics = {arm: mean(r['scores'][arm] for r in rows) for arm in ARMS}
    print('RETECO History', metrics, effects, flush=True)
    return scores | {'ndcg10': metrics, 'effects': effects,
                     'swaps': {a: sum(r['rankings'][a] != r['rankings']['base'] for r in rows) for a in ARMS[1:]},
                     'cost': exchange_cost(rows)}


def official_evaluate(args):
    result = read(args.scores)
    rows = result['rows']
    if result['predictions_sha256'] != digest(rows) or result['protocol_sha256'] != file_hash(args.protocol):
        raise ValueError('The official ranks or criterion changed')
    groups = group_by(rows)
    if len(rows) != 519 or len(groups) != 13 or len({(r['group'], r['qid']) for r in rows}) != 519:
        raise ValueError('Incomplete official dev score packet')
    per_domain = {}
    for g, batch in groups.items():
        source = args.data / g
        if {r['id'] for r in read_jsonl(source / 'examples_dev.jsonl')} != {r['qid'] for r in batch}:
            raise ValueError(f'Official population changed for {g}')
        gold = read_qrels(source / 'qrels_dev.txt')
        for r in batch:
            r['scores'] = {arm: ndcg10(rank, gold[r['qid']]) for arm, rank in r['rankings'].items()}
        per_domain[g] = {arm: mean(r['scores'][arm] for r in batch) for arm in ARMS}
    macro = {a: mean(x[a] for x in per_domain.values()) for a in ARMS}
    if abs(macro['base'] - MAINTAINED_DEV) > 1e-9:
        raise ValueError('Maintained official value could not be reproduced')
    effects = {}
    for arm, ref in (('joint', 'base'), ('direct', 'base'), ('joint', 'direct')):
        deltas = {g: [r['scores'][arm] - r['scores'][ref] for r in batch] for g, batch in groups.items()}
        values = [delta for x in deltas.values() for delta in x]
        effects[f'{arm}_minus_{ref}'] = bootstrap(deltas) | {'micro': mean(values),
              'improved': sum(d > 1e-12 for d in values), 'harmed': sum(d < -1e-12 for d in values)}
    accepted = effects['joint_minus_base']['point'] >= .005 and all(
        effects[f'joint_minus_{r}']['ci95'][0] > 0 and effects[f'joint_minus_{r}']['minimum_group_omission'] > 0
        for r in ('base', 'direct'))
    print('Official dev', macro, 'promotion gate', accepted, 'effects', effects, flush=True)
    return result | {'macro_ndcg10': macro, 'per_domain': per_domain, 'effects': effects, 'accepted': accepted,
                     'swaps': {a: sum(r['rankings'][a] != r['rankings']['base'] for r in rows) for a in ARMS[1:]},
                     'cost': exchange_cost(rows)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest='stage', required=True)
    configs = {'scope-prepare': (scope_prepare, ()), 'scope-evaluate': (scope_evaluate, ('prepared', 'data')),
               'history-prepare': (history_prepare, ('data', 'confirmation', 'dense', 'ce')),
               'history-score': (exchange_score, ('prepared', 'native', 'data', 'model')),
               'history-evaluate': (history_evaluate, ('scores', 'data')),
               'official-prepare': (official_prepare, ('official-inputs', 'protocol')),
               'official-score': (exchange_score, ('prepared', 'native', 'data', 'model', 'protocol')),
               'official-evaluate': (official_evaluate, ('scores', 'data', 'protocol'))}
    for name, (_, paths) in configs.items():
        mode = modes.add_parser(name)
        for p in (*paths, 'output'):
            mode.add_argument(f'--{p}', type=Path, required=True)
        if name in ('scope-prepare', 'history-prepare'):
            mode.add_argument('--archive', type=Path, nargs=3, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Use a fresh output path')
    write(args.output, configs[args.stage][0](args))


if __name__ == '__main__':
    main()
