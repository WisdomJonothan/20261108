"""Compare what leaves the top ten after the same entrant takes the same position."""

import argparse
from collections import Counter, defaultdict
from math import isclose
from pathlib import Path
from time import perf_counter

import numpy as np

from analyze_bright_boundary_transfer import paired_intervals
from audit_consensus_promotion import DISCOUNT
from audit_head_evidence_gate import approves
from audit_promotion_landing import EXTERNAL, external_labels, key
from audit_reserve_evidence_slots import NATIVE, old_ballot
from audit_retained_evidence_pair import decide, descriptor
from audit_swap_step_coverage import coverage
from conditional_residual_retrieval import file_sha, load, save
from coverage_cf_bound import read_steps
from ir_metrics import ndcg_at_k
from official.scorer import load_qrels
from replay_incumbent_evidence import PANELS, read_parts
from score_anchor_inference import load as load_json


ROUTES = ('replace', 'insert', 'move_incumbent')
VARIANTS = ('direct', 'contribution')
RANKING_SOURCE = 'reserve_evidence_slots_predictions_20261211.json.gz'
PAIR_SOURCE = 'retained_evidence_pair_pinned_predictions_20261211.json.gz'
PAIR_LOCK = 'retained_evidence_pair_lock_20261211.json'


def edit(base, offer, slot):
    head, incumbent, middle, tail = base[:slot], base[slot], base[slot+1:-1], base[-1]
    return {'replace': [*head, offer, *middle, tail],
            'insert': [*head, offer, incumbent, *middle],
            'move_incumbent': [*head, offer, *middle, incumbent]}


def freeze_routes(base, offer, ballots, slot=7):
    if offer is None:
        return {'choice': 'unchanged', 'rankings': dict.fromkeys((*ROUTES, 'adaptive'), base)}
    rankings = edit(base, offer, slot)
    reference = rankings['replace']
    votes = {
        route: [sum(discount * (1/ranks[after] - 1/ranks[before])
                    for discount, before, after in zip(DISCOUNT[:10], reference, rankings[route], strict=True))
                for ranks in ballots]
        for route in ROUTES[1:]
    }
    decision = max(ROUTES, key=lambda name: min(votes.get(name, [0.])))
    rankings['adaptive'] = rankings[decision]
    if set(rankings['insert']) != set(rankings['move_incumbent']):
        raise ValueError('The two incumbent retention edits must keep identical membership')
    if any(len(set(rank)) != 10 or rank[slot] != offer for rank in rankings.values()):
        raise ValueError('All edited lists must share the same entrant and landing')
    return {'choice': decision, 'votes': votes, 'rankings': rankings}


def rank_maps(rankings):
    return [{d: i for i, d in enumerate(order, 1)} for order in rankings]


def freeze(root, output):
    start = perf_counter()
    files = [RANKING_SOURCE, PAIR_SOURCE, PAIR_LOCK]
    archived = load(root/RANKING_SOURCE)['panels']
    pairs = load(root/PAIR_SOURCE)
    lock = load_json(root/PAIR_LOCK)
    if not pairs['pinned'] or pairs['lock_sha256'] != file_sha(root/PAIR_LOCK) or list(map(descriptor, pairs['rows'])) != lock['rows']:
        raise ValueError('Require judgments from the frozen pinned 351-query trial')
    judgments = {key(r): r for r in pairs['rows']}
    populations = {}
    for panel, release, _ in PANELS:
        if panel not in NATIVE:
            continue
        filename = f'{release}.tar.gz'
        path = root/filename
        manifest, = read_parts(path, 'wide60')
        scores = [old_ballot(path, pattern, revision) for pattern, revision in (
            (r'old-pointwise(?:-p\d)?', '77d193c791ed757ca307ee72715aa132723da912'),
            (r'old-junior', '0101299a7937a016848d8d55b092f6e31cfa312d'))]
        original = {key(r): r for r in archived[panel]}
        rows = []
        for item in manifest['queries']:
            q = key(item)
            ballot = rank_maps([sorted(item['docs'], key=lambda d: -score[q][d]) for score in scores])
            judged = judgments[q]
            base, offers = judged['current'], judged['offers']
            if judged['panel'] != panel or base != original[q]['current'] or offers != original[q]['offers']['mean']:
                raise ValueError(f'Archived offers do not match for {q}')
            policies = {}
            for variant in VARIANTS:
                decided = decide(judged, variant, approves)
                offer = decided[7] if decided != base else None
                policies[variant] = freeze_routes(base, offer, ballot)
            rows.append(dict(domain=q[0], qid=q[1], current=base, offers=offers, policies=policies))
        populations[panel] = rows
        files.append(filename)
    all_native = [r for panel in NATIVE for r in populations[panel]]
    if len(all_native) != 351 or len({key(r) for r in all_native}) != 351 or judgments.keys() != {key(r) for r in all_native}:
        raise ValueError('Require all 351 distinct TRAIN reserves')
    for name in EXTERNAL:
        filename = f'boundary_replication_{name}_rankings_20261203.json.gz'
        sources = {key(r): r for r in load(root/filename)['rows']}
        populations[name] = []
        for r in archived[name]:
            d, q = key(r)
            base, offers = r['current'], r['offers']['mean']
            ranks = sources[d, q]['ranks']
            if base != ranks['tuned'][:10]:
                raise ValueError(f'Frozen external order differs for {q}')
            maps = rank_maps([ranks['tuned'], ranks['zero']])
            offer = offers[0] if sum(m[offers[0]] for m in maps) < sum(m[base[7]] for m in maps) else None
            policy = freeze_routes(base, offer, maps)
            populations[name].append(dict(domain=d, qid=q, current=base, offers=offers, policies={'mean_rank': policy}))
        files.append(filename)
    save(output, {'populations': populations, 'sources': {name: file_sha(root/name) for name in files},
                  'cpu_seconds': perf_counter()-start})


def score(ranking, before, positive, units):
    after = coverage(ranking, units)
    return dict(ndcg=ndcg_at_k(ranking, positive), gained=sorted(after-before), lost=sorted(before-after))


def oracle(row, slot, reference, before, positive, units):
    scores = {route: [reference] for route in ROUTES}
    for offer in row['offers']:
        for route, rank in edit(row['current'], offer, slot).items():
            scores[route].append(score(rank, before, positive, units))
    scores['any_route'] = [v for matches in scores.values() for v in matches]
    return {route: dict(ndcg=max(s['ndcg'] for s in acts),
                        preserves_support=max(s['ndcg'] for s in acts if not s['lost']))
            for route, acts in scores.items()}


def evaluate_rows(rows, labels, steps, corpus_hash=None):
    observed = []
    for row in rows:
        d, q = key(row)
        positive = labels[d, q]
        units = steps[d].get(q, {}) if corpus_hash is None else {doc: {doc} for doc in positive}
        base = row['current']
        before = coverage(base, units)
        reference = score(base, before, positive, units)
        policies = {}
        for name, policy in row['policies'].items():
            ranks = policy['rankings']
            outcomes = {arm: score(order, before, positive, units) for arm, order in ranks.items()}
            insertion, moved = (outcomes[route] for route in ROUTES[1:])
            if (insertion['gained'], insertion['lost']) != (moved['gained'], moved['lost']):
                raise ValueError(f'Identical membership affected support on {d}/{q}')
            if policy['choice'] != 'unchanged' and positive:
                # At rank eight the routes differ only in the ordering of the old eighth and ninth documents.
                swap_delta = ((base[8] in positive) - (base[7] in positive)) * (DISCOUNT[8]-DISCOUNT[9])
                swap_delta /= sum(DISCOUNT[:min(10, len(positive))])
                if not isclose(moved['ndcg'] - insertion['ndcg'], swap_delta, abs_tol=1e-12):
                    raise ValueError(f'Ordering-only attribution failed on {d}/{q}')
            policies[name] = dict(choice=policy['choice'], outcomes=outcomes,
                                  fixed_entrant_oracle=max(outcomes[k]['ndcg'] for k in ROUTES))
        oracle_by_slot = {rank: oracle(row, rank-1, reference, before, positive, units) for rank in (3, 8)}
        observed.append(dict(domain=d, qid=q, baseline=reference['ndcg'], annotated_support=bool(units),
                             original_support=len(before), policies=policies, oracle=oracle_by_slot,
                             grouping=dict(corpus_sha256=corpus_hash or d,
                                           positive_ids=sorted(positive) if corpus_hash else ['family:'+q.rsplit('_',1)[0],
                                                                                             *('doc:'+x for x in sorted(positive))])))
    return observed


def summarize(rows):
    by_domain = defaultdict(list)
    for i, row in enumerate(rows):
        by_domain[row['domain']].append(i)
    domains = sorted(by_domain)
    groups = [np.asarray(by_domain[d]) for d in domains]

    def macro(values):
        vector = np.asarray(values)
        return np.mean([vector[g].mean() for g in groups]).item()

    policy_summaries = {}
    baseline = macro([r['baseline'] for r in rows])
    for policy in rows[0]['policies']:
        selected = [r['policies'][policy] for r in rows]
        choices = Counter(r['choice'] for r in selected)
        stats = {}
        for arm in (*ROUTES, 'adaptive'):
            outcomes = [r['outcomes'][arm] for r in selected]
            stats[arm] = dict(ndcg=macro([s['ndcg'] for s in outcomes]),
                              steps_gained=sum(len(s['gained']) for s in outcomes),
                              steps_lost=sum(len(s['lost']) for s in outcomes),
                              evidence_exchanges=sum(bool(s['gained'] and s['lost']) for s in outcomes),
                              beneficial=sum(o['ndcg'] > r['baseline']+1e-12 for r,o in zip(rows,outcomes,strict=True)),
                              harmful=sum(o['ndcg'] < r['baseline']-1e-12 for r,o in zip(rows,outcomes,strict=True)))
        contrasts = [('adaptive', a) for a in ROUTES] + [('insert','replace'), ('move_incumbent','insert')]
        values = np.array([[r['outcomes'][a]['ndcg'] - r['outcomes'][b]['ndcg'] for a,b in contrasts] for r in selected])
        intervals = paired_intervals([r['grouping'] for r in rows], groups, values, domains,
                                     [f'{a}_vs_{b}' for a,b in contrasts])
        policy_summaries[policy] = dict(admissions=len(rows)-choices['unchanged'], choices=choices, routes=stats,
                                        fixed_entrant_oracle=macro([r['fixed_entrant_oracle'] for r in selected]), paired=intervals)
    bounds = {}
    subset = [i for i,r in enumerate(rows) if r['annotated_support']]
    support_groups = [[i for i in ix if rows[i]['annotated_support']] for ix in groups]
    for slot in (3, 8):
        bounds[slot] = {}
        for name in (*ROUTES, 'any_route'):
            ndcg = [r['oracle'][slot][name]['ndcg'] for r in rows]
            preserved = [r['oracle'][slot][name]['preserves_support'] for r in rows]
            cost = np.asarray(ndcg)-np.asarray(preserved)
            bounds[slot][name] = dict(ndcg=macro(ndcg), annotated_support_cost=float(np.mean([cost[ix].mean() for ix in support_groups if ix])),
                                      restricted_annotated_queries=int(np.count_nonzero(cost[subset] > 1e-12)))
    return dict(questions=len(rows), annotated_support_questions=len(subset), baseline=baseline,
                policies=policy_summaries, candidate_oracle=bounds)


def evaluate(root, data, frozen, output):
    start = perf_counter()
    predictions = load(frozen)
    if any(file_sha(root/name) != digest for name,digest in predictions['sources'].items()):
        raise ValueError('Rankings or model predictions changed after freeze')
    sets = predictions['populations']
    domains = {r['domain'] for name in NATIVE for r in sets[name]}
    qpaths = {d: data/d/'qrels_train.txt' for d in domains}
    spaths = {d: data/d/'qrels_steps_train.txt' for d in domains}
    sources = {f'{d}/{p.name}': file_sha(p) for paths in (qpaths, spaths) for d,p in paths.items()}
    labels = {(d,q): rel for d,p in qpaths.items() for q,rel in load_qrels(p).items()}
    steps = {d: read_steps(p) for d,p in spaths.items()}
    rows = {name: evaluate_rows(sets[name], labels, steps) for name in NATIVE}
    for name in EXTERNAL:
        external, reference, hashes = external_labels(root,name)
        rows[name] = evaluate_rows(sets[name], external, None, reference['rows'][0]['corpus_sha256'])
        sources.update(hashes)
    rows['reteco_351'] = [r for name in NATIVE for r in rows[name]]
    summaries = {name: summarize(records) for name,records in rows.items()}
    primary = [summaries[name]['policies']['direct']['paired']['estimates'] for name in (*NATIVE, 'reteco_351')]
    advances = (all(panel[f'adaptive_vs_{route}']['point'] > 0 for panel in primary[:2] for route in ROUTES)
                and primary[-1]['adaptive_vs_replace']['shared_support_ci95'][0] > 0)
    save(output, dict(summaries=summaries, rows={name: r for name,r in rows.items() if name != 'reteco_351'},
                      frozen_sha256=file_sha(frozen), qrels_sha256=sources, advance=advances,
                      cpu_seconds=perf_counter()-start, model_calls=0, prompt_tokens=0, gpu_seconds=0, api_cost=0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('freeze', 'score'))
    for name in ('archive-dir', 'output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    parser.add_argument('--data-root', type=Path)
    parser.add_argument('--predictions', type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Use a fresh output path')
    if args.stage == 'freeze':
        freeze(args.archive_dir, args.output)
        return
    if not (args.data_root and args.predictions):
        parser.error('Scoring needs the data root and frozen predictions')
    evaluate(args.archive_dir, args.data_root, args.predictions, args.output)


if __name__ == '__main__':
    main()
