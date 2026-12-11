"""Replay and widen the evidence reader on two preserved RETECO TRAIN reserves."""

import argparse
from collections import defaultdict
import hashlib
import json
from math import fsum, log2
from pathlib import Path
from statistics import mean

import numpy as np

from analyze_bright_boundary_transfer import paired_intervals
from audit_grade_budget_reallocation import value, verify_original
from audit_rejected_swap_evidence import read_documents
from audit_swap_step_coverage import coverage
from compare_anchor_reference import load as read_json
from conditional_residual_retrieval import file_sha, load, save
from coverage_cf_bound import read_steps
from eval_anchor_reranker import write_checkpoint
from eval_evidence_reasoner import INSTRUCTION, shared_prefix_scale
from ir_metrics import ndcg_at_k
from lib_reteco import load_examples
from official.scorer import load_qrels
from replay_consensus_head import head
from replay_evidence_ranking_consensus import reciprocal
from replay_incumbent_evidence import PANELS, key, read_parts


WIDTHS = (14, 30, 60)
RESERVES = dict(zip(('reserve-109', 'reserve-242'), (109, 242), strict=True))
DOMAIN_COUNTS = {'reserve-109': 4, 'reserve-242': 13}
PIN = 'cdbee75f17c01a7cc42f958dc650907174af0554'


def indexed(rows):
    by_query = {key(row): row for row in rows}
    if len(by_query) != len(rows):
        raise ValueError('Query identities must be unique')
    return by_query


def read_reserve(archive_dir, panel):
    _, release, stem = next(item for item in PANELS if item[0] == panel)
    archive = archive_dir / f'{release}.tar.gz'
    wide, = read_parts(archive, 'wide60')
    votes, = read_parts(archive, 'consensus')
    final, = read_parts(archive, 'head')
    proof_parts = list(read_parts(archive, stem))
    if not proof_parts or any((part['model'], part['instruction'], part['evidence_mode']) !=
                              ('Qwen3-4B-Instruct-2507', INSTRUCTION, 'dispersed') for part in proof_parts):
        raise ValueError('The archived grader configuration changed')
    candidates = indexed(wide['queries'])
    orders = indexed(votes['per_query'])
    targets = indexed(final['per_query'])
    proofs = indexed([r for part in proof_parts for r in part['per_query']])
    if len(candidates) != RESERVES[panel] or not candidates.keys() == orders.keys() == targets.keys() == proofs.keys():
        raise ValueError('Reserve manifests, votes and evidence must cover the same topics')
    rows = []
    for identity, row in candidates.items():
        obs = proofs[identity]['observations']
        archived = targets[identity]['rankings']['verified_0.5']
        ballots = orders[identity]['rankings']
        verify_original(list(obs), obs, ballots, archived)
        if row['split'] != 'train' or len(set(row['docs'])) != WIDTHS[-1] or not set(obs) <= set(row['docs']):
            raise ValueError(f'Invalid nested evidence shortlist for {identity}')
        selected = list(obs) + [doc for doc in row['docs'] if doc not in obs]
        rows.append(row | {'docs': selected, 'archived': archived,
                           'upstream': ballots['current'], 'pointwise': ballots['pointwise']})
    return archive, rows


def write_inputs(args, rows, domain_count, provenance, *, expected=None):
    groups = defaultdict(list)
    for row in rows:
        groups[row['domain']].append(row)
    if len(groups) != domain_count:
        raise ValueError('Unexpected domain coverage in the archived reserve')
    args.work.mkdir(parents=True, exist_ok=False)
    sources = {}
    for domain, population in sorted(groups.items()):
        source = args.data_root / domain
        ids, texts = load_examples(source, 'train')
        queries = dict(zip(ids, texts, strict=True))
        for row in population:
            row['query'] = queries[row['qid']]
        wanted = {doc for row in population for doc in row['docs']}
        documents = read_documents(source / 'documents.jsonl', wanted)
        output = args.work / 'corpus' / domain / 'documents.jsonl'
        output.parent.mkdir(parents=True)
        with output.open('x', encoding='utf-8', newline='\n') as stream:
            for doc, content in sorted(documents.items()):
                stream.write(json.dumps({'id': doc, 'content': content}, ensure_ascii=False) + '\n')
        sources[domain] = {'corpus_subset_sha256': file_sha(output),
                           'train_examples_sha256': file_sha(source / 'examples_train.jsonl')}
    for width in (WIDTHS[0], WIDTHS[-1]):
        manifest = {'queries': [{k: r[k] for k in ('domain', 'qid', 'query', 'cohort', 'split')}
                                | {'docs': r['docs'][:width]} for r in rows]}
        write_checkpoint(args.work / f'width-{width}.json', manifest)
    public = [{k: v for k, v in row.items() if k != 'query'} |
              {'query_sha256': hashlib.sha256(row['query'].encode()).hexdigest()} for row in rows]
    packet = dict(panel=args.panel, rows=public, sources=sources, weights_revision=PIN, widths=WIDTHS,
                  manifests={str(w): file_sha(args.work / f'width-{w}.json') for w in (WIDTHS[0], WIDTHS[-1])})
    if expected is None:
        save(args.output, packet | provenance)
    elif any(packet[field] != expected[field] for field in ('panel','rows','sources','manifests','weights_revision')):
        raise ValueError('Reconstructed inputs differ from the published lock')
    print(f'Frozen {len(rows)} topics and {sum(len(r["docs"]) for r in rows)} evidence candidates', flush=True)


def prepare(args):
    archive, rows = read_reserve(args.archive_dir, args.panel)
    write_inputs(args, rows, DOMAIN_COUNTS[args.panel], dict(archive_sha256=file_sha(archive), archive=archive.name))


def measurements(path, inputs, width, *, model_name='Qwen3-4B-Instruct-2507-cdbee75', split='train'):
    actual = read_json(path)
    if (actual['model'], actual['instruction'], actual['evidence_mode']) != (
            model_name, INSTRUCTION, 'dispersed'):
        raise ValueError('Unexpected evidence model, prompt or excerpt selector')
    by_query = indexed(actual['per_query'])
    if by_query.keys() != {key(r) for r in inputs}:
        raise ValueError('Every locked query needs one measurement')
    fields = ('direct', 'input_tokens') if actual['direct_only'] else ('direct', 'reasoned', 'verified', 'input_tokens')
    per_assessment = 1 if actual['direct_only'] else 3
    bank = {}
    for row in inputs:
        q = key(row)
        obs = by_query[q]['observations']
        if by_query[q]['split'] != split or list(obs) != row['docs'][:width]:
            raise ValueError(f'Unexpected documents or split for {q}')
        bank[q] = {doc: {field: grades[field] for field in fields} for doc, grades in obs.items()}
        if any(len(o['input_tokens']) != per_assessment or min(o['input_tokens']) < 1 for o in bank[q].values()):
            raise ValueError(f'Incomplete token accounting for {q}')
    costs = actual['by_domain_cost']
    if costs.keys() != {r['domain'] for r in inputs}:
        raise ValueError('Missing execution cost by domain')
    seconds = fsum(c['seconds'] for c in costs.values())
    count = len(inputs)
    cost = {'queries': count, 'seconds': seconds, 'seconds_per_query': seconds/count,
            'query_throughput': count/seconds, 'gpu_hours_per_1000': seconds/count/3.6,
            'decisions_per_query': per_assessment*width,
            'input_tokens_per_query': mean(sum(sum(o['input_tokens']) for o in row.values()) for row in bank.values()),
            'peak_allocated_mib': max(c['peak_allocated_mib'] for c in costs.values()),
            'peak_reserved_mib': max(c['peak_reserved_mib'] for c in costs.values()),
            'batches': sum(c['batches'] for c in costs.values()), 'api_cost': 0, 'by_domain': costs}
    return bank, actual['direct_only'], cost


def votes_for_width(row, grades, width, direct_only):
    docs = row['docs'][:width]
    observed = {doc: grades[doc] for doc in docs}
    prior = shared_prefix_scale(1 / np.log2(np.arange(width) + 2))
    ballots = []
    for view in ('reasoned', 'verified'):
        raw = [r['direct'] if direct_only else value(r, view) for r in observed.values()]
        combined = prior + shared_prefix_scale(raw)
        ballots.append([docs[i] for i in np.argsort(-combined, kind='stable')[:10]])
    return consensus(row, observed, ballots, direct_only), ballots[0], ballots[1]


def consensus(row, grades, ballots, direct_only):
    order = reciprocal([row['upstream'], *ballots, row['pointwise']], 60)
    if not direct_only:
        order = head(order, row['pointwise'], grades, True, .5)
    return order


def predict(args):
    frozen = load(args.lock)
    inputs = frozen['rows']
    full, direct_only, cost = measurements(args.full, inputs, WIDTHS[-1])
    if args.reuse_direct_stage:
        if direct_only or args.narrow:
            raise ValueError('Direct-stage reuse requires one measured full three-pass run')
        full = {q: {doc: {'direct': grade['direct'], 'input_tokens': grade['input_tokens'][:1]}
                    for doc, grade in bank.items()} for q, bank in full.items()}
        direct_only = True
    narrow, narrow_cost = None, None
    if args.narrow:
        narrow, narrow_direct_only, narrow_cost = measurements(args.narrow, inputs, WIDTHS[0])
        if narrow_direct_only != direct_only:
            raise ValueError('Physical narrow and full runs must use the same grading mode')
    rows = []
    for row in inputs:
        q = key(row)
        orders = {'archived': row['archived']}
        tokens = {}
        for width in WIDTHS:
            order, reasoned, verified = votes_for_width(row, full[q], width, direct_only)
            orders.update({f'consensus_{width}': order, f'reasoned_{width}': reasoned, f'verified_{width}': verified})
            tokens[str(width)] = sum(sum(full[q][doc]['input_tokens']) for doc in row['docs'][:width])
        if not direct_only:
            orders['wide_reasoned_narrow_verified'] = consensus(row, full[q],
                (orders['reasoned_60'], orders['verified_14']), False)
            orders['narrow_reasoned_wide_verified'] = consensus(row, full[q],
                (orders['reasoned_14'], orders['verified_60']), False)
        if narrow is not None:
            orders['physical_14'], _, _ = votes_for_width(row, narrow[q], WIDTHS[0], direct_only)
        rows.append({'domain': q[0], 'qid': q[1], 'rankings': orders, 'docs': row['docs'],
                     'original_votes': [row['upstream'], row['pointwise']],
                     'tokens_by_width': tokens, 'grades': full[q], 'narrow_grades': narrow[q] if narrow else None})
    physical_mode = {'measurement_mode': 'three_pass'} if args.reuse_direct_stage else {}
    save(args.output, {'panel': frozen['panel'], 'lock_sha256': file_sha(args.lock), 'rows': rows,
                       'measurement_sha256': {path.name: file_sha(path) for path in (args.full,args.narrow) if path},
                       'direct_only': direct_only, 'full_cost': cost, 'narrow_cost': narrow_cost} | physical_mode)


def movements(before, after, positive):
    # Attribute the change to entrants, departures and the movement of positives kept in both lists.
    gains = {doc: 1/log2(i+2) for i, doc in enumerate(after) if doc in positive}
    prior = {doc: 1/log2(i+2) for i, doc in enumerate(before) if doc in positive}
    norm = fsum(1/log2(i+2) for i in range(min(len(positive), 10))) or 1.
    joined, left, kept = gains.keys() - prior.keys(), prior.keys() - gains.keys(), prior.keys() & gains.keys()
    return {'entrants': len(joined), 'departures': len(left),
            'admission_ndcg': fsum(gains[d] for d in joined)/norm,
            'departure_ndcg': -fsum(prior[d] for d in left)/norm,
            'retained_ndcg': fsum(gains[d]-prior[d] for d in kept)/norm}


def admitted_evidence(row, positive, steps):
    """Trace previously unread positives and missing steps to ballots and final results."""
    ranks = row['rankings']
    starting = set(ranks['consensus_14'])
    original_votes = set().union(*row['original_votes'])
    result = {}
    for width in WIDTHS[1:]:
        final = set(ranks[f'consensus_{width}'])
        first, second = (set(ranks[f'{v}_{width}']) for v in ('reasoned', 'verified'))
        added = set(row['docs'][WIDTHS[0]:width]) - starting
        offered = (first | second) & added
        available_steps = coverage(added, steps) - coverage(starting, steps)
        cells = []
        for doc in sorted(added & positive):
            votes = int(doc in first) + int(doc in second)
            returned = doc in final
            upstream = doc in original_votes
            if returned and votes == 0 and not upstream:
                raise ValueError(f'Unexpected unvoted positive in final rankings for {key(row)}')
            cells.append({'doc': doc, 'evidence_votes': votes, 'original_support': upstream, 'returned': returned})
        result[str(width)] = {'exposed': len(cells), 'nominated': sum(cell['evidence_votes']>0 for cell in cells),
                              'nominated_missed': sum(cell['evidence_votes']>0 and not cell['returned'] for cell in cells),
                              'returned': sum(cell['returned'] for cell in cells),
                              'returned_original_only': sum(cell['returned'] and cell['evidence_votes']==0 for cell in cells),
                              'available_steps': len(available_steps),
                              'nominated_steps': len(coverage(offered, steps) & available_steps),
                              'returned_steps': len(coverage(added & final, steps) & available_steps),
                              'positives': cells}
    return result


def evaluate(args):
    prediction = load(args.predictions)
    domains = sorted({r['domain'] for r in prediction['rows']})
    paths = {d: (args.data_root / d / 'qrels_train.txt', args.data_root / d / 'qrels_steps_train.txt') for d in domains}
    labels = {d: load_qrels(p[0]) for d,p in paths.items()}
    annotated = {d: read_steps(p[1]) for d,p in paths.items()}
    contrasts = [('consensus_60', 'consensus_14'), ('consensus_30', 'consensus_14'),
                 ('consensus_60', 'consensus_30'), ('consensus_60', 'archived'), ('verified_60', 'verified_14')]
    if not prediction['direct_only']:
        contrasts.extend((a,b) for a in ('wide_reasoned_narrow_verified','narrow_reasoned_wide_verified')
                         for b in ('consensus_14','consensus_60'))
    if prediction['narrow_cost']:
        contrasts.extend([('consensus_60', 'physical_14'), ('consensus_14', 'physical_14')])
    measures = [f'{a}_vs_{b}' for a,b in contrasts]
    outcomes, clusters, effects = [], [], []
    for row in prediction['rows']:
        d, q = key(row)
        gold = labels[d][q]
        steps = annotated[d].get(q, {})
        rankings = row['rankings']
        scores = {name: ndcg_at_k(order, gold) for name, order in rankings.items()}
        oracle = {str(width): ndcg_at_k(sorted(set(row['docs'][:width]) & gold), gold) for width in WIDTHS}
        moves = {name: movements(rankings[b], rankings[a], gold) for name,(a,b) in zip(measures, contrasts, strict=True)}
        values = [scores[a]-scores[b] for a,b in contrasts]
        for name, (a,b), delta in zip(measures, contrasts, values, strict=True):
            observed = moves[name]
            if abs(sum(observed[f'{move}_ndcg'] for move in ('admission','departure','retained'))-delta) > 1e-12:
                raise ValueError(f'Decomposed nDCG does not match {name} for {q}')
            before, after = coverage(rankings[b], steps), coverage(rankings[a], steps)
            observed.update(steps_gained=len(after-before), steps_lost=len(before-after))
        outcomes.append({'domain': d, 'qid': q, 'scores': scores, 'oracle': oracle, 'moves': moves,
                         'evidence_path': admitted_evidence(row, gold, steps)})
        clusters.append({'corpus_sha256': d, 'positive_ids': ['family:'+q.rsplit('_',1)[0], *('doc:'+x for x in sorted(gold))]})
        effects.append(values)
    by_domain = [np.array([i for i, row in enumerate(outcomes) if row['domain'] == d]) for d in domains]

    def macro(values):
        return float(mean(mean(values[idx] for idx in group) for group in by_domain))

    intervals = paired_intervals(clusters, by_domain, np.array(effects), domains, measures)
    primary = intervals['estimates'][measures[0]]
    threshold_met = not prediction['direct_only'] and primary['point'] >= .010 and primary['shared_support_ci95'][0] > 0
    advance = prediction['panel'] == 'reserve-109' and threshold_met
    cost = {k: prediction[k] for k in ('direct_only', 'full_cost', 'narrow_cost', 'measurement_mode') if k in prediction}
    cost['nested_input_tokens_per_query'] = {str(w): mean(row['tokens_by_width'][str(w)] for row in prediction['rows']) for w in WIDTHS}
    decisions_per_document = 1 if prediction['direct_only'] else 3
    cost['nested_logical_decisions_per_query'] = {str(w): w*decisions_per_document for w in WIDTHS}
    score_macro = {name: macro([r['scores'][name] for r in outcomes]) for name in outcomes[0]['scores']}
    oracle_macro = {name: macro([r['oracle'][name] for r in outcomes]) for name in outcomes[0]['oracle']}
    move_macro = {name: {k: macro([r['moves'][name][k] for r in outcomes]) if k.endswith('_ndcg')
                         else sum(r['moves'][name][k] for r in outcomes) for k in outcomes[0]['moves'][name]}
                  for name in measures}
    evidence_path = {width: {k: sum(r['evidence_path'][width][k] for r in outcomes)
                             for k in entry if k != 'positives'}
                     for width,entry in outcomes[0]['evidence_path'].items()}
    save(args.output, {'panel': prediction['panel'], 'domains': domains, 'scores': score_macro, 'oracle': oracle_macro,
                       'intervals': intervals, 'cost': cost, 'moves': move_macro, 'evidence_path': evidence_path,
                       'advance': advance, 'width_threshold_met': threshold_met, 'rows': outcomes,
                       'prediction_sha256': file_sha(args.predictions),
                       'label_sha256': {f'{d}/{p.name}': file_sha(p) for d, ps in paths.items() for p in ps}})
    print(json.dumps({'scores': score_macro, 'oracle': oracle_macro, 'primary': primary, 'advance': advance}), flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', nargs='?', default='prepare', choices=('prepare','predict','evaluate'))
    for name in ('archive-dir','data-root','work','lock','full','narrow','predictions'):
        cli.add_argument(f'--{name}', type=Path)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--panel', choices=tuple(RESERVES))
    cli.add_argument('--reuse-direct-stage', action='store_true',
                     help='Replay only the first stage of a measured three-pass bank and retain its physical cost')
    args = cli.parse_args()
    if args.output.exists():
        cli.error('Use a fresh output path')
    if args.reuse_direct_stage and args.stage != 'predict':
        cli.error('--reuse-direct-stage applies only to predict')
    required = {'prepare': ('archive_dir','data_root','work','panel'), 'predict': ('lock','full'),
                'evaluate': ('predictions','data_root')}
    for name in required[args.stage]:
        if getattr(args, name) is None:
            cli.error(f'--{name.replace("_", "-")} is required for {args.stage}')
    {'prepare': prepare, 'predict': predict, 'evaluate': evaluate}[args.stage](args)


if __name__ == '__main__':
    main()
