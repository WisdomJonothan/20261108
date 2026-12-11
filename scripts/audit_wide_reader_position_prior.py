"""Identify where inherited positions suppress or promote evidence-ballot candidates."""

import argparse
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np

from analyze_bright_boundary_transfer import paired_intervals
from audit_evidence_reading_width import RESERVES, WIDTHS, indexed, movements
from audit_swap_step_coverage import coverage
from conditional_residual_retrieval import file_sha, load, save
from coverage_cf_bound import read_steps
from eval_evidence_reasoner import shared_prefix_scale
from ir_metrics import ndcg_at_k
from official.scorer import load_qrels
from replay_evidence_ranking_consensus import reciprocal
from replay_incumbent_evidence import key


NARROW, _, WIDE = WIDTHS
ARMS = ('original', 'flat_tail', 'grade_only', 'crossed')


def replay(row):
    docs = row['docs']
    if len(set(docs)) != WIDE or set(docs) != row['grades'].keys():
        raise ValueError(f'Missing ordinal grades or duplicate documents for {key(row)}')
    position = shared_prefix_scale(1/np.log2(np.arange(WIDE)+2))
    grade = shared_prefix_scale([row['grades'][doc]['direct'] for doc in docs])
    plateau = position.copy()
    plateau[NARROW:] = position[NARROW-1]

    def ballot(scores):
        return [docs[i] for i in np.argsort(-scores, kind='stable')[:10]]

    original = ballot(position+grade)
    flat_tail = ballot(plateau+grade)
    grade_only = ballot(grade)
    first, second = row['original_votes']

    def fuse(a, b):
        return reciprocal([first, a, b, second], 60)

    rankings = {'original': fuse(original, original), 'flat_tail': fuse(flat_tail, flat_tail),
                'grade_only': fuse(grade_only, grade_only), 'crossed': fuse(original, grade_only)}
    before = row['rankings']
    if original != before['reasoned_60'] or original != before['verified_60'] or rankings['original'] != before['consensus_60']:
        raise ValueError(f'Original direct evidence and consensus must replay exactly for {key(row)}')
    return {'domain': row['domain'], 'qid': row['qid'], 'docs': docs,
            'normalized_grade': grade.tolist(), 'position_credit': position.tolist(),
            'evidence_ballots': {'original': original, 'flat_tail': flat_tail, 'grade_only': grade_only},
            'rankings': rankings, 'narrow_ranking': before['consensus_14'], 'archived_ranking': before['archived']}


def freeze(input_path, output):
    start = perf_counter()
    source = load(input_path)
    panel = source['panel']
    if panel not in RESERVES or not source['direct_only'] or len(indexed(source['rows'])) != RESERVES[panel]:
        raise ValueError('Use a frozen direct grade bank from a locked reading-width reserve')
    rows = [replay(row) for row in source['rows']]
    save(output, {'panel': panel, 'rows': rows, 'grade_bank_sha256': file_sha(input_path),
                  'replay_cpu_seconds': perf_counter()-start})


def changes(row, positive, steps):
    old = row['rankings']['original']
    previous_steps = coverage(old, steps)
    arms = {}
    for name, after in row['rankings'].items():
        found = coverage(after, steps)
        arms[name] = movements(old,after,positive) | {'added_steps': len(found-previous_steps),
                                                       'lost_steps': len(previous_steps-found)}
    return arms


def exposure(row, positive):
    fresh = (positive & set(row['docs'][NARROW:])) - set(row['narrow_ranking'])
    baseline = set(row['evidence_ballots']['original'])
    grade = set(row['evidence_ballots']['grade_only'])
    return {'both_ballots': sorted(fresh & baseline & grade),
            'grade_only_ballot': sorted((fresh & grade) - baseline),
            'original_only_ballot': sorted((fresh & baseline) - grade),
            'neither_ballot': sorted(fresh - (baseline | grade))}


def score(args):
    start = perf_counter()
    frozen = load(args.predictions)
    if file_sha(args.grade_bank) != frozen['grade_bank_sha256']:
        raise ValueError('The direct grade bank changed between prediction and scoring')
    domains = sorted({row['domain'] for row in frozen['rows']})
    paths = {d: (args.data_root/d/'qrels_train.txt', args.data_root/d/'qrels_steps_train.txt') for d in domains}
    positive = {d: load_qrels(paths[d][0]) for d in domains}
    steps = {d: read_steps(paths[d][1]) for d in domains}
    intervals_input, outcomes = [], []
    for row in frozen['rows']:
        d,q = key(row)
        gold = positive[d][q]
        available = exposure(row,gold)
        results = {name: ndcg_at_k(order,gold) for name,order in row['rankings'].items()}
        ballots = {name: ndcg_at_k(order,gold) for name,order in row['evidence_ballots'].items()}
        risk = changes(row,gold,steps[d].get(q,{}))
        for name, move in risk.items():
            observed = sum(move[k] for k in ('admission_ndcg','departure_ndcg','retained_ndcg'))
            if abs(observed-(results[name]-results['original']))>1e-12:
                raise ValueError(f'Unexpected nDCG attribution for {d}/{q} on {name}')
        intervals_input.append({'corpus_sha256': d, 'positive_ids': ['family:'+q.rsplit('_',1)[0],
                                                                     *('doc:'+x for x in sorted(gold))]})
        new = set().union(*available.values())
        arrival = {name: sorted(new & set(order)) for name,order in row['rankings'].items()}
        outcome = {'domain': d, 'qid': q, 'scores': results, 'ballots': ballots, 'moves': risk,
                   'exposed_by_ballot': available, 'new_positives_returned': arrival}
        if 'archived_ranking' in row:
            outcome['archived_score'] = ndcg_at_k(row['archived_ranking'],gold)
        outcomes.append(outcome)
    by_domain = [np.array([i for i,row in enumerate(outcomes) if row['domain']==d]) for d in domains]

    def macro(values):
        return mean(mean(values[i] for i in group) for group in by_domain)

    scores = {name: macro([row['scores'][name] for row in outcomes]) for name in ARMS}
    ballots = {name: macro([row['ballots'][name] for row in outcomes]) for name in outcomes[0]['ballots']}
    contrasts = [f'{a}_vs_original' for a in ARMS[1:]]
    related = np.array([[row['scores'][a]-row['scores']['original'] for a in ARMS[1:]] for row in outcomes])
    intervals = paired_intervals(intervals_input,by_domain,related,domains,contrasts)
    exposure_counts = {name: sum(len(r['exposed_by_ballot'][name]) for r in outcomes)
                       for name in outcomes[0]['exposed_by_ballot']}
    arrivals = {a: sum(len(r['new_positives_returned'][a]) for r in outcomes) for a in ARMS}
    moves = {a: {k: macro([r['moves'][a][k] for r in outcomes]) if k.endswith('_ndcg')
                 else sum(r['moves'][a][k] for r in outcomes) for k in outcomes[0]['moves'][a]} for a in ARMS}
    summary = {'scores': scores,'standalone_ballots': ballots,'new_positives_by_ballot': exposure_counts,
               'new_positives_returned': arrivals,'moves': moves}
    panel = frozen.get('panel','reserve-109')
    if panel=='reserve-242':
        archived = macro([row['archived_score'] for row in outcomes])
        effect = intervals['estimates']['crossed_vs_original']
        summary['archived_score'] = archived
        summary['advance'] = (effect['point']>=.010 and effect['shared_support_ci95'][0]>0
                              and scores['crossed']>=archived)
    save(args.output, summary | {'intervals': intervals,'rows': outcomes,'domains': domains,
                                 'panel':panel,
                                 'prediction_sha256':file_sha(args.predictions),
                                 'label_sha256':{f'{d}/{p.name}':file_sha(p) for d,ps in paths.items() for p in ps},
                                 'score_cpu_seconds':perf_counter()-start,'model_calls':0,'prompt_tokens':0,
                                 'gpu_seconds':0,'api_cost':0})


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('freeze','score'))
    cli.add_argument('--grade-bank', type=Path, required=True)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--data-root', type=Path)
    cli.add_argument('--predictions', type=Path)
    args = cli.parse_args()
    if args.output.exists():
        cli.error('Use a fresh output path')
    if args.stage=='freeze':
        freeze(args.grade_bank,args.output)
        return
    if not (args.data_root and args.predictions):
        cli.error('Scoring requires the data root and frozen predictions')
    score(args)


if __name__ == '__main__':
    main()
