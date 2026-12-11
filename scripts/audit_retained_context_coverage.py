"""Audit retained evidence and step coverage after a fixed rank-eight replacement."""

import argparse
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from time import perf_counter

import numpy as np

from analyze_bright_boundary_transfer import paired_intervals
from audit_swap_step_coverage import coverage
from conditional_residual_retrieval import file_sha, load, save
from coverage_cf_bound import read_steps
from score_anchor_inference import load as read_json


def key(row):
    return row['domain'], row['qid']


def inspect(row, steps, completed):
    before, candidates = row['current'], row['offers']
    retained = before[:7]+before[8:]
    shown = coverage(before[:2],steps)
    full = coverage(retained,steps)
    original = coverage(before,steps)
    best_pair = max((coverage(pair,steps) for pair in combinations(retained,2)),key=len)
    if not shown <= full <= original or len(best_pair) < len(shown):
        raise ValueError(f'Unexpected evidence sets for {key(row)}')
    attempts = []
    for doc in candidates:
        offers = coverage([doc],steps)
        short_gain, wide_gain = offers-shown, offers-full
        new = offers|full
        attempts.append(dict(candidate=doc, unseen_in_prompt=sorted(short_gain), added_to_retained=sorted(wide_gain),
                             already_retained_offscreen=sorted(short_gain-wide_gain),
                             added_to_original=sorted(new-original), lost_from_original=sorted(original-new)))
    result = dict(domain=row['domain'],qid=row['qid'],panel=row['panel'],steps=len(steps),
                  shown_steps=len(shown),retained_steps=len(full),best_two_steps=len(best_pair),
                  original_steps=len(original), offers=attempts)
    if completed:
        result['outcomes'] = {}
        for arm, order in completed['rankings'].items():
            if order[:7]!=before[:7] or order[8:]!=before[8:]:
                raise ValueError(f'Edited a retained ranking position for {key(row)}')
            observed = coverage(order,steps)
            result['outcomes'][arm] = dict(fraction=len(observed)/len(steps),gained=len(observed-original),lost=len(original-observed))
    return result


def summary(records, clusters):
    by_domain = defaultdict(list)
    for i,row in enumerate(records):
        by_domain[row['domain']].append(i)
    domains = sorted(by_domain)
    groups = [np.asarray(by_domain[d]) for d in domains]
    attempted = [offer for row in records for offer in row['offers']]
    stats = dict(questions=len(records),domains=len(domains),all_annotated_steps=sum(r['steps'] for r in records),
                 counts={name:sum(r[name] for r in records) for name in ('shown_steps','retained_steps','best_two_steps','original_steps')},
                 offers=len(attempted),apparent_novelty=sum(bool(a['unseen_in_prompt']) for a in attempted),
                 adds_to_retained=sum(bool(a['added_to_retained']) for a in attempted),
                 offscreen_only=sum(bool(a['unseen_in_prompt']) and not a['added_to_retained'] for a in attempted),
                 gains_original_step=sum(bool(a['added_to_original']) for a in attempted),
                 loses_original_step=sum(bool(a['lost_from_original']) for a in attempted))
    if 'outcomes' in records[0]:
        arms = records[0]['outcomes']
        if 'breadth' in arms:
            comparisons = (('breadth','first_two'),('breadth','current'))
        else:
            comparisons = (('contribution','context'),('contribution','current'),('context','direct'))
        values = np.asarray([[r['outcomes'][a]['fraction']-r['outcomes'][b]['fraction'] for a,b in comparisons] for r in records])
        stats['paired'] = paired_intervals(clusters,groups,values,domains,[f'{a}_vs_{b}' for a,b in comparisons])
        stats['step_edits'] = {arm: {field:sum(r['outcomes'][arm][field] for r in records) for field in ('gained','lost')}
                               for arm in records[0]['outcomes']}
    return stats


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('data-root','lock','output'):
        cli.add_argument(f'--{name}',type=Path,required=True)
    cli.add_argument('--scored',type=Path)
    args = cli.parse_args()
    if args.output.exists():
        cli.error('Use a fresh output path')
    t0 = perf_counter()
    lock = read_json(args.lock)
    if lock['smoke'] or len(lock['rows'])!=351:
        raise ValueError('Expected both full TRAIN reserves')
    completed = {key(r):r for r in load(args.scored)['records']} if args.scored else {}
    if args.scored and completed.keys()!={key(r) for r in lock['rows']}:
        raise ValueError('Predictions do not cover the frozen questions')
    sites = {d:args.data_root/d/'qrels_steps_train.txt' for d in {r['domain'] for r in lock['rows']}}
    read = {d:read_steps(p) for d,p in sites.items()}
    records,clusters = [],[]
    for row in lock['rows']:
        d,q = key(row)
        steps = read[d].get(q)
        if not steps:
            continue
        records.append(inspect(row,steps,completed.get((d,q))))
        clusters.append(dict(corpus_sha256=d,positive_ids=['family:'+q.rsplit('_',1)[0],
                               *('doc:'+doc for doc in sorted(set().union(*steps.values()))) ]))
    summaries = {}
    for panel in ('reserve-109','reserve-242','pooled'):
        indices = [i for i,r in enumerate(records) if r['panel']==panel or panel=='pooled']
        summaries[panel] = summary([records[i] for i in indices],[clusters[i] for i in indices])
    report = dict(summaries=summaries,rows=records,scope='document-level TRAIN step judgments',lock_sha256=file_sha(args.lock),
                  score_sha256=file_sha(args.scored) if args.scored else None,step_sources={d:file_sha(p) for d,p in sites.items()},
                  cpu_seconds=perf_counter()-t0,model_calls=0,prompt_tokens=0,api_cost=0)
    save(args.output,report)
    print(summaries,flush=True)


if __name__ == '__main__':
    main()
