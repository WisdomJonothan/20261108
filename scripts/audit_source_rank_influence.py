"""Audit the topic concentration and cutoff contribution of a fixed-membership reorder."""

import argparse
from collections import defaultdict
from math import fsum, log2
from pathlib import Path
from statistics import mean
from time import perf_counter, process_time

from conditional_residual_retrieval import file_sha, load, save
from cross_source_rank_roles import bright_labels, key
from evaluate_bright_full_pipeline import components
from ir_metrics import ndcg_at_k
from official.scorer import load_qrels


CUTS = ('first', 'second_or_third', 'fourth_to_ninth')
WEIGHTS = tuple(1/log2(k+1)-1/log2(k+2) for k in range(1,10))


def cutoff_changes(before, after, gold):
    if not len(before) == len(after) == len(set(before)) == 10 or set(before) != set(after):
        raise ValueError('This decomposition requires fixed and unique top-ten documents')
    ideal = fsum(1/log2(k+1) for k in range(1,min(len(gold),10)+1)) or 1.
    old = [d in gold for d in before]
    new = [d in gold for d in after]
    awards = [weight * (sum(new[:i])-sum(old[:i])) / ideal for i,weight in enumerate(WEIGHTS,1)]
    before_pos = {doc:i for i,doc in enumerate(before)}
    pairs = {'toward_positive':0,'away_from_positive':0,'equal_judgment':0}
    for i,d in enumerate(after):
        for e in after[i+1:]:
            if before_pos[d] > before_pos[e]:
                direction = 'equal_judgment' if (d in gold)==(e in gold) else (
                    'toward_positive' if d in gold else 'away_from_positive')
                pairs[direction] += 1
    cuts = dict(zip(CUTS,(awards[0],fsum(awards[1:3]),fsum(awards[3:])),strict=True))
    delta = ndcg_at_k(after,gold)-ndcg_at_k(before,gold)
    if abs(delta-fsum(cuts.values()))>1e-12:
        raise ValueError('Cutoff decomposition failed to reproduce nDCG')
    return dict(cutoffs=cuts,delta=delta,pairs=pairs)


def summarize(rows, cluster_ids):
    domains = defaultdict(list)
    clusters = defaultdict(list)
    for r,c in zip(rows,cluster_ids,strict=True):
        domains[r['domain']].append(r)
        clusters[c].append(r)
    stats = {d:(fsum(r['delta'] for r in q),len(q)) for d,q in domains.items()}
    total = fsum(s/n for s,n in stats.values())
    macro = total/len(stats)

    def without(removed):
        changes = defaultdict(list)
        for r in removed:
            changes[r['domain']].append(r['delta'])
        if any(len(v)>=stats[d][1] for d,v in changes.items()):
            return None
        shift = fsum((s-fsum(delta))/(n-len(delta))-s/n
                     for d,delta in changes.items() for s,n in (stats[d],))
        return (total+shift)/len(stats)

    def influence(blocks):
        values = [x for block in blocks if (x:=without(block)) is not None]
        return dict(low=min(values),high=max(values),valid=len(values))

    points = {d:s/n for d,(s,n) in stats.items()}
    return dict(queries=len(rows),domains=len(domains),macro_delta=macro,domain_delta=points,
                cutoff_macro={k:mean(mean(r['cutoffs'][k] for r in q) for q in domains.values()) for k in CUTS},
                query_signs=dict(positive=sum(r['delta']>1e-12 for r in rows),
                                 negative=sum(r['delta'] < -1e-12 for r in rows),
                                 unchanged=sum(abs(r['delta'])<=1e-12 for r in rows)),
                pair_counts={k:sum(r['pairs'][k] for r in rows) for k in rows[0]['pairs']},
                leave_one_query=influence(([r] for r in rows)),
                leave_one_component=influence(clusters.values()),
                leave_one_domain={d:(total-v)/(len(stats)-1) for d,v in points.items()})


def audit(args):
    began, cpu = perf_counter(), process_time()
    frozen, baseline_results = load(args.predictions), load(args.results)
    fingerprint = file_sha(args.predictions)
    if fingerprint != baseline_results['prediction_sha256'] or frozen['dataset'] != baseline_results['dataset']:
        raise ValueError('The ordering replay and scored rows differ')
    task = frozen['dataset']
    domains = {r['domain'] for r in frozen['rows']}
    if task=='reteco':
        labels = {d:load_qrels(args.data_root/d/'qrels_train.txt') for d in domains}
        flags = set()
    else:
        labels, _, flags = bright_labels(args.data_root,args.archive,domains)
    rows = []
    for row, reference in zip(frozen['rows'],baseline_results['rows'],strict=True):
        d,q = key(row)
        if key(reference) != (d,q):
            raise ValueError('Ordering replay and scored question keys differ')
        after = row['crossing']['all_source_rrf']['order_only']
        gold = labels[d][q]
        measured = cutoff_changes(row['baseline'],after,gold)
        if abs(measured['delta']-reference['effects']['all_source_rrf']['order_only_gain'])>1e-12:
            raise ValueError('Independently scored nDCG disagrees with the published ordering replay')
        component = {'component':row['component']} if task=='reteco' else {
            'corpus_sha256':row['corpus_sha256'],'positive_ids':sorted(gold)}
        rows.append(dict(domain=d,qid=q,overlap=(d,q) in flags)|measured|component)
    cluster = [r['component'] for r in rows] if task=='reteco' else components(rows)
    full = summarize(rows,cluster)
    subset = [(r,c) for r,c in zip(rows,cluster,strict=True) if not r['overlap']]
    clean = summarize(*zip(*subset,strict=True)) if task=='bright' else None
    if clean is not None and clean['queries']!=1377:
        raise ValueError('Unexpected BRIGHT overlap cohort')
    save(args.output,dict(dataset=task,full=full,overlap_removed=clean,method='all_source_rrf/order_only',
                          results_sha256=file_sha(args.results),prediction_sha256=fingerprint,
                          cost=dict(wall_seconds=perf_counter()-began,cpu_seconds=process_time()-cpu,
                                    gpu_seconds=0,model_calls=0,input_tokens=0,paid_api_calls=0),
                          rows=[{k:v for k,v in r.items() if k!='positive_ids'} for r in rows]))
    print(task,full,flush=True)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('predictions','results','archive','data-root','output'):
        cli.add_argument('--'+name,type=Path,required=True)
    args = cli.parse_args()
    if args.output.exists():
        cli.error('Use a fresh output path')
    audit(args)
