"""Compare simple rank aggregation at matched read budgets on independent data."""

import argparse
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np

from analyze_bright_boundary_transfer import paired_intervals
from audit_evidence_reading_width import movements
from audit_promotion_landing import external_labels
from audit_truncated_rrf_cutoff import EXTERNAL, orders
from conditional_residual_retrieval import file_sha, load, save
from ir_metrics import ndcg_at_k
from prepare_bright_full_pipeline import DOMAINS
from replay_evidence_ranking_consensus import pair_orders
from replay_incumbent_evidence import key
from score_query_fusion_ce import digest


BUDGETS = (14, 100)
METHODS = ('rrf60', 'rrf2', 'borda', 'majority')


def rankings(dense, zero, tuned):
    if len(dense) != 100 or any(len(r) != 100 or len(set(r)) != 100 or set(r) != set(dense) for r in (dense, zero, tuned)):
        raise ValueError('All three archives must rank the same 100 inputs')
    read = set(dense[:10])
    read.update([d for d in zero if d not in read][:4])
    ranked = {}
    for width, third in ((14, [d for d in tuned if d in read][:10]), (100, tuned[:10])):
        ballots = [dense[:10], zero[:10], third]
        simple, _ = orders(ballots)
        ranked[str(width)] = {m:simple[m] for m in METHODS[:-1]} | {'majority':pair_orders(ballots)['pair_majority']}
    return ranked


def freeze(archive, previous, output):
    start = perf_counter()
    prior = load(previous)['datasets']
    sources, data = {}, defaultdict(list)
    for name,count in EXTERNAL.items():
        path = archive/f'boundary_replication_{name}_rankings_20261203.json.gz'
        sources[path.name] = file_sha(path)
        old = {key(row): row['rankings'] for row in prior[name]}
        rows = load(path)['rows']
        if len(rows) != count or {key(r) for r in rows} != old.keys():
            raise ValueError(f'Mismatched prior independent rank panel {name}')
        for row in rows:
            ranks = rankings(row['dense'], row['ranks']['zero'], row['ranks']['tuned'])
            if ranks['14']['rrf60'] != old[key(row)]['current'] or ranks['14']['majority'] != old[key(row)]['global_ordinary']:
                raise ValueError('Fourteen-read ranks must reproduce the earlier comparison')
            data[name].append(dict(domain=row['domain'], qid=row['qid'], ranks=ranks))
    for domain in DOMAINS:
        path = archive/f'bright_full_pipeline_{domain}_rankings_20261202.json.gz'
        sources[path.name] = file_sha(path)
        packet = load(path)
        if not packet['no_gold_read'] or digest(packet['rows']) != packet['sha256']:
            raise ValueError(f'Invalid BRIGHT ranking release for {domain}')
        for row in packet['rows']:
            votes = row['ranks']
            ranks = rankings(votes['frozen/dense'], votes['frozen/zero_fusion'], votes['frozen/tuned_fusion'])
            data['bright'].append(dict(domain=row['domain'], qid=str(row['qid']), ranks=ranks))
    if len(data['bright']) != 1384 or len({key(r) for r in data['bright']}) != 1384:
        raise ValueError('Expected the full 12-collection BRIGHT release')
    save(output, dict(datasets=dict(data), sources=sources, prior_predictions_sha256=file_sha(previous),
                      freeze_cpu_seconds=perf_counter()-start))


def report(rows, supports):
    groups, clusters, values, attributions = defaultdict(list), [], [], []
    for i,row in enumerate(rows):
        gold, corpus, _ = supports[key(row)]
        groups[row['domain']].append(i)
        clusters.append(dict(corpus_sha256=corpus, positive_ids=sorted(gold)))
        values.append([[ndcg_at_k(row['ranks'][str(w)][m],gold) for m in METHODS] for w in BUDGETS])
        attributions.append([movements(row['ranks'][str(w)]['rrf60'], row['ranks'][str(w)]['majority'], gold)
                             for w in BUDGETS])
    values = np.array(values)
    strata = [np.array(indices) for indices in groups.values()]
    rows_out = [dict(domain=r['domain'], qid=r['qid'], scores=values[i].tolist(), effects=attributions[i])
                for i,r in enumerate(rows)]
    matrix = np.array([values[g].mean(axis=0) for g in strata]).mean(axis=0)
    contrasts = values[:, :, -1, None]-values[:, :, :-1]
    names = [f'{w}/majority_vs_{baseline}' for w in BUDGETS for baseline in METHODS[:-1]]
    interaction = contrasts[:,1,0]-contrasts[:,0,0]
    intervals = paired_intervals(clusters, strata, np.column_stack((contrasts.reshape(len(rows), -1), interaction)), list(groups),
                                 names+['majority_by_read_budget_interaction_vs_rrf60'])
    effects = {}
    keys = tuple(attributions[0][0])
    for j,w in enumerate(BUDGETS):
        terms = np.array([[v[j][k] for k in keys] for v in attributions])
        effects[str(w)] = {k: float(np.mean([terms[g,i].mean() for g in strata])) if k.endswith('_ndcg')
                           else int(terms[:,i].sum()) for i,k in enumerate(keys)}
        if not np.allclose(terms[:,2:].sum(axis=1), contrasts[:,j,0], rtol=0, atol=1e-12):
            raise ValueError('Document-level attribution must sum to the exact majority gain')
    return dict(scores={str(w):dict(zip(METHODS, scores.tolist(), strict=True)) for w,scores in zip(BUDGETS,matrix,strict=True)},
                paired=intervals, majority_vs_rrf60_movements=effects, queries=len(rows), rows=rows_out)


def score(archive, predictions, bright_labels, output):
    start = perf_counter()
    frozen = load(predictions)
    if any(file_sha(archive/path) != value for path,value in frozen['sources'].items()):
        raise ValueError('An input run changed before scoring')
    label_sources, outcomes = {}, {}
    for n,rows in frozen['datasets'].items():
        if n == 'bright':
            packet = load(bright_labels)
            if len(packet['rows']) != 1384 or digest(packet['rows']) != packet['sha256']:
                raise ValueError('Rebuild the verified BRIGHT gold ledger with the original evaluator')
            support = {(r['domain'],str(r['qid'])):(set(r['positive_ids']),r['corpus_sha256'],
                        r['native_exact_overlap'] or r['lexical_source_overlap']) for r in packet['rows']}
            label_sources[n] = {'graded_query_packet':file_sha(bright_labels)}
        else:
            labels, released, label_sources[n] = external_labels(archive, n)
            support = {key(r):(labels[key(r)],r['corpus_sha256'],False) for r in released['rows']}
        if support.keys() != {key(r) for r in rows}:
            raise ValueError(f'Judgments and predictions disagree for {n}')
        clean = [r for r in rows if not support[key(r)][2]]
        outcomes[n] = report(clean, support)
        if n == 'bright':
            if len(clean) != 1377:
                raise ValueError('BRIGHT source-overlap exclusion changed')
            outcomes['bright_all'] = report(rows, support)
    bright = outcomes['bright']['paired']['estimates']
    advance = (min(bright[f'14/majority_vs_{m}']['point'] for m in METHODS[:-1]) > 0
               and bright['14/majority_vs_rrf60']['point'] >= .005
               and bright['14/majority_vs_rrf60']['shared_support_ci95'][0] > 0
               and bright['100/majority_vs_rrf60']['point'] > 0)
    save(output, dict(datasets=outcomes, advance=advance, methods=METHODS, budgets=BUDGETS,
                      labels=label_sources, prediction_sha256=file_sha(predictions), cpu_seconds=perf_counter()-start,
                      model_calls=0, input_tokens=0, gpu_seconds=0, paid_api_calls=0))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    stages = cli.add_subparsers(dest='stage',required=True)
    for mode, flags in (('freeze', ('previous',)), ('score', ('predictions','bright-labels'))):
        sub = stages.add_parser(mode)
        for name in ('archive','output',*flags):
            sub.add_argument('--'+name, type=Path, required=True)
    args = cli.parse_args()
    if args.output.exists():
        cli.error('Use a fresh output path')
    if args.stage == 'freeze':
        freeze(args.archive,args.previous,args.output)
    else:
        score(args.archive,args.predictions,args.bright_labels,args.output)


if __name__ == '__main__':
    main()
