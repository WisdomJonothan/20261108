"""Replay a fixed explanation budget after direct assessment of the whole shortlist."""

import argparse
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np

from analyze_bright_boundary_transfer import paired_intervals
from audit_evidence_reading_width import indexed, movements
from audit_swap_step_coverage import coverage
from conditional_residual_retrieval import file_sha, load, save
from coverage_cf_bound import read_steps
from eval_evidence_reasoner import shared_prefix_scale
from ir_metrics import ndcg_at_k
from official.scorer import load_qrels
from replay_consensus_head import head
from replay_evidence_ranking_consensus import reciprocal
from replay_incumbent_evidence import key


BUDGET = 14
SELECTORS = ('prefix', 'highest_direct', 'cutoff', 'sensitivity')
ARMS = ('all_direct', *SELECTORS, 'all_explained')
CONTRASTS = tuple(('sensitivity', ref) for ref in ('prefix','highest_direct','cutoff','all_direct','all_explained')) + (
    ('prefix','all_direct'), ('all_explained','all_direct'), ('prefix','all_explained'))
DISCOUNT = 1 / np.log2(np.arange(10)+2)


def discounts(order):
    return dict(zip(order, DISCOUNT, strict=True))


def dcg_sensitivity(base, possible):
    after = discounts(possible)
    return sum(abs(after.get(doc,0.)-base.get(doc,0.)) for doc in sorted(after.keys() | base.keys()))/2


def rank_with_explanations(docs, prior, upstream, specialist, direct, explained):
    inferred = [explained[d]['reasoned'] if d in explained else direct[d] for d in docs]
    verified = [explained[d]['reasoned'] if d in explained and explained[d]['verified'] else direct[d] for d in docs]
    votes = []
    for values in (inferred,verified):
        scores = prior+shared_prefix_scale(values)
        votes.append([docs[i] for i in np.argsort(-scores,kind='stable')[:10]])
    merged = reciprocal([upstream,*votes,specialist],60)
    return head(merged,specialist,explained,True,.5)


def replay(row):
    docs, by_doc = row['docs'], row['grades']
    if len(docs) != 60 or list(by_doc) != docs or any(len(o['input_tokens'])!=3 for o in by_doc.values()):
        raise ValueError(f'Expected the complete three-stage bank for {key(row)}')
    upstream, specialist = row['original_votes']
    prior = shared_prefix_scale(1/np.log2(np.arange(len(docs))+2))
    direct_by_doc = {d:by_doc[d]['direct'] for d in docs}
    direct = np.asarray([direct_by_doc[d] for d in docs])
    normalized = prior + shared_prefix_scale(direct)
    grade_scale = max(float(direct[:BUDGET].std()),1e-8)

    def ballot(values):
        return [docs[i] for i in np.argsort(-values,kind='stable')[:10]]

    def fuse(first, second):
        return reciprocal([upstream,first,second,specialist],60)

    direct_ballot = ballot(normalized)
    baseline = fuse(direct_ballot,direct_ballot)
    before = discounts(baseline)
    direct_order = np.argsort(-normalized,kind='stable').tolist()
    impacts = []
    for i,value in enumerate(direct):
        options = []
        for sign in (-1,1):
            moved = normalized.copy()
            moved[i] += (min(3.,max(0.,value+sign))-value)/grade_scale
            changed = ballot(moved)
            options.append(dcg_sensitivity(before,fuse(changed,changed)))
        impacts.append(max(options))
    cutoff_order = sorted(enumerate(direct_order,1),key=lambda pair:abs(pair[0]-10.5))
    selected = dict(all_direct=[],prefix=docs[:BUDGET],highest_direct=[docs[i] for i in direct_order[:BUDGET]],
                    cutoff=[docs[i] for _,i in cutoff_order[:BUDGET]],
                    sensitivity=[docs[i] for i in sorted(direct_order,key=lambda i:-impacts[i])[:BUDGET]],all_explained=docs)
    if any(len(set(selected[a]))!=BUDGET for a in SELECTORS):
        raise ValueError('The explanation budget is inconsistent')

    def final(read):
        measured = {doc:by_doc[doc] for doc in read}
        return rank_with_explanations(docs,prior,upstream,specialist,direct_by_doc,measured)

    rankings = {a:final(selection) for a,selection in selected.items()}
    if rankings['all_direct']!=baseline or rankings['all_explained']!=row['rankings']['consensus_60']:
        raise ValueError(f'Full or all-direct endpoint failed to replay for {key(row)}')
    cheap_tokens = sum(o['input_tokens'][0] for o in by_doc.values())
    costs = {a:dict(calls=60+2*len(selection),input_tokens=cheap_tokens+
                    sum(sum(by_doc[d]['input_tokens'][1:]) for d in selection)) for a,selection in selected.items()}
    if costs['all_explained']['input_tokens']!=row['tokens_by_width']['60']:
        raise ValueError('Full input workload differs from the original archive')
    return dict(domain=row['domain'],qid=row['qid'],selected=selected,rankings=rankings,costs=costs,
                per_document_dcg_sensitivity=dict(zip(docs,impacts,strict=True)))


def freeze(source, output):
    start = perf_counter()
    archived = load(source)
    if archived['panel']!='reserve-109' or archived['direct_only'] or len(indexed(archived['rows']))!=109:
        raise ValueError('Expected the complete 109-query three-pass release')
    frozen = [replay(row) for row in archived['rows']]
    save(output,dict(rows=frozen,source_sha256=file_sha(source),cpu_freeze_seconds=perf_counter()-start,
                     full_measured_cost=archived['full_cost'],narrow_measured_cost=archived['narrow_cost']))


def evaluate(rows, labels, annotations):
    groups, clusters, outcomes = defaultdict(list), [], []
    for i,row in enumerate(rows):
        d,q = key(row)
        gold, steps = labels[d][q], annotations[d].get(q,{})
        groups[d].append(i)
        clusters.append(dict(corpus_sha256=d,positive_ids=['family:'+q.rsplit('_',1)[0],*('doc:'+doc for doc in sorted(gold))]))
        ranks = row['rankings']
        scores = {a:ndcg_at_k(order,gold) for a,order in ranks.items()}
        effect = movements(ranks['prefix'],ranks['sensitivity'],gold)
        changes = {a:movements(ranks['all_direct'],order,gold) for a,order in ranks.items()}
        if abs(sum(effect[k] for k in ('admission_ndcg','departure_ndcg','retained_ndcg'))
               -(scores['sensitivity']-scores['prefix']))>1e-12:
            raise ValueError(f'Protected action attribution does not sum for {d}/{q}')
        outcomes.append(dict(domain=d,qid=q,scores=scores,sensitivity_vs_prefix=effect,vs_direct=changes,
                             steps={a:len(coverage(order,steps)) for a,order in ranks.items()},
                             selected_positives={a:len(set(docs)&gold) for a,docs in row['selected'].items()}))
    indices = [np.asarray(g) for g in groups.values()]
    values = np.asarray([[r['scores'][a]-r['scores'][b] for a,b in CONTRASTS] for r in outcomes])
    intervals = paired_intervals(clusters,indices,values,list(groups),[f'{a}_vs_{b}' for a,b in CONTRASTS])
    score_values = np.asarray([[r['scores'][a] for a in ARMS] for r in outcomes])
    macro = dict(zip(ARMS,np.mean([score_values[g].mean(axis=0) for g in indices],axis=0).tolist(),strict=True))
    primary = intervals['estimates']['sensitivity_vs_prefix']
    advance = (primary['point']>=.005 and primary['shared_support_ci95'][0]>0
               and macro['sensitivity']>max(macro[a] for a in ('highest_direct','cutoff'))
               and macro['sensitivity']>=macro['all_explained'])
    calls = {a:dict(logical_calls_per_query=float(np.mean([r['costs'][a]['calls'] for r in rows])),
                    input_tokens_per_query=float(np.mean([r['costs'][a]['input_tokens'] for r in rows]))) for a in ARMS}
    return dict(scores=macro,intervals=intervals,rows=outcomes,cost_replay=calls,advance=advance)


def score(predictions, data, output):
    start = perf_counter()
    frozen = load(predictions)
    rows = frozen['rows']
    if len(indexed(rows))!=109:
        raise ValueError('Expected every locked TRAIN prediction')
    paths = {domain:(data/domain/'qrels_train.txt',data/domain/'qrels_steps_train.txt')
             for domain in sorted({r['domain'] for r in rows})}
    report = evaluate(rows,{d:load_qrels(p[0]) for d,p in paths.items()},{d:read_steps(p[1]) for d,p in paths.items()})
    save(output,report | dict(predictions_sha256=file_sha(predictions),
         label_sha256={f'{d}/{p.name}':file_sha(p) for d,ps in paths.items() for p in ps},
         full_measured_cost=frozen['full_measured_cost'],narrow_measured_cost=frozen['narrow_measured_cost'],
         cpu_score_seconds=perf_counter()-start,replay_model_calls=0,replay_input_tokens=0,replay_gpu_seconds=0,paid_api_calls=0))
    print(report['scores'],report['advance'],flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    modes = cli.add_subparsers(dest='mode',required=True)
    for mode,inputs in (('freeze',('source',)),('score',('predictions','data-root'))):
        sub = modes.add_parser(mode)
        for flag in (*inputs,'output'):
            sub.add_argument('--'+flag,type=Path,required=True)
    args = cli.parse_args()
    if args.output.exists():
        cli.error('Use a fresh output path')
    if args.mode=='freeze':
        freeze(args.source,args.output)
    else:
        score(args.predictions,args.data_root,args.output)


if __name__=='__main__':
    main()
