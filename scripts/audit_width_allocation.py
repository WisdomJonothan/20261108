"""Allocate a fixed wide-reading budget using only the first fourteen grades."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np

from analyze_bright_boundary_transfer import paired_intervals
from audit_evidence_reading_width import indexed
from audit_grade_budget_reallocation import value
from audit_support_disjoint_width import PANEL
from conditional_residual_retrieval import file_sha, load, save
from official.scorer import load_qrels
from replay_incumbent_evidence import key


DISCOVERY = ('evidence_reading_width_109_three_pass_{}_20261211.json.gz',
             'evidence_reading_width_242_three_pass_{}_20261212.json.gz')
FEATURES = ('unread_pointwise', 'top5_agreement', 'unread_consensus', 'verified_usable',
            'verified_grade_spread', 'reader_ballot_agreement')
ROUTES = ('unread', 'total', 'membership')
CONTROLS = ('all14', 'all30', 'all60', 'uniform_budget')


def features(row):
    prefix = row['docs'][:14]
    grades = [row['grades'][doc] for doc in prefix]
    first, second = row['original_votes']
    ranks = row['rankings']
    return [len(set(second)-set(prefix)), len(set(first[:5])&set(second[:5])),
            len(set(ranks['consensus_14'])-set(prefix)),
            sum(g['verified'] and g['reasoned']>=2 for g in grades),
            float(np.std([value(g,'verified') for g in grades])),
            len(set(ranks['reasoned_14'])&set(ranks['verified_14']))]


def by_domain(rows):
    groups = defaultdict(list)
    for index,row in enumerate(rows):
        groups[row['domain']].append(index)
    return {d:np.asarray(i) for d,i in sorted(groups.items())}


def targets(row):
    m = row['moves']['consensus_60_vs_consensus_14']
    return [row['scores']['consensus_60']-row['scores']['consensus_14'],m['admission_ndcg']+m['departure_ndcg']]


def fit(args):
    start = perf_counter()
    rows, outcomes, records = [], [], {}
    holdout = load(args.lock)
    if holdout['panel'] != PANEL or len(indexed(holdout['rows'])) != 183:
        raise ValueError('Expected the locked 183-question reading comparison')
    holdout_keys = indexed(holdout['rows']).keys()
    for pattern in DISCOVERY:
        pred_path, result_path = (args.archive_dir/pattern.format(kind) for kind in ('predictions','results'))
        preds, scored = load(pred_path), load(result_path)
        records[pred_path.name] = file_sha(pred_path)
        records[result_path.name] = file_sha(result_path)
        prediction, reference = indexed(preds['rows']), indexed(scored['rows'])
        if preds['direct_only'] or scored['prediction_sha256'] != records[pred_path.name] or prediction.keys() != reference.keys():
            raise ValueError('Expected frozen width discovery ranks and outcomes')
        for q,row in prediction.items():
            if q in holdout_keys:
                raise ValueError('An evaluation query appears in fit data')
            rows.append(row)
            outcomes.append(targets(reference[q]))
    if len(indexed(rows)) != 351:
        raise ValueError('Both discovery cohorts must be complete')
    groups = by_domain(rows)
    weight = np.empty(len(rows))
    for indices in groups.values():
        weight[indices] = 1/(len(groups)*len(indices))
    x = np.asarray([features(r) for r in rows])
    y = np.asarray(outcomes)
    center = np.average(x,axis=0,weights=weight)
    spread = np.sqrt(np.average((x-center)**2,axis=0,weights=weight))
    spread[spread==0] = 1.
    z = (x-center)/spread
    intercept = np.average(y,axis=0,weights=weight)
    beta = np.linalg.solve(z.T@(weight[:,None]*z)+np.eye(len(FEATURES)),z.T@(weight[:,None]*(y-intercept)))
    save(args.output,dict(features=FEATURES, center=center.tolist(), scale=spread.tolist(),
                          intercept=dict(zip(ROUTES[1:],intercept.tolist(),strict=True)),
                          weights=dict(zip(ROUTES[1:],beta.T.tolist(),strict=True)),
                          fit_samples=len(rows),fit_domains=len(groups), penalty=1., sources=records,
                          holdout_lock_sha256=file_sha(args.lock),fit_cpu_seconds=perf_counter()-start))
    print('Width router fit:',dict(zip(ROUTES[1:],beta.T.tolist(),strict=True)),flush=True)


def freeze(args):
    start = perf_counter()
    bank, model = load(args.predictions), load(args.fit)
    rows = bank['rows']
    if (bank['panel'] != PANEL or bank['direct_only'] or len(indexed(rows)) != 183
            or bank['lock_sha256'] != model['holdout_lock_sha256'] or tuple(model['features']) != FEATURES):
        raise ValueError('Use the measured, locked, three-pass 183 and the fixed discovery model')
    raw = np.asarray([features(r) for r in rows])
    z = (raw-np.array(model['center']))/np.array(model['scale'])
    priorities = {'unread':raw[:,0]} | {arm:z@np.array(model['weights'][arm])+model['intercept'][arm] for arm in ROUTES[1:]}
    groups = by_domain(rows)
    picked = {arm:set() for arm in ROUTES}
    for indices in groups.values():
        budget = len(indices)//3
        for arm, p in priorities.items():
            chosen = sorted(indices,key=lambda i:(-p[i],key(rows[i])))[:budget]
            picked[arm].update(chosen)
    assignments = [dict(domain=r['domain'],qid=r['qid'], wide={a:i in picked[a] for a in ROUTES},
                        priorities={a:float(priorities[a][i]) for a in ROUTES}) for i,r in enumerate(rows)]
    save(args.output,dict(panel=PANEL, rows=assignments, selected={a:len(picked[a]) for a in ROUTES},
                          predictions_sha256=file_sha(args.predictions), fit_sha256=file_sha(args.fit),
                          route_cpu_seconds=perf_counter()-start))


def score(args):
    start = perf_counter()
    bank, choices, result = map(load,(args.predictions,args.choices,args.results))
    if (choices['predictions_sha256'] != file_sha(args.predictions)
            or result['prediction_sha256'] != choices['predictions_sha256']):
        raise ValueError('The scored ranks and frozen assignments must refer to the same bank')
    rows = choices['rows']
    groups = by_domain(rows)
    labels = {d:load_qrels(args.data_root/d/'qrels_train.txt') for d in groups}
    observed, ranked = indexed(result['rows']), indexed(bank['rows'])
    if observed.keys() != ranked.keys() or ranked.keys() != indexed(rows).keys():
        raise ValueError('The fitted evaluation topics differ from the frozen comparison')
    clusters, report = [], []
    for r in rows:
        d,q = key(r)
        counts = ranked[d,q]['tokens_by_width']
        widths = dict(zip(CONTROLS[:3],(14,30,60),strict=True))
        widths.update({a:60 if r['wide'][a] else 14 for a in ROUTES})
        n = len(groups[d])
        frac = (n//3)/n
        metrics = observed[d,q]['scores']
        scores = {a:metrics[f'consensus_{w}'] for a,w in widths.items()}
        scores['uniform_budget'] = (1-frac)*metrics['consensus_14']+frac*metrics['consensus_60']
        tokens = {a:counts[str(w)] for a,w in widths.items()}
        tokens['uniform_budget'] = (1-frac)*counts['14']+frac*counts['60']
        clusters.append(dict(corpus_sha256=d,positive_ids=['family:'+q.rsplit('_',1)[0],*('doc:'+doc for doc in sorted(labels[d][q]))]))
        calls = {arm:3*w for arm,w in widths.items()}
        calls['uniform_budget'] = 3*(14+46*frac)
        report.append(dict(domain=d,qid=q,scores=scores,tokens=tokens,widths=widths,logical_calls=calls))
    macro = {arm:mean(mean(report[i]['scores'][arm] for i in indices) for indices in groups.values()) for arm in (*CONTROLS,*ROUTES)}
    tokens = {arm:mean(r['tokens'][arm] for r in report) for arm in macro}
    calls = {arm:mean(r['logical_calls'][arm] for r in report) for arm in macro}
    contrasts = [(a,b) for a in ROUTES for b in ('uniform_budget','all30','unread') if a!=b]+[('membership','total')]
    deltas = np.asarray([[r['scores'][a]-r['scores'][b] for a,b in contrasts] for r in report])
    interval = paired_intervals(clusters,list(groups.values()),deltas,list(groups),[f'{a}_vs_{b}' for a,b in contrasts])
    primary = interval['estimates']['membership_vs_unread']
    advance = (primary['point']>=.003 and primary['shared_support_ci95'][0]>0
               and macro['membership']>=max(macro['all30'],macro['total']) and tokens['membership']<=tokens['all30'])
    save(args.output,dict(scores=macro,logical_calls_per_query=calls,tokens_per_query=tokens,
                           intervals=interval,advance=advance,rows=report,
                           route_sha256=file_sha(args.choices),width_results_sha256=file_sha(args.results),
                           score_cpu_seconds=perf_counter()-start,additional_model_calls=0,additional_gpu_seconds=0,
                           paid_api_calls=0))
    print(macro,primary,'advance',advance,flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    methods = cli.add_subparsers(dest='method',required=True)
    for method,flags in (('fit',('archive-dir','lock')),('freeze',('predictions','fit')),
                         ('score',('predictions','choices','results','data-root'))):
        cmd = methods.add_parser(method)
        for name in (*flags,'output'):
            cmd.add_argument('--'+name,type=Path,required=True)
    args = cli.parse_args()
    if args.output.exists():
        cli.error('Use a fresh output path')
    {'fit':fit,'freeze':freeze,'score':score}[args.method](args)


if __name__=='__main__':
    main()
