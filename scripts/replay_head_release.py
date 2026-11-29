"""Compare gates for the same proposed release of the original first result."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.special import expit, logit
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from coverage_cf_bound import read_steps
from ir_metrics import ndcg_at_k
from replay_independent_evidence_tail import digest, qrels, read, write
from replay_same_ten_discount import (
    DISCOUNTS, LEFT, RIGHT, checked_ranks, evaluate_logit, features, grouped_effect,
    logistic, mean_preference, stable_order,
)


SIZES = (450, 242, 191)
RULES = ('independent_margin', 'direct', 'shared', 'separate', 'head_half',
         'shift_head', 'shift_both')
REPORT_ARMS = ('current', 'protected', 'unrestricted', *RULES, 'oracle')
PSEUDO_QUESTIONS = 25
EPS = 1e-12


def key(row):
    return row['domain'], row['qid']


def held_features(row):
    docs, pairs, _ = features(row)
    raw = np.asarray(row['logits'], dtype=np.float64)
    x = np.column_stack((docs, raw, np.full(10, raw.mean()), np.full(10, raw.std())))
    return x, pairs


def choose_order(pairs, direction):
    return stable_order(mean_preference(np.tanh(evaluate_logit(pairs,direction)/2)))


def geometry(order):
    at = order.index(0)
    return np.asarray(order[:at], dtype=np.int64), DISCOUNTS[:at]-DISCOUNTS[1:at+1]


def lift(values, prefix, weights):
    return float(weights @ (values[prefix]-values[0]))


def direct_features(x, prefix, weights):
    mass = weights.sum()
    average = (weights @ x[prefix])/mass
    return np.array((x[0,1], x[0,5], average[1]-x[0,1], average[5]-x[0,5],
                     mass, x[0,7], x[0,0]*x[0,1]))


def prior(target, w):
    return float(np.average(target, weights=w))


def fit_relevance(x, y, w):
    keep = np.ptp(x,axis=0)>EPS
    parameters = logistic(x[:,keep],y,w,symmetric=True)
    coef = np.zeros(x.shape[1])
    coef[keep] = parameters['coef']
    return parameters | {'coef':coef.tolist()}


def fit_probability(rows, gold, inputs):
    counts = Counter(r['domain'] for r in rows)
    x = np.stack([inputs[key(r)][0] for r in rows])
    y = np.array([[doc in gold[key(r)] for doc in r['current']] for r in rows], dtype=int)
    w = np.array([1/counts[r['domain']] for r in rows])
    heads = fit_relevance(x[:,0],y[:,0],w)
    tail_w = np.repeat(w/9, 9)
    others = fit_relevance(x[:,1:].reshape(-1,x.shape[-1]),y[:,1:].ravel(),tail_w)
    all_docs = fit_relevance(x.reshape(-1,x.shape[-1]),y.ravel(),np.repeat(w/10,10))
    return {'heads': heads, 'others': others, 'shared': all_docs,
            'head_prior': prior(y[:,0],w), 'other_prior': prior(y[:,1:].ravel(),tail_w)}


def fit_direction(rows, gold, inputs):
    counts = Counter(r['domain'] for r in rows)
    xs, ys, weights = [], [], []
    for r in rows:
        related = np.array([int(d in gold[key(r)]) for d in r['current']])
        different = related[LEFT]-related[RIGHT]
        live = different!=0
        if live.any():
            pair = inputs[key(r)][1][live]
            xs.extend((pair,-pair))
            ys.extend((different[live]>0,different[live]<0))
            n = 2*int(live.sum())
            weights.extend([1/(n*counts[r['domain']])]*n)
    return logistic(np.vstack(xs), np.concatenate(ys), np.asarray(weights))


def fit_direct(rows, gold, inputs, directions, omit):
    counts = Counter(r['domain'] for r in rows)
    xs, ys, weights = [], [], []
    for r in rows:
        direction = directions[frozenset((*omit,r['domain']))]
        doc, pairs = inputs[key(r)]
        order = choose_order(pairs, direction)
        prefix, cost = geometry(order)
        if len(prefix):
            labels = gold[key(r)]
            relevant = np.array([int(d in labels) for d in r['current']])
            idcg = DISCOUNTS[:min(10,len(labels))].sum() or 1.
            xs.append(direct_features(doc,prefix,cost))
            ys.append(lift(relevant,prefix,cost)/idcg)
            weights.append(1/counts[r['domain']])
    x, w = np.asarray(xs), np.asarray(weights)
    w = w/w.mean()
    scale = StandardScaler().fit(x, sample_weight=w)
    model = Ridge(alpha=10).fit(scale.transform(x), ys, sample_weight=w)
    coef = model.coef_/scale.scale_
    return {'coef': coef.tolist(), 'intercept': float(model.intercept_-coef @ scale.mean_),
            'training_releases': len(ys)}


def fit_policy(rows, gold, inputs, directions, omit):
    donors = [r for r in rows if r['domain'] not in omit]
    return fit_probability(donors,gold,inputs) | {
        'direct': fit_direct(donors,gold,inputs,directions,omit),
        'questions': len(donors), 'domains': len({r['domain'] for r in donors}),
    }


def fit_all(rows, labels):
    domains = sorted({r['domain'] for r in rows})
    x = {key(r): held_features(r) for r in rows}
    omissions = {frozenset((d,other)) for d in domains for other in domains}
    directions = {omit:fit_direction([r for r in rows if r['domain'] not in omit],labels,x)
                  for omit in sorted(omissions,key=lambda s:tuple(sorted(s)))}
    empty = frozenset()
    return fit_policy(rows,labels,x,directions,empty), {
        d:fit_policy(rows,labels,x,directions,frozenset((d,))) for d in domains
    }


def shift_target(p, source_prior):
    """Estimate a target prior using unlabeled predictions and source shrinkage."""
    ratios = logit(np.clip(p,1e-6,1-1e-6))-logit(np.clip(source_prior,1e-6,1-1e-6))
    target = source_prior
    for _ in range(100):
        posterior = expit(ratios+logit(target))
        # Average tail probabilities within each query before adding its weight.
        moved = posterior.reshape(len(p),-1).mean(axis=1)
        updated = float((moved.sum()+PSEUDO_QUESTIONS*source_prior)/(len(p)+PSEUDO_QUESTIONS))
        if abs(updated-target)<1e-9:
            target = updated
            break
        target = updated
    return expit(ratios+logit(target)), target


def rank_batch(rows, model, *, direction=None):
    base = []
    for row in rows:
        x, pairs = held_features(row)
        order = row['orders']['uniform'] if direction is None else choose_order(pairs,direction)
        if sorted(order)!=list(range(10)):
            raise ValueError('The proposal changed list membership')
        shared = expit(evaluate_logit(x,model['shared']))
        separate = np.concatenate((expit(evaluate_logit(x[:1],model['heads'])),
                                   expit(evaluate_logit(x[1:],model['others']))))
        prefix, weights = geometry(order)
        base.append((row,x,order,shared,separate,prefix,weights))
    split = np.stack([r[4] for r in base])
    head, estimated_head = shift_target(split[:,0],model['head_prior'])
    remaining, estimated_remaining = shift_target(split[:,1:],model['other_prior'])
    result = []
    for j,(row,x,order,shared,separate,prefix,weights) in enumerate(base):
        shifted_head = np.concatenate(([head[j]],split[j,1:]))
        shifted = np.concatenate(([head[j]],remaining[j]))
        margins = dict.fromkeys(RULES,0.)
        if len(prefix):
            margins = {
                'independent_margin': float(x[prefix[0],5]-x[0,5]),
                'direct': float(evaluate_logit(direct_features(x,prefix,weights),model['direct'])),
                'shared': lift(shared,prefix,weights), 'separate': lift(separate,prefix,weights),
                'head_half': float(.5-separate[0]),
                'shift_head': lift(shifted_head,prefix,weights), 'shift_both': lift(shifted,prefix,weights),
            }
        fields = {k: row[k] for k in ('domain','qid','current')}
        if 'prior_score' in row:
            fields['prior_score'] = row['prior_score']
        result.append(fields | {'proposed_order':order,'margins':margins,
                                'head_scores':{'source_prior':model['head_prior'],
                                               'shared':float(shared[0]),'separate':float(separate[0]),
                                               'shifted':float(head[j])},
                                'batch_priors':{'source_head':model['head_prior'],
                                                'source_other':model['other_prior'],
                                                'target_head':estimated_head,
                                                'target_other':estimated_remaining}})
    return result


def fit_native(args):
    archive, rows = checked_ranks(args.native_ranks)
    discovery = [r for r in rows if r['size']==450]
    if len(discovery)!=450 or len(rows)!=883:
        raise ValueError('Expected the complete previous source and assessment panels')
    truth = qrels(args.data,discovery)
    t0 = perf_counter()
    transfer, policies = fit_all(discovery,truth)
    fit_seconds = perf_counter()-t0
    t1 = perf_counter()
    by_panel = {}
    for size in SIZES:
        relevant = [r for r in rows if r['size']==size]
        by_panel[str(size)] = [r for d in sorted({r['domain'] for r in relevant})
                               for r in rank_batch([r for r in relevant if r['domain']==d],policies[d])]
    save = {'previous_rank_sha256':archive['rank_sha256'],
            'rank_sha256':digest(by_panel), 'rows':by_panel,
            'fit_seconds':fit_seconds,'reply_seconds':perf_counter()-t1,
            'transfer':transfer, 'transfer_sha256':digest(transfer),
            'frozen_nomination':archive['transfer_model']['uniform'],
            'native_fit_counts':{d: {'questions':p['questions'],'domains':p['domains'],
                                     'direct_training_releases':p['direct']['training_releases']}
                                 for d,p in policies.items()}}
    write(args.output,save)
    print('Frozen native predictions',save['rank_sha256'],flush=True)


def transfer(args):
    archive = read(args.scores)
    model = read(args.fitted)
    if model['transfer_sha256']!=digest(model['transfer']):
        raise ValueError('The native model changed')
    bank = archive['rows']
    limit = getattr(args,'batch_limit',None)
    if limit is not None and limit<1:
        raise ValueError('The calibration batch cap must be positive')

    def predict(rows):
        kwargs = {'direction':model['frozen_nomination']}
        if limit is None:
            return rank_batch(rows,model['transfer'],**kwargs)
        split = sorted(rows,key=lambda r:digest(['head-batch-size-20261130',r['qid']]))
        result = {}
        for offset in range(0,len(rows),limit):
            for item in rank_batch(split[offset:offset+limit],model['transfer'],**kwargs):
                result[key(item)] = item | {'calibration_batch':str(offset//limit+1)}
        return [result[key(r)] for r in rows]

    start_natural = perf_counter()
    move = {'natural':predict(bank)}
    natural_seconds = perf_counter()-start_natural
    started = perf_counter()
    if all('dense_head_start' in r for r in bank):
        alternate = []
        for r in bank:
            new_order = r['dense_head_start']
            if len(new_order)!=10 or set(new_order)!=set(r['current']):
                raise ValueError('Controlled starts must have the same ten documents')
            idx = r['current'].index(new_order[0])
            expected = r['current'].copy()
            expected[0],expected[idx] = expected[idx],expected[0]
            if expected!=new_order:
                raise ValueError('The controlled start permits only the head exchange')
            scores = dict(zip(r['current'],r['logits'],strict=True))
            alternate.append(r | {'current':new_order,'logits':[scores[d] for d in new_order]})
        move['dense_head'] = predict(alternate)
    output = {k:v for k,v in archive.items() if k!='rows'}
    output.update(rows=move,rank_sha256=digest(move),transfer_sha256=model['transfer_sha256'],
                  retrospective=args.retrospective,natural_replay_seconds=natural_seconds,
                  controlled_replay_seconds=perf_counter()-started,
                  calibration_batch_limit=limit)
    write(args.output,output)
    print('Frozen external predictions',output['rank_sha256'],len(bank),flush=True)


def aggregate(values):
    return float(np.mean([np.mean(x) for x in values.values()]))


def analyze(rows, labels, *, steps=None):
    stats = defaultdict(Counter)
    metrics = defaultdict(lambda:defaultdict(list))
    recalls = defaultdict(lambda:defaultdict(list))
    head_validation = defaultdict(lambda:defaultdict(list))
    delta_by_q = {}
    contrasts = (('unrestricted','protected'), ('separate','shared'), ('separate','direct'),
                 ('shift_head','separate'), ('shift_both','separate'), ('oracle','protected'),
                 *[(a,b) for a in RULES for b in ('current','protected','unrestricted')])
    deltas = defaultdict(lambda:defaultdict(lambda:defaultdict(list)))
    available = Counter()
    for r in rows:
        domain,qid = key(r)
        gold = labels[domain,qid]
        start, order = r['current'],r['proposed_order']
        if sorted(order)!=list(range(10)):
            raise ValueError('A proposed order changed document membership')
        truth = np.asarray([int(d in gold) for d in start])
        protected = [0]+[i for i in order if i!=0]
        prefix, weights = geometry(order)
        ideal = DISCOUNTS[:min(10,len(gold))].sum() or 1.
        fixed = ndcg_at_k([start[i] for i in protected],gold,10)
        open_score = ndcg_at_k([start[i] for i in order],gold,10)
        gain = open_score-fixed
        exact = lift(truth,prefix,weights)/ideal
        if abs(exact-gain)>EPS or (truth[0] and gain>EPS) or (not truth[0] and gain < -EPS):
            raise ValueError('The release identity or its sign restriction failed')
        privileged = fixed if truth[0] else open_score
        if abs(privileged-max(fixed,open_score))>EPS:
            raise ValueError('Incumbent-only oracle failed')
        available.update(proposed=bool(len(prefix)), incumbent_positive=bool(truth[0]),
                         meaningful_gains=gain>EPS, meaningful_losses=gain < -EPS,
                         neutral_if_released=bool(len(prefix)) and abs(gain)<=EPS)
        step_sets = [*steps.get((domain,qid),{}).values()] if steps is not None else [{d} for d in gold]
        policies = {'current':list(range(10)),'protected':protected,'unrestricted':order,
                    'oracle':protected if truth[0] else order}
        policies.update({arm:order if r['margins'][arm]>EPS else protected for arm in RULES})
        scores = {}
        for name, result in policies.items():
            docs = [start[i] for i in result]
            value = ndcg_at_k(docs,gold,10)
            scores[name] = value
            metrics[name][domain].append(value)
            if step_sets:
                head = set(docs[:2])
                recalls[name][domain].append(sum(not s.isdisjoint(head) for s in step_sets)/len(step_sets))
            stats[name].update(changed_head=(result[0]!=0),
                               helpful=value>fixed+EPS, harmful=value<fixed-EPS,
                               found_first=bool(not truth[0] and truth[result[0]]),
                               lost_first=bool(truth[0] and not truth[result[0]]))
        if 'prior_score' in r and abs(scores['current']-r['prior_score'])>EPS:
            raise ValueError('Archived score did not reproduce')
        for name,p in r['head_scores'].items():
            head_validation[name+'_prediction'][domain].append(p)
            head_validation[name+'_brier'][domain].append((p-truth[0])**2)
        head_validation['judged_prevalence'][domain].append(float(truth[0]))
        source = qid.rsplit('_',1)[0] if steps is not None else qid
        for a,b in contrasts:
            deltas[a+'_vs_'+b][domain][source].append(scores[a]-scores[b])
        delta_by_q[domain,qid] = {name:scores[name]-fixed for name in REPORT_ARMS}
    return {'queries':len(rows),'domain_or_hop_sizes':dict(Counter(r['domain'] for r in rows)),
            'scores':{a:aggregate(metrics[a]) for a in REPORT_ARMS},
            'evidence_recall2':{a:aggregate(recalls[a]) if recalls[a] else None for a in REPORT_ARMS},
            'contrasts':{k:grouped_effect(v) for k,v in deltas.items()},'counts':stats,
            'release_opportunity':available,'head_calibration':{k:aggregate(v) for k,v in head_validation.items()},
            'batch_priors':{r.get('calibration_batch',r['domain']):r['batch_priors'] for r in rows}}, delta_by_q


def check_frozen(path):
    data = read(path)
    if digest(data['rows'])!=data['rank_sha256']:
        raise ValueError('The rank fingerprint differs')
    return data


def single_swap_audit(rows, labels, *, native):
    """Apply each frozen decision to a single exchange in the original order."""
    variants = ('unrestricted', 'direct', 'shared', 'separate', 'shift_both')
    changes = {a:defaultdict(lambda:defaultdict(list)) for a in variants}
    outcomes = {a:defaultdict(list) for a in ('current',*variants)}
    counts = {a:Counter() for a in variants}
    for r in rows:
        domain,q = key(r)
        gold = labels[domain,q]
        ids = r['current']
        new_head = r['proposed_order'][0]
        edit = ids.copy()
        edit[0],edit[new_head] = edit[new_head],edit[0]
        start = ndcg_at_k(ids,gold,10)
        alternative = ndcg_at_k(edit,gold,10)
        qgroup = q.rsplit('_',1)[0] if native else q
        outcomes['current'][domain].append(start)
        for a in variants:
            use = new_head!=0 and (a=='unrestricted' or r['margins'][a]>EPS)
            score = alternative if use else start
            outcomes[a][domain].append(score)
            changes[a][domain][qgroup].append(score-start)
            counts[a].update(changed=use,beneficial=score>start+EPS,harmful=score<start-EPS)
    return {'scores':{k:aggregate(v) for k,v in outcomes.items()},
            'vs_original':{k:grouped_effect(v) for k,v in changes.items()},
            'counts':counts}


def grade_native(args):
    freeze = check_frozen(args.ranks)
    rows = [r for group in freeze['rows'].values() for r in group]
    truth = qrels(args.data,rows)
    by_domain = {d:read_steps(args.data/d/'qrels_steps_train.txt') for d in {r['domain'] for r in rows}}
    steps = {key(r):by_domain[r['domain']].get(r['qid'],{}) for r in rows}
    values = {k:analyze(v,truth,steps=steps)[0] |
              {'single_swap_audit':single_swap_audit(v,truth,native=True)}
              for k,v in freeze['rows'].items()}
    passes = {arm:all(values[n]['contrasts'][arm+'_vs_'+ref]['point']>=.002 and
                      values[n]['contrasts'][arm+'_vs_'+ref]['ci95'][0]>0
                      for n in ('242','191') for ref in ('protected','unrestricted')) for arm in RULES}
    headers = {k:v for k,v in freeze.items() if k not in ('transfer','frozen_nomination','rows')}
    write(args.output,headers | {'panels':values,'passes_native_screen':passes})
    for k,p in values.items():
        print(k,{a:round(q,6) for a,q in p['scores'].items()},flush=True)


def audit_known_head_prior(rows, truth):
    """Use only the sample prevalence as privileged information in this diagnostic."""
    source = rows[0]['batch_priors']['source_head']
    prevalence = np.mean([r['current'][0] in truth[key(r)] for r in rows])
    offset = logit(np.clip(prevalence,1e-6,1-1e-6))-logit(source)
    outcomes = defaultdict(list)
    comparisons = defaultdict(dict)
    predictions = []
    decision = Counter()
    for r in rows:
        domain,qid = key(r)
        gold = truth[domain,qid]
        values, order = r['current'],r['proposed_order']
        prefix, weights = geometry(order)
        p = r['head_scores']['separate']
        corrected = float(expit(logit(np.clip(p,1e-6,1-1e-6))+offset))
        predictions.append(corrected)
        use = len(prefix)>0 and r['margins']['separate'] - weights.sum()*(corrected-p)>EPS
        guard = [0]+[j for j in order if j!=0]
        fixed = ndcg_at_k([values[j] for j in guard],gold,10)
        score = ndcg_at_k([values[j] for j in (order if use else guard)],gold,10)
        outcomes[domain].append(score)
        comparisons[domain][qid] = [score-fixed]
        decision.update(released=bool(use),beneficial=score>fixed+EPS,harmful=score<fixed-EPS)
    return {'known_target_prevalence':float(prevalence),'mean_adjusted_posterior':float(np.mean(predictions)),
            'scores':aggregate(outcomes),'vs_protected':grouped_effect(comparisons),'counts':decision}


def grade_transfer(args):
    from eval_balanced_evidence_pairs import qrels as external_qrels

    freeze = check_frozen(args.ranks)
    dataset = freeze.get('dataset') or freeze['population']['dataset']
    before = freeze['rows']['natural']
    gold = external_qrels(args.external,None,dataset,
                         [{'qid':r['qid'],'group':r['domain']} for r in before])
    truth = {key(r):gold[r['qid']] for r in before}
    reports, deltas = {},{}
    for k,v in freeze['rows'].items():
        reports[k],deltas[k] = analyze(v,truth)
        reports[k]['prior_oracle_diagnostic'] = audit_known_head_prior(v,truth)
        reports[k]['single_swap_audit'] = single_swap_audit(v,truth,native=False)
    meta = {k:v for k,v in freeze.items() if k!='rows'}
    if 'dense_head' in reports:
        delta = {a:defaultdict(dict) for a in ('unrestricted','separate','shift_both','oracle')}
        changed = [(a,b) for a,b in zip(before,freeze['rows']['dense_head'],strict=True)
                   if a['current'][0]!=b['current'][0]]
        for r in before:
            d,q = key(r)
            for a in delta:
                delta[a][d][q] = [deltas['dense_head'][d,q][a]-deltas['natural'][d,q][a]]
        meta['dense_head_intervention'] = {
            'questions_with_changed_start':len(changed),
            'positive_heads_lost':sum(a['current'][0] in truth[key(a)] and
                                      b['current'][0] not in truth[key(a)] for a,b in changed),
            'positive_heads_added':sum(a['current'][0] not in truth[key(a)] and
                                       b['current'][0] in truth[key(a)] for a,b in changed),
            'change_in_gain_from_permitting_release':{a:grouped_effect(v) for a,v in delta.items()},
        }
    write(args.output, meta | {'results':reports})
    for k,v in reports.items():
        print(dataset,k,{a:round(q,6) for a,q in v['scores'].items()},flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cli = parser.add_subparsers(dest='stage', required=True)
    for name,action,paths in (
        ('native-rank',fit_native,('native-ranks','data')),
        ('native-grade',grade_native,('ranks','data')),
        ('transfer-rank',transfer,('scores','fitted')),
        ('transfer-grade',grade_transfer,('ranks','external')),
    ):
        p = cli.add_parser(name)
        for path in (*paths,'output'):
            p.add_argument('--'+path,type=Path,required=True)
        if name=='transfer-rank':
            p.add_argument('--retrospective',action='store_true')
            p.add_argument('--batch-limit',type=int)
        p.set_defaults(action=action)
    args = parser.parse_args()
    args.action(args)


if __name__=='__main__':
    main()
