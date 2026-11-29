"""Test challenger selection with identical scores and a fixed number of head swaps."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.special import expit
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from check_head_release import label_bank, ndcg as independent_ndcg
from coverage_cf_bound import read_steps
from ir_metrics import ndcg_at_k
from replay_head_release import aggregate, choose_order, fit_direction, fit_relevance, held_features, key
from replay_independent_evidence_tail import digest, file_digest, qrels, read, write
from replay_same_ten_discount import DISCOUNTS, SIZES, checked_ranks, evaluate_logit, grouped_effect


ARM_NAMES = ('uniform','raw','pointwise','marginal','conditional','conditional_no_discount','direct')
MODES = ('fixed_queries','same_count')
POSITION_GAIN = DISCOUNTS[0]-DISCOUNTS[1:]
EPS = 1e-12
RIDGE = 10


def nomination_features(row):
    docs, pairs = held_features(row)
    raw = docs[:,5]
    head = np.r_[docs[0,1:],np.max(raw[1:])-raw[0]]
    context = np.repeat(head[None,:],9,axis=0)
    other = np.column_stack((docs[1:],context,raw[1:]-raw[0]))
    return head, other, docs, pairs


def fit_affine(x, y, weights):
    w = weights/weights.mean()
    keep = np.ptp(x,axis=0)>EPS
    compressed = x[:,keep]
    scale = StandardScaler().fit(compressed,sample_weight=w)
    model = Ridge(alpha=RIDGE).fit(scale.transform(compressed),y,sample_weight=w)
    local = model.coef_/scale.scale_
    coef = np.zeros(x.shape[1])
    coef[keep] = local
    return {'coef':coef.tolist(),'intercept':float(model.intercept_-local @ scale.mean_)}


def fit_nomination(rows, labels, features):
    sizes = Counter(r['domain'] for r in rows)
    head = np.stack([features[key(r)][0] for r in rows])
    other = np.stack([features[key(r)][1] for r in rows])
    relevant = np.array([[d in labels[key(r)] for d in r['current']] for r in rows],dtype=int)
    positive = relevant[:,0].astype(bool)
    ndcg_inverse = np.array([1/DISCOUNTS[:min(10,len(labels[key(r)]))].sum()
                             if labels[key(r)] else 0. for r in rows])
    qweight = np.array([1/sizes[r['domain']] for r in rows])
    tilt = qweight*ndcg_inverse

    def fit_challenger(mask):
        inputs = other[mask].reshape(-1,other.shape[-1])
        truth = relevant[mask,1:].ravel()
        return fit_relevance(inputs,truth,np.repeat(tilt[mask]/9,9))

    direct_target = (relevant[:,1:]-relevant[:,0,None])*ndcg_inverse[:,None]
    return {'head':fit_relevance(head,relevant[:,0],tilt),
            'marginal':fit_challenger(np.ones(len(rows),dtype=bool)),
            'head_wrong':fit_challenger(~positive),'head_right':fit_challenger(positive),
            'idcg_inverse':fit_affine(head,ndcg_inverse,qweight),
            'direct':fit_affine(other.reshape(-1,other.shape[-1]),direct_target.ravel(),
                                np.repeat(qweight/9,9)),
            'queries':len(rows),'domains':len(sizes),'positive_heads':int(positive.sum()),
            'zero_heads':int((~positive).sum())}


def predict(row, model, features, original_order):
    head, others, raw, _ = features
    if sorted(original_order)!=list(range(10)):
        raise ValueError('Original proposal must use exactly the fixed list')
    reference_nominee = next(slot for slot in original_order if slot)
    incumbent = float(expit(evaluate_logit(head,model['head'])))
    inv = float(np.clip(evaluate_logit(head,model['idcg_inverse']),0,1))
    marginal_prob = expit(evaluate_logit(others,model['marginal']))
    given_wrong = expit(evaluate_logit(others,model['head_wrong']))
    given_right = expit(evaluate_logit(others,model['head_right']))
    conditional_difference = (1-incumbent)*given_wrong - incumbent*(1-given_right)
    marginal = POSITION_GAIN*(marginal_prob-incumbent)*inv
    conditional = POSITION_GAIN*conditional_difference*inv
    direct = POSITION_GAIN*evaluate_logit(others,model['direct'])
    nominated = {'uniform':reference_nominee,'raw':int(np.argmax(raw[1:,5]))+1,
                 'pointwise':int(np.argmax(marginal_prob))+1,'marginal':int(np.argmax(marginal))+1,
                 'conditional':int(np.argmax(conditional))+1,
                 'conditional_no_discount':int(np.argmax(conditional_difference))+1,
                 'direct':int(np.argmax(direct))+1}
    ranking_utility = {a:marginal for a in ARM_NAMES} | {
        'conditional':conditional,'conditional_no_discount':conditional,'direct':direct}
    result = {k:row[k] for k in ('domain','qid','current','source_group','prior_score') if k in row}
    result.update(proposed_by_original=bool(original_order[0]),nominations=nominated,
                  expected_head_relevance=incumbent,
                  priorities={a:float(ranking_utility[a][slot-1]) for a,slot in nominated.items()})
    return result


def allocate(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r['domain']].append(r)
    for group in groups.values():
        count = sum(r['proposed_by_original'] for r in group)
        for r in group:
            r['same_count'] = dict.fromkeys(ARM_NAMES,False)
        for arm in ARM_NAMES:
            ordered = sorted(group,key=lambda r:(-r['priorities'][arm],r['qid']))
            for r in ordered[:count]:
                r['same_count'][arm] = True
    return rows


def rank_native(args):
    archive, rows = checked_ranks(args.native_ranks)
    fit_rows = [r for r in rows if r['size']==450]
    if len(rows)!=883 or len(fit_rows)!=450:
        raise ValueError('Expected the three original RETECO populations')
    encoded = {key(r):nomination_features(r) for r in rows}
    fit_labels = qrels(args.data,fit_rows)
    domains = sorted({r['domain'] for r in rows})
    start = perf_counter()
    held = {d:fit_nomination([r for r in fit_rows if r['domain']!=d],fit_labels,encoded) for d in domains}
    transfer = fit_nomination(fit_rows,fit_labels,encoded)
    elapsed = perf_counter()-start
    start = perf_counter()
    populations = {}
    for size in SIZES:
        members = [r for r in rows if r['size']==size]
        predictions = [predict(r,held[r['domain']],encoded[key(r)],r['orders']['uniform']) for r in members]
        populations[str(size)] = allocate(predictions)
    meta = {'source_rank_sha256':archive['rank_sha256'],'source_scores':archive['archive_score_provenance'],
            'transfer_fit':transfer,'transfer_fit_sha256':digest(transfer),
            'frozen_nominator':archive['transfer_model']['uniform'],
            'fit_seconds':elapsed,'apply_seconds':perf_counter()-start,
            'held_training_counts':{d:{k:v for k,v in m.items() if isinstance(v,int)} for d,m in held.items()}}
    if args.history_scores:
        historical = read(args.history_scores)
        cases = historical['rows']
        if historical['model']!='mxbai-rerank-large-v1-98f6558' or len(cases)!=165:
            raise ValueError('Expected the archived separate History BGE starting lists')
        extra = [{'domain':'history','qid':r['qid'],'source_group':r['source_group'],
                  'current':r['rankings']['base'],'logits':r['raw']} for r in cases]
        if {key(r) for r in extra} & set(encoded):
            raise ValueError('The alternative History evaluation overlaps the existing panels')
        # The equal-weight preference model uses the same feature component as before.
        direction = fit_direction([r for r in fit_rows if r['domain']!='history'],fit_labels,
                                  {k:(v[2],v[3]) for k,v in encoded.items()})
        prepared = {key(r):nomination_features(r) for r in extra}
        populations['history165'] = allocate([
            predict(r,held['history'],prepared[key(r)],choose_order(prepared[key(r)][3],direction))
            for r in extra])
        meta['history_score_sha256'] = file_digest(args.history_scores)
    write(args.output,meta | {'rows':populations,'rank_sha256':digest(populations)})
    print('Frozen native nominations',digest(populations),flush=True)


def rank_external(args):
    transfer = read(args.scores)
    fitted = read(args.fitted)
    params = fitted['transfer_fit']
    if digest(params)!=fitted['transfer_fit_sha256']:
        raise ValueError('The frozen training fit changed')
    start = perf_counter()
    rows = []
    for r in transfer['rows']:
        encoded = nomination_features(r)
        order = choose_order(encoded[3],fitted['frozen_nominator'])
        rows.append(predict(r,params,encoded,order))
    content = {'natural':allocate(rows)}
    meta = {k:v for k,v in transfer.items() if k!='rows'}
    write(args.output,meta | {'rows':content,'rank_sha256':digest(content),
                              'transfer_fit_sha256':fitted['transfer_fit_sha256'],
                              'cpu_seconds':perf_counter()-start,'retrospective':args.retrospective})
    print('Frozen external nominations',digest(content),len(rows),flush=True)


def exact_swap(ids, slot, gold, start):
    if not 1<=slot<10:
        raise ValueError('Expected a nominee from original positions two through ten')
    order = ids.copy()
    order[0],order[slot] = order[slot],order[0]
    normalizer = float(DISCOUNTS[:min(10,len(gold))].sum()) or 1.
    signed = float(POSITION_GAIN[slot-1])*(int(ids[slot] in gold)-int(ids[0] in gold))/normalizer
    result = ndcg_at_k(order,gold,10)
    if abs(signed-result+start)>EPS or abs(result-independent_ndcg(order,gold))>EPS:
        raise ValueError('Independent swap grading differs')
    return order,signed


def coverage(order, supports):
    return sum(not s.isdisjoint(order[:2]) for s in supports)/len(supports)


def effect_map():
    return defaultdict(lambda:defaultdict(lambda:defaultdict(list)))


def grade(rows, labels, steps):
    opening = defaultdict(list)
    opening_coverage = defaultdict(list)
    controls = {mode:{a:defaultdict(list) for a in ARM_NAMES} for mode in MODES}
    recalls = {mode:{a:defaultdict(list) for a in ARM_NAMES} for mode in MODES}
    effects = {mode:effect_map() for mode in MODES}
    counts = {mode:{a:Counter() for a in ARM_NAMES} for mode in MODES}
    recoveries = {a:defaultdict(list) for a in ARM_NAMES}
    correct_if_possible = {a:Counter() for a in ARM_NAMES}
    opportunity = Counter()
    ceilings = {mode:defaultdict(list) for mode in ('all_queries','fixed_queries')}
    counts_by_domain = defaultdict(Counter)
    contrasts = [(a,'uniform') for a in ARM_NAMES if a!='uniform'] + [
        ('conditional','marginal'),('conditional','direct'),('conditional','conditional_no_discount')]
    for row in rows:
        domain,qid = key(row)
        gold = labels[domain,qid]
        ids = row['current']
        start = ndcg_at_k(ids,gold,10)
        if abs(start-independent_ndcg(ids,gold))>EPS or (
                'prior_score' in row and abs(start-row['prior_score'])>EPS):
            raise ValueError('The original list grade changed')
        active = row['proposed_by_original']
        attainable = max([0., *(exact_swap(ids,j,gold,start)[1] for j in range(1,10))])
        opportunity.update(queries=1,offers_by_original=active,
                           good_challenger=attainable>EPS,
                           good_challenger_in_fixed_queries=active and attainable>EPS)
        ceilings['all_queries'][domain].append(start+attainable)
        ceilings['fixed_queries'][domain].append(start+attainable if active else start)
        supports = list(steps.get((domain,qid),{}).values()) if steps is not None else [{d} for d in gold]
        src = row.get('source_group',qid.rsplit('_',1)[0]) if steps is not None else qid
        opening[domain].append(start)
        if supports:
            opening_coverage[domain].append(coverage(ids,supports))
        actions = {a:exact_swap(ids,row['nominations'][a],gold,start) for a in ARM_NAMES}
        counts_by_domain[domain].update(questions=1,original_edit_count=active)
        for arm,(_,gain) in actions.items():
            if attainable>EPS:
                correct_if_possible[arm].update(all_questions=gain>EPS,
                                                fixed_queries=active and gain>EPS)
            recoveries[arm][domain].append(max(0.,gain))
        for mode in MODES:
            gains = {}
            for arm,(new,delta) in actions.items():
                apply = active if mode=='fixed_queries' else row['same_count'][arm]
                change = delta if apply else 0.
                gains[arm] = change
                controls[mode][arm][domain].append(start+change)
                if supports:
                    recalls[mode][arm][domain].append(coverage(new if apply else ids,supports))
                counts[mode][arm].update(edits=apply,beneficial=change>EPS,harmful=change<-EPS,
                                         neutral=apply and abs(change)<=EPS)
                if mode=='same_count':
                    counts_by_domain[domain].update({arm:apply})
                effects[mode][arm+'_vs_current'][domain][src].append(change)
            for a,b in contrasts:
                effects[mode][a+'_vs_'+b][domain][src].append(gains[a]-gains[b])
    for d,values in counts_by_domain.items():
        if any(values[a]!=values['original_edit_count'] for a in ARM_NAMES):
            raise ValueError(f'Unmatched edit budget for {d}')
    original = aggregate(opening)
    modes = {mode:{
        'scores':{a:aggregate(v) for a,v in controls[mode].items()},
        'evidence_recall2':{a:aggregate(v) if v else None for a,v in recalls[mode].items()},
        'counts':counts[mode],'effects':{name:grouped_effect(value) for name,value in effects[mode].items()}
    } for mode in MODES}
    possible = aggregate(ceilings['all_queries'])-original
    return {'original_ndcg':original,'original_recall2':aggregate(opening_coverage) if opening_coverage else None,
            'opportunities':opportunity,'per_domain_edit_counts':counts_by_domain,'modes':modes,
            'oracle':{k:aggregate(v) for k,v in ceilings.items()},
            'nomination_audit':{a:dict(correct_if_possible[a]) |
                {'oracle_gain_from_this_nominee':aggregate(recoveries[a]),
                 'fraction_of_any_challenger_headroom':aggregate(recoveries[a])/possible if possible>EPS else 0.}
                for a in ARM_NAMES}}


def grade_frozen(args):
    archive = read(args.ranks)
    panels = archive['rows']
    if digest(panels)!=archive['rank_sha256']:
        raise ValueError('Frozen predictions changed')
    rows = [r for cases in panels.values() for r in cases]
    dataset = archive.get('dataset')
    labels = label_bank(rows,args.data,args.external,dataset)
    steps = None
    if args.data:
        bank = {d:read_steps(args.data/d/'qrels_steps_train.txt') for d in {r['domain'] for r in rows}}
        steps = {key(r):bank[r['domain']].get(r['qid'],{}) for r in rows}
    results = {k:grade(v,labels,steps) for k,v in panels.items()}
    out = {k:v for k,v in archive.items() if k not in ('rows','transfer_fit','frozen_nominator')}
    write(args.output,out | {'panels':results,'independent_grade_matches':True})
    for k,v in results.items():
        print(k,'original',round(v['original_ndcg'],6),
              'fixed',{a:round(s,6) for a,s in v['modes']['fixed_queries']['scores'].items()},
              'quota',{a:round(s,6) for a,s in v['modes']['same_count']['scores'].items()},flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='stage',required=True)
    p = sub.add_parser('native-rank')
    for name in ('native-ranks','data','output'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--history-scores',type=Path)
    p.set_defaults(run=rank_native)
    p = sub.add_parser('external-rank')
    for name in ('scores','fitted','output'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--retrospective',action='store_true')
    p.set_defaults(run=rank_external)
    p = sub.add_parser('grade')
    data = p.add_mutually_exclusive_group(required=True)
    data.add_argument('--data',type=Path)
    data.add_argument('--external',type=Path)
    for name in ('ranks','output'):
        p.add_argument('--'+name,type=Path,required=True)
    p.set_defaults(run=grade_frozen)
    opts = parser.parse_args()
    opts.run(opts)


if __name__=='__main__':
    main()
