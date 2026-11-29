"""Learn full orderings on the same ten from matched relevance objectives."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from coverage_cf_bound import ndcg10, read_steps
from ir_metrics import ndcg_at_k
from replay_anchor_cap import z
from replay_independent_evidence_tail import digest, file_digest, qrels, read, write


SIZES = (450, 242, 191)
LEFT, RIGHT = np.triu_indices(10, 1)
DISCOUNTS = 1 / np.log2(np.arange(2, 12))
SWAP_COST = DISCOUNTS[LEFT] - DISCOUNTS[RIGHT]
PAIR_ARMS = ('uniform', 'discount', 'uniform_with_ties', 'discount_with_ties')
ARMS = ('current', 'raw_ce', 'fixed_blend', 'pointwise', *PAIR_ARMS)
REGULARIZATION = 0.1
POSITIVE_SCREEN = 0.002


def native_inputs(args):
    rows = []
    caches = {}
    for size in SIZES:
        path = args.archive_dir/f'fifth-ranker-{size}-scores-20261127.json.gz'
        bank = read(path)
        if bank['model'] != 'mxbai-rerank-large-v1-98f6558' or len(bank['per_query']) != size:
            raise ValueError(f'Unexpected scorer or population in {path}')
        caches[size] = {'sha256': file_digest(path), 'truncation': bank.get('truncation', 'first192')}
        for row in bank['per_query']:
            if row['current'] != row['docs'][:10] or len(row['current']) != 10:
                raise ValueError('The held list must be the first ten archived candidates')
            rows.append({k: row[k] for k in ('domain', 'qid', 'panel', 'current', 'prior_score')} |
                        {'size': size, 'logits': row['new_scores'][:10]})
    if len({(r['domain'], r['qid']) for r in rows}) != sum(SIZES):
        raise ValueError('The native populations overlap')
    return rows, caches


def features(row):
    raw = np.asarray(row['logits'], dtype=np.float64)
    if raw.shape != (10,) or not np.all(np.isfinite(raw)) or len(set(row['current'])) != 10:
        raise ValueError('Every question must have ten distinct documents with finite scores')
    ranks = np.empty(10)
    ranks[np.argsort(-raw, kind='stable')] = DISCOUNTS
    start, ce, induced = z(DISCOUNTS), z(raw), z(ranks)
    agreement = float(np.mean(start * induced))
    docs = np.column_stack((start, ce, induced, start*(1-agreement), ce*(1-agreement)))
    symmetric = np.column_stack((
        np.abs(start[LEFT]-start[RIGHT]), np.abs(ce[LEFT]-ce[RIGHT]),
        np.maximum(start[LEFT], start[RIGHT]), np.minimum(start[LEFT], start[RIGHT]),
        np.maximum(ce[LEFT], ce[RIGHT]), np.minimum(ce[LEFT], ce[RIGHT]),
        np.full(len(LEFT), agreement),
    ))
    return docs, docs[LEFT]-docs[RIGHT], symmetric


def logistic(x, y, weights, *, symmetric=False):
    """Return affine logits in the original feature coordinates."""
    w = weights/weights.mean()
    scale = StandardScaler(with_mean=symmetric).fit(x, sample_weight=w)
    model = LogisticRegression(C=REGULARIZATION, fit_intercept=symmetric,
                               max_iter=500, tol=1e-8)
    model.fit(scale.transform(x), y, sample_weight=w)
    coef = model.coef_[0]/scale.scale_
    intercept = float(model.intercept_[0] - (np.dot(coef, scale.mean_) if symmetric else 0))
    return {'coef': coef.tolist(), 'intercept': intercept}


def fit(rows, labels, encoded):
    domain_sizes = Counter(r['domain'] for r in rows)
    doc_features, doc_truth, doc_weights = [], [], []
    direction_features, direction_truth, direction_weights, costs = [], [], [], []
    tie_features, tie_truth, tie_weights = [], [], []
    for row in rows:
        key = (row['domain'], row['qid'])
        gold = labels[key]
        doc, directional, symmetric = encoded[key]
        rel = np.array([int(d in gold) for d in row['current']])
        relative = rel[LEFT]-rel[RIGHT]
        live = relative != 0
        qweight = 1/domain_sizes[row['domain']]
        doc_features.append(doc)
        doc_truth.extend(rel)
        doc_weights.extend([qweight/10]*10)
        tie_features.append(symmetric)
        tie_truth.extend(live)
        tie_weights.extend([qweight/len(live)]*len(live))
        if not live.any():
            continue
        # Express every comparison in both orientations to preserve antisymmetry.
        x = directional[live]
        direction_features.extend((x, -x))
        direction_truth.extend((relative[live] > 0, relative[live] < 0))
        direction_weights.extend([qweight/(2*int(live.sum()))]*(2*int(live.sum())))
        idcg = np.sum(DISCOUNTS[:min(10, len(gold))])
        costs.extend(np.tile(SWAP_COST[live]/idcg, 2))
    dx = np.vstack(direction_features)
    dy = np.concatenate(direction_truth)
    dw = np.asarray(direction_weights)
    return {
        'pointwise': logistic(np.vstack(doc_features), doc_truth, np.asarray(doc_weights), symmetric=True),
        'uniform': logistic(dx, dy, dw),
        'discount': logistic(dx, dy, dw*np.asarray(costs)),
        'unequal_relevance': logistic(np.vstack(tie_features), tie_truth, np.asarray(tie_weights),
                                       symmetric=True),
        'questions': len(rows), 'domains': len(domain_sizes), 'unordered_pairs': len(tie_truth),
        'unequal_pairs': int(np.count_nonzero(tie_truth)),
    }


def evaluate_logit(x, parameters):
    return x @ np.asarray(parameters['coef']) + parameters['intercept']


def mean_preference(margins):
    value = np.zeros(10)
    np.add.at(value, LEFT, margins)
    np.add.at(value, RIGHT, -margins)
    return value/9


def stable_order(scores):
    return np.argsort(-np.round(scores, 12), kind='stable').tolist()


def rank_row(row, model, encoded):
    docs, directional, symmetric = encoded
    scores = {
        'current': DISCOUNTS,
        'raw_ce': row['logits'],
        'fixed_blend': 3*docs[:, 0]+docs[:, 1],
        'pointwise': evaluate_logit(docs, model['pointwise']),
    }
    unequal = expit(evaluate_logit(symmetric, model['unequal_relevance']))
    for name in ('uniform', 'discount'):
        direction = np.tanh(evaluate_logit(directional, model[name])/2)
        scores[name] = mean_preference(direction)
        scores[name+'_with_ties'] = mean_preference(direction*unequal)
    return row | {'orders': {name: stable_order(score) for name, score in scores.items()}}


def fit_native(args):
    rows, caches = native_inputs(args)
    discovery = [r for r in rows if r['size'] == 450]
    encoded = {(r['domain'], r['qid']): features(r) for r in rows}
    labels = qrels(args.data, discovery)
    for row in discovery:
        key = (row['domain'], row['qid'])
        if abs(ndcg_at_k(row['current'], labels[key], 10)-row['prior_score']) > 1e-12:
            raise ValueError('A native discovery reference failed official rescoring')
    t_fit = perf_counter()
    models = {d: fit([r for r in discovery if r['domain'] != d], labels, encoded)
              for d in sorted({r['domain'] for r in rows})}
    transfer_model = fit(discovery, labels, encoded)
    fit_seconds = perf_counter()-t_fit
    t_apply = perf_counter()
    predictions = [rank_row(row, models[row['domain']], encoded[row['domain'], row['qid']])
                   for row in rows]
    timings = {'fit_seconds': fit_seconds, 'cached_apply_seconds': perf_counter()-t_apply,
               'cached_model_inputs': 0, 'cached_prompt_tokens': 0, 'cached_gpu_hours': 0}
    packet = {'input_sha256': digest(rows), 'archive_score_provenance': caches,
              'rank_sha256': digest(predictions), 'timings': timings,
              'domain_fit_counts': {d: {k:v for k,v in m.items() if isinstance(v, int)}
                                    for d,m in models.items()},
              'transfer_model_sha256': digest(transfer_model), 'transfer_model': transfer_model,
              'rows': predictions}
    write(args.output, packet)
    print('Frozen native rankings', packet['rank_sha256'], 'questions', len(rows), flush=True)


def transfer_rank(args):
    external = read(args.scores)
    archive = read(args.frozen_native)
    model = archive['transfer_model']
    if digest(model) != archive['transfer_model_sha256']:
        raise ValueError('The transfer model changed after native fitting')
    rows = external['rows']
    started = perf_counter()
    rankings = [rank_row(row, model, features(row)) for row in rows]
    packet = {k: v for k, v in external.items() if k != 'rows'}
    packet.update(rank_sha256=digest(rankings), rows=rankings,
                  native_model_sha256=digest(model), cached_apply_seconds=perf_counter()-started)
    write(args.output, packet)
    print('Frozen MuSiQue rankings', packet['rank_sha256'], 'questions', len(rows), flush=True)


def grouped_effect(values, draws=10000):
    """Resample question sources inside each fixed domain or hop stratum."""
    rng = np.random.default_rng(20261130)
    estimates, stages = {}, []
    for domain, clusters in sorted(values.items()):
        by_source = list(clusters.values())
        totals = np.array([sum(v) for v in by_source])
        counts = np.array([len(v) for v in by_source])
        indices = rng.integers(0, len(counts), size=(draws,len(counts)))
        estimates[domain] = float(totals.sum()/counts.sum())
        stages.append(totals[indices].sum(axis=1)/counts[indices].sum(axis=1))
    result = {'point': float(np.mean(list(estimates.values()))), 'per_domain_or_hop': estimates,
              'ci95': np.percentile(np.mean(stages, axis=0), [2.5,97.5]).tolist()}
    if len(estimates)>1:
        result['min_omit_one_group'] = min(float(np.mean([v for d,v in estimates.items() if d!=omit]))
                                          for omit in estimates)
    return result


def quality(rows, gold, *, steps=None, native=True):
    metrics = defaultdict(lambda: defaultdict(list))
    actions = defaultdict(Counter)
    shifts = defaultdict(lambda: defaultdict(list))
    deltas = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    protected = tuple(a+'_head_fixed' for a in ('uniform', 'discount', 'discount_with_ties'))
    arms = (*ARMS, *protected, 'oracle')
    contrasts = (('discount', 'uniform'), ('discount_with_ties', 'discount'),
                 ('discount_with_ties', 'uniform_with_ties'), ('discount_with_ties', 'current'),
                 ('discount_with_ties', 'pointwise'), ('discount_with_ties', 'fixed_blend'),
                 ('discount_with_ties_head_fixed', 'current'),
                 ('discount_with_ties', 'discount_with_ties_head_fixed'),
                 ('uniform', 'current'), ('pointwise', 'current'),
                 ('uniform_head_fixed', 'current'), ('uniform', 'uniform_head_fixed'))
    for row in rows:
        domain, qid = row['domain'], row['qid']
        key = (domain, qid)
        labels = gold[key]
        current = row['current']
        rel = np.array([int(d in labels) for d in current])
        support = [s for s in steps.get(key, {}).values()] if native else [{d} for d in labels]
        order = row['orders'] | {'oracle': stable_order(rel)}
        for a in protected:
            base = a.removesuffix('_head_fixed')
            order[a] = [0] + [i for i in order[base] if i!=0]
        current_value = ndcg_at_k(current, labels, 10)
        if native and abs(current_value-row['prior_score'])>1e-12:
            raise ValueError('Official grade of the maintained list changed')
        idcg = np.sum(DISCOUNTS[:min(10,len(labels))]) or 1
        results = {}
        for name in arms:
            indices = order[name]
            if sorted(indices)!=list(range(10)):
                raise ValueError('A predicted list changed its members')
            docs = [current[i] for i in indices]
            result = ndcg_at_k(docs, labels, 10)
            if abs(result-ndcg10(docs,labels))>1e-12:
                raise ValueError('The independent binary nDCG formula differs')
            results[name] = result
            metrics[name][domain].append(result)
            if support:
                covered = sum(bool(set(docs[:2]) & s) for s in support)/len(support)
                metrics[name+'_evidence_recall2'][domain].append(covered)
            stats = actions[name]
            stats.update(reordered=int(indices != list(range(10))), new_rank1=int(indices[0]!=0),
                         beneficial=int(result>current_value+1e-12),
                         harmful=int(result<current_value-1e-12),
                         rank1_became_relevant=int(rel[0]==0 and rel[indices[0]]==1),
                         rank1_lost_relevance=int(rel[0]==1 and rel[indices[0]]==0))
            positions = np.empty(10,dtype=int)
            positions[indices] = np.arange(10)
            inversion = positions[LEFT] > positions[RIGHT]
            corrected = inversion & (rel[LEFT] < rel[RIGHT])
            introduced = inversion & (rel[LEFT] > rel[RIGHT])
            stats.update(corrected_head_pairs=int(np.count_nonzero(corrected & (LEFT==0))),
                         introduced_head_pairs=int(np.count_nonzero(introduced & (LEFT==0))),
                         corrected_other_pairs=int(np.count_nonzero(corrected & (LEFT!=0))),
                         introduced_other_pairs=int(np.count_nonzero(introduced & (LEFT!=0))))
            changes = rel*(DISCOUNTS[positions]-DISCOUNTS)/idcg
            if abs(float(changes.sum())-result+current_value)>1e-12:
                raise ValueError('Relevant-document movement did not reconstruct the score change')
            shifts[name+'_promotion'][domain].append(float(changes[changes>0].sum()))
            shifts[name+'_demotion'][domain].append(float(-changes[changes<0].sum()))
        cluster = qid.rsplit('_',1)[0] if native else qid
        for a,b in contrasts:
            deltas[a+'_vs_'+b][domain][cluster].append(results[a]-results[b])
    means = {a: float(np.mean([np.mean(v) for v in by.values()])) for a,by in metrics.items()}
    effects = {k: grouped_effect(v) for k,v in deltas.items()}
    return {'queries': len(rows), 'groups': dict(Counter(r['domain'] for r in rows)),
            'scores': {a: means[a] for a in arms},
            'support_recall2': {a: means.get(a+'_evidence_recall2') for a in arms},
            'counts': actions, 'effects': effects,
            'macro_relevant_movement': {a: float(np.mean([np.mean(v) for v in by.values()]))
                                        for a,by in shifts.items()}}


def checked_ranks(path):
    archive = read(path)
    if archive['rank_sha256'] != digest(archive['rows']):
        raise ValueError('Rank file differs from the frozen predictions')
    return archive, archive['rows']


def grade_native(args):
    archive, rows = checked_ranks(args.ranks)
    gold = qrels(args.data, rows)
    files = {d: read_steps(args.data/d/'qrels_steps_train.txt') for d in {r['domain'] for r in rows}}
    steps = {(r['domain'],r['qid']): files[r['domain']].get(r['qid'],{}) for r in rows}
    panels = {str(n): quality([r for r in rows if r['size']==n], gold, steps=steps) for n in SIZES}
    refs = ('discount_with_ties_vs_current', 'discount_with_ties_vs_discount')
    gate = all(panels[str(n)]['effects'][a]['point']>=POSITIVE_SCREEN and
               panels[str(n)]['effects'][a]['ci95'][0]>0 for n in (242,191) for a in refs)
    report = {k:v for k,v in archive.items() if k not in ('rows','transfer_model')}
    write(args.output, report | {'panels': panels, 'passed_screen': gate})
    for n, panel in panels.items():
        print(n, {k:round(v,6) for k,v in panel['scores'].items()}, flush=True)


def grade_transfer(args):
    from eval_balanced_evidence_pairs import qrels as external_qrels

    archive, rows = checked_ranks(args.ranks)
    label_rows = [{'qid': r['qid'], 'group': r['domain']} for r in rows]
    judged = external_qrels(args.external, None, 'musique', label_rows)
    labels = {(r['domain'],r['qid']): judged[r['qid']] for r in rows}
    result = quality(rows, labels, native=False)
    meta = {k:v for k,v in archive.items() if k!='rows'}
    write(args.output, meta | {'musique': result})
    print('MuSiQue', {k:round(v,6) for k,v in result['scores'].items()}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='stage', required=True)
    for stage, runner, inputs in (
        ('native-rank', fit_native, ('archive-dir','data')),
        ('native-grade', grade_native, ('ranks','data')),
        ('transfer-rank', transfer_rank, ('scores','frozen-native')),
        ('transfer-grade', grade_transfer, ('ranks','external')),
    ):
        p = sub.add_parser(stage)
        for path in (*inputs,'output'):
            p.add_argument('--'+path, type=Path, required=True)
        p.set_defaults(run=runner)
    args = parser.parse_args()
    args.run(args)


if __name__ == '__main__':
    main()
