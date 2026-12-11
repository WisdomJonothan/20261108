"""Train and audit a relevance-difference model on fixed top-ten replacements."""

import argparse
from collections import Counter, defaultdict
from math import log2
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from analyze_bright_boundary_transfer import paired_intervals
from audit_promotion_landing import EXTERNAL, external_labels, key
from audit_swap_step_coverage import coverage
from conditional_residual_retrieval import file_sha, load, save
from coverage_cf_bound import read_steps
from ir_metrics import ndcg_at_k
from official.scorer import load_qrels


SLOT = 7
METHODS = ('pointwise', 'three_way', 'factorized', 'direction')
SCORE_FIELDS = (*METHODS, 'disagreement', 'three_way_disagreement')


def payload(root, rank_path, score_path, fuse_name):
    ranks = load(root/rank_path)['rows']
    scores = {key(row): row for row in load(root/score_path)['rows']}
    for row in ranks:
        cached = scores[key(row)]
        dense, base = row['dense'], row['ranks'][fuse_name]
        cached_scores = {doc: value['score'] for doc,value in zip(cached['docs'], cached['documents'], strict=True)}
        if (len(base) != 100 or len(set(base)) != 100 or set(base) != set(dense)
                or len(cached_scores) != len(cached['docs']) or not set(dense) <= cached_scores.keys()):
            raise ValueError(f'Inconsistent frozen top 100 for {key(row)}')
        logit = np.asarray([cached_scores[doc] for doc in dense])
        if logit.shape != (100,) or not np.isfinite(logit).all():
            raise ValueError(f'Invalid zero-shot scores for {key(row)}')
        ce = np.argsort(-logit, kind='stable')
        ce_rank = np.argsort(ce)
        order = np.asarray([dense.index(doc) for doc in base])
        discount = 1/np.log2(np.arange(100)+2)
        z = (logit-logit.mean()) / (logit.std() or 1.)
        features = np.column_stack([discount[order], discount[ce_rank[order]], discount,
                                    logit[order], z[order]])
        yield dict(domain=row['domain'], qid=row['qid'], query_sha256=cached['query_sha256'],
                   base=base, features=features, dense_order=np.argsort(order), ce_order=np.argsort(ce_rank[order]))


def pairs(x, reverse):
    challenger = x[:, 10:, :]
    incumbent = np.broadcast_to(x[:, SLOT:SLOT+1, :], challenger.shape)
    left, right = (incumbent, challenger) if reverse else (challenger, incumbent)
    gap = left-right
    return np.concatenate([left, right, gap, abs(gap), left*right], axis=-1)


def probabilities(estimator, X):
    return estimator.predict_proba(X.reshape(-1, X.shape[-1])).reshape(*X.shape[:-1], -1)


def fit(X, Y, weight):
    model = make_pipeline(StandardScaler(), LogisticRegression(C=1., max_iter=300))
    model.fit(X.reshape(-1, X.shape[-1]), Y.ravel(), logisticregression__sample_weight=weight/weight.mean())
    if np.any(model[-1].n_iter_ == model[-1].max_iter):
        raise RuntimeError('Pointwise or pair classifier did not converge')
    return model


def fit_models(rows, features, y, selected):
    X, doc_label = features[selected], y[selected]
    domains = [rows[i]['domain'] for i in selected]
    counts = Counter(domains)
    weights = np.asarray([1/counts[d] for d in domains])
    point = fit(X, doc_label, np.repeat(weights, 100))
    X_pair = np.concatenate([pairs(X, False), pairs(X, True)]).reshape(-1, 25)
    delta = doc_label[:, 10:]-doc_label[:, SLOT:SLOT+1]
    outcome = np.concatenate([delta.ravel(), -delta.ravel()])
    pair_weights = np.tile(np.repeat(weights, 90), 2)
    different = outcome != 0
    three = fit(X_pair, outcome, pair_weights)
    disagreement = fit(X_pair, different, pair_weights)
    direction = fit(X_pair[different], outcome[different] > 0, pair_weights[different])
    return point, three, disagreement, direction


def predict(models, rows):
    point, three, disagreement, direction = models
    X = np.asarray([r['features'] for r in rows])
    forwards, reverse = pairs(X, False), pairs(X, True)
    positive = probabilities(point, X)[:, :, 1]
    delta_point = positive[:, 10:]-positive[:, SLOT:SLOT+1]
    full = (probabilities(three, forwards)+probabilities(three, reverse)[:, :, ::-1])/2
    matters = (probabilities(disagreement, forwards)[:, :, 1]+probabilities(disagreement, reverse)[:, :, 1])/2
    wins = (probabilities(direction, forwards)[:, :, 1]+probabilities(direction, reverse)[:, :, 0])/2
    tilt = 2*wins-1
    estimates = dict(zip(SCORE_FIELDS, [delta_point, full[:, :, 2]-full[:, :, 0], matters*tilt,
                                        tilt, matters, full[:, :, 0]+full[:, :, 2]], strict=True))
    output = []
    for i,row in enumerate(rows):
        base = row['base']
        offers = {}
        for name in METHODS:
            ix = np.argsort(-estimates[name][i], kind='stable')[:4]
            offers[name] = [base[j+10] for j in ix]
        offers['fusion'] = base[10:14]
        for name in ('dense', 'ce'):
            offers[name] = [base[j] for j in row[f'{name}_order'] if j >= 10][:4]
        order = {'current': base[:10]}
        for name in METHODS:
            first = offers[name][0]
            replace = estimates[name][i,base.index(first)-10] > 0
            order[name] = [*base[:SLOT], first, *base[SLOT+1:10]] if replace else order['current']
        output.append(dict(domain=row['domain'], qid=row['qid'], base=base, offers=offers,
                           rankings=order, estimates={name: vector[i].tolist() for name,vector in estimates.items()}))
    return output


def train_and_freeze(root, data, output):
    start = perf_counter()
    native = []
    files = []
    for fold in range(3):
        rank = f'native_crossfit_fold{fold}_rankings_20261203.json.gz'
        score = f'native_crossfit_fold{fold}_zero_scores_20261203.json.gz'
        native.extend(payload(root, rank, score, 'zero/fusion'))
        files += [rank, score]
    if len(native) != 1211 or len({key(row) for row in native}) != len(native):
        raise ValueError('The native sample must contain all 1,211 distinct TRAIN queries')
    domains = sorted({row['domain'] for row in native})
    paths = {d: data/d/'qrels_train.txt' for d in domains}
    gold = {d: load_qrels(path) for d,path in paths.items()}
    features = np.asarray([row['features'] for row in native])
    y = np.asarray([[doc in gold[row['domain']][row['qid']] for doc in row['base']] for row in native], dtype='int8')
    separate = {}
    for name in EXTERNAL:
        rank = f'boundary_replication_{name}_rankings_20261203.json.gz'
        score = f'boundary_replication_{name}_zero_scores_20261203.json.gz'
        separate[name] = list(payload(root, rank, score, 'zero'))
        files += [rank, score]
    populations = {'reteco_train': []}
    fitting = {}
    with threadpool_limits(limits=2):
        for domain in domains:
            held = [i for i,r in enumerate(native) if r['domain'] == domain]
            hashes = {native[i]['query_sha256'] for i in held}
            selected = [i for i,r in enumerate(native) if r['domain'] != domain and r['query_sha256'] not in hashes]
            clock = perf_counter()
            models = fit_models(native, features, y, selected)
            fitting[domain] = {'train': len(selected), 'evaluate': len(held), 'fit_seconds': perf_counter()-clock}
            populations['reteco_train'].extend(predict(models, [native[i] for i in held]))
            print(domain, fitting[domain], flush=True)
        external_hashes = {r['query_sha256'] for rows in separate.values() for r in rows}
        selected = [i for i,r in enumerate(native) if r['query_sha256'] not in external_hashes]
        clock = perf_counter()
        models = fit_models(native, features, y, selected)
        fitting['transfer'] = {'train': len(selected), 'fit_seconds': perf_counter()-clock}
        for name,rows in separate.items():
            populations[name] = predict(models, rows)
    sources = {name: file_sha(root/name) for name in files}
    hashes = {d: file_sha(path) for d,path in paths.items()}
    record = dict(populations=populations, fitting=fitting, source_sha256=sources, train_qrels_sha256=hashes,
                  cpu_seconds=perf_counter()-start, additional_model_calls=0, prompt_tokens=0, gpu_seconds=0,
                  api_cost=0, fit='leave-domain-out with query hash exclusion; pooled TRAIN for independent transfer')
    save(output, record)


def evaluate_panel(rows, labels, steps, corpus_hash):
    records, labels_pair, estimates, clusters = [], [], defaultdict(list), []
    for row in rows:
        d,q = key(row)
        gold = labels[d,q]
        base = row['base']
        head = set(base[:10])
        label_delta = [int(doc in gold)-int(base[SLOT] in gold) for doc in base[10:]]
        labels_pair.extend(label_delta)
        for arm,values in row['estimates'].items():
            estimates[arm].extend(values)
        n = {arm: ndcg_at_k(order,gold) for arm,order in row['rankings'].items()}
        hit, bound = {}, {}
        for arm,offers in row['offers'].items():
            hit[arm] = bool(set(offers)&gold)
            bound[arm] = max([n['current'], *[ndcg_at_k([*base[:SLOT], d, *base[SLOT+1:10]],gold) for d in offers]])
        units = {d: {d} for d in gold} if corpus_hash else steps[d].get(q, {})
        seen = coverage(head,units)
        effects = {}
        for arm,order in row['rankings'].items():
            support = coverage(order,units)
            effects[arm] = {'gained': len(support-seen), 'lost': len(seen-support),
                            'admitted': int(order != base[:10])}
        if effects['direction']['admitted'] != effects['factorized']['admitted']:
            raise ValueError(f'Factorization changed the question-level action budget for {d}/{q}')
        possible = 1 in label_delta
        gain = (1/log2(SLOT+2)) / sum(1/log2(i+2) for i in range(min(10,len(gold)))) if possible else 0.
        records.append(dict(domain=d,qid=q,ndcg=n,hit4=hit,oracle4=bound,edits=effects,
                            possible=possible, oracle_gain=gain,
                            changed_entrant=row['rankings']['direction'] != row['rankings']['factorized'],
                            relevant_outside=len(set(base[10:])&gold)))
        clusters.append(dict(corpus_sha256=corpus_hash or d,
                             positive_ids=sorted(gold) if corpus_hash else ['family:'+q.rsplit('_',1)[0],
                                                                          *('doc:'+doc for doc in sorted(gold))]))
    per_domain = defaultdict(list)
    for i,r in enumerate(records):
        per_domain[r['domain']].append(i)
    domains = sorted(per_domain)
    groups = [np.asarray(per_domain[d]) for d in domains]

    def macro(values):
        vec = np.asarray(values)
        return float(np.mean([vec[ix].mean() for ix in groups]))

    arms = ('current', *METHODS)
    scores = {arm: macro([r['ndcg'][arm] for r in records]) for arm in arms}
    contrasts = [('factorized', arm) for arm in ('current', 'pointwise', 'three_way', 'direction')]
    values = np.asarray([[r['ndcg'][a]-r['ndcg'][b] for a,b in contrasts] for r in records])
    paired = paired_intervals(clusters, groups, values, domains, [f'{a}_vs_{b}' for a,b in contrasts])
    deltas = np.asarray(labels_pair)
    different = deltas != 0
    probs = {name: np.asarray(v) for name,v in estimates.items()}
    fit_diagnostics = dict(pairs=len(deltas), label_disagreement=int(different.sum()),
                           beneficial_pairs=int((deltas>0).sum()), harmful_pairs=int((deltas<0).sum()),
                           disagreement_auc={a: roc_auc_score(different,probs[a]) for a in ('disagreement','three_way_disagreement')},
                           direction_auc={a: roc_auc_score(deltas[different]>0,probs[a][different]) for a in METHODS},
                           signed_gain_mse={a: float(np.mean((deltas-probs[a])**2)) for a in METHODS})
    fixed_questions = macro([r['oracle_gain'] * r['edits']['factorized']['admitted'] for r in records])
    budget_bound = []
    for indices in groups:
        count = sum(records[i]['edits']['factorized']['admitted'] for i in indices)
        gains = sorted((records[i]['oracle_gain'] for i in indices), reverse=True)
        budget_bound.append(sum(gains[:count])/len(indices))
    headroom = dict(chosen_queries=fixed_questions, matched_action_count=float(np.mean(budget_bound)),
                    unrestricted=macro([r['oracle_gain'] for r in records]),
                    changed_entrants=sum(r['changed_entrant'] for r in records))
    summary = dict(questions=len(records), scores=scores, paired=paired, fit_diagnostics=fit_diagnostics,
                   edit_counts={a:{m: sum(r['edits'][a][m] for r in records) for m in ('admitted','gained','lost')} |
                                  {'beneficial':sum(r['ndcg'][a]>r['ndcg']['current']+1e-12 for r in records),
                                   'harmful':sum(r['ndcg'][a]<r['ndcg']['current']-1e-12 for r in records)} for a in METHODS},
                   hit4={a:macro([r['hit4'][a] for r in records]) for a in rows[0]['offers']},
                   raw_hits4={a:sum(r['hit4'][a] for r in records) for a in rows[0]['offers']},
                   oracle4={a:macro([r['oracle4'][a] for r in records]) for a in rows[0]['offers']},
                   by_domain={d:{a: float(np.mean([records[i]['ndcg'][a] for i in per_domain[d]])) for a in arms} for d in domains},
                   repairable_queries=sum(r['possible'] for r in records), posthoc_budget_headroom=headroom)
    return summary, records


def evaluate(root,data,frozen,output):
    start = perf_counter()
    packet = load(frozen)
    if any(file_sha(root/name) != digest for name,digest in packet['source_sha256'].items()):
        raise ValueError('Prediction input hashes do not match the score cache')
    nat = packet['populations']['reteco_train']
    domains = {r['domain'] for r in nat}
    qpaths = {d: data/d/'qrels_train.txt' for d in domains}
    spaths = {d: data/d/'qrels_steps_train.txt' for d in domains}
    if {d:file_sha(p) for d,p in qpaths.items()} != packet['train_qrels_sha256']:
        raise ValueError('Native training label files changed')
    qrels = {(d,q):g for d,p in qpaths.items() for q,g in load_qrels(p).items()}
    steps = {d:read_steps(p) for d,p in spaths.items()}
    summaries, records = {}, {}
    summaries['reteco_train'], records['reteco_train'] = evaluate_panel(nat,qrels,steps,None)
    labels_used = {f'{d}/{p.name}':file_sha(p) for paths in (qpaths,spaths) for d,p in paths.items()}
    for name in EXTERNAL:
        labels, reference, hashes = external_labels(root,name)
        summaries[name],records[name] = evaluate_panel(packet['populations'][name],labels,None,reference['rows'][0]['corpus_sha256'])
        labels_used.update(hashes)
    contrasts = summaries['reteco_train']['paired']['estimates']
    advance = (contrasts['factorized_vs_current']['point'] >= .005
               and all(contrasts[f'factorized_vs_{arm}']['shared_support_ci95'][0] > 0 for arm in ('current','pointwise','three_way'))
               and all(summaries[n]['paired']['estimates']['factorized_vs_current']['point'] >= 0 for n in EXTERNAL))
    save(output, dict(summaries=summaries, rows=records, frozen_sha256=file_sha(frozen), label_sha256=labels_used,
                      advance=advance, cpu_seconds=perf_counter()-start, additional_model_calls=0, prompt_tokens=0,
                      gpu_seconds=0, api_cost=0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('freeze','score'))
    for name in ('archive-dir','data-root','output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    parser.add_argument('--predictions', type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Use a fresh output path')
    if args.stage == 'freeze':
        train_and_freeze(args.archive_dir,args.data_root,args.output)
        return
    if not args.predictions:
        parser.error('Scoring requires frozen predictions')
    evaluate(args.archive_dir,args.data_root,args.predictions,args.output)


if __name__ == '__main__':
    main()
