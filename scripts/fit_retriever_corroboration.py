"""Estimate the contribution of retrieval-source corroboration on held-out domains."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

from check_head_release import label_bank
from conditional_residual_retrieval import DOMAINS, file_sha, load, save
from evaluate_fixed_pool_cutoff import PUBLIC, frozen_path
from native_fixed_budget_nomination import z
from score_query_fusion_ce import digest


FIT = PUBLIC / 'retriever_corroboration_fit_20261203.json'
EXTERNAL = 'source-corroboration-nfcorpus-20261203'


def forecast_path(dataset):
    return PUBLIC / f'{dataset}_corroboration_rankings_20261203.json.gz'


def inputs(row):
    ranks = np.array([row['first_ranks'], row['second_ranks']])
    seen = (ranks > 0) & (ranks <= 100)
    counts = seen.sum(axis=0)
    assert ranks.shape == (2, 100) and np.all(counts > 0)
    votes = (seen / (60 + ranks)).sum(axis=0)
    flags = np.array([seen[0] & ~seen[1], seen[1] & ~seen[0]]).T.astype(float)
    return votes, z(votes / counts), flags


def fit(rows, gold):
    eligible = []
    for row in rows:
        target = np.array([doc in gold[row['domain'], row['qid']] for doc in row['mixed']])
        if target.any():
            _, base, flags = inputs(row)
            eligible.append((row, base, flags, target / target.sum()))
    histogram = Counter(row['domain'] for row, *_ in eligible)
    weight = np.array([1 / (len(histogram) * histogram[r['domain']]) for r, *_ in eligible])
    assert abs(weight.sum() - 1) < 1e-10
    base, flags, target = [np.stack(col) for col in list(zip(*eligible))[1:]]
    n = len(eligible)

    def objective(beta):
        logits = base + flags @ beta
        norm = logsumexp(logits, axis=1)
        probabilities = np.exp(logits - norm[:, None])
        loss = weight @ (norm - (logits * target).sum(axis=1)) + beta @ beta / (2 * n)
        grad = np.einsum('q,qd,qdi->i', weight, probabilities - target, flags) + beta / n
        return loss, grad

    result = minimize(objective, np.zeros(2), jac=True, method='BFGS', options={'gtol': 1e-8})
    assert np.max(np.abs(result.jac)) < 1e-7, result.message
    return dict(beta=result.x.tolist(), objective=float(result.fun), max_gradient=float(np.max(np.abs(result.jac))),
                eligible=n, domains=dict(histogram), fit_key_sha256=digest([(r['domain'], r['qid']) for r,*_ in eligible]))


def fit_native(root):
    source = load(frozen_path('native'))
    assert digest(source['rows']) == source['sha256']
    rows = source['rows']
    gold = label_bank(rows, root/'data/track1_tempo', None, 'reteco')
    tick = perf_counter()
    models = {}
    for domain in DOMAINS:
        held = {r['component'] for r in rows if r['domain'] == domain}
        training = [r for r in rows if r['domain'] != domain and r['component'] not in held]
        models[domain] = fit(training, gold)
        models[domain]['excluded_shared_component_rows'] = sum(r['domain'] != domain and r['component'] in held for r in rows)
    models['external'] = fit(rows, gold)
    packet = dict(models=models, model_sha256=digest(models), native_input_sha256=source['sha256'],
                  qrels_sha256={d:file_sha(root/'data/track1_tempo'/d/'qrels_train.txt') for d in DOMAINS},
                  train_seconds=perf_counter()-tick, parameter_order=['mxbai_only','diver_only'])
    FIT.write_text(json.dumps(packet, indent=2)+'\n', encoding='utf8')


def external_inputs(root):
    work = root/'experiments'/EXTERNAL
    lock = json.loads((PUBLIC/'nfcorpus_cutoff_query_lock_20261203.json').read_text(encoding='utf8'))
    source, bank = [load(work / name) for name in ('retrieval.json.gz', 'scores.json.gz')]
    assert digest(source['rows']) == source['sha256'] and digest(bank['rows']) == bank['row_sha256']
    assert bank['query_sha256'] == lock['query_sha256'] and bank['model_sha256'] == lock['model_sha256']['tuned_sha256']
    rows = []
    for s, b in zip(source['rows'], bank['rows'], strict=True):
        assert s['qid'] == b['qid'] and s['mixed'] == b['docs']
        r = dict(domain='nfcorpus', qid=b['qid'], mixed=b['docs'], ce=[x['score'] for x in b['documents']])
        for field in ('first','second'):
            pos = {doc:i for i,doc in enumerate(s[field], 1)}
            assert len(pos) == 1000
            r[field+'_ranks'] = [pos.get(doc, 0) for doc in b['docs']]
        rows.append(r)
    assert [r['qid'] for r in rows] == lock['test_qids']
    return rows, dict(retrieval=source['sha256'], ce=bank['row_sha256'],
                      retrieval_cost=source['cost'], ce_cost=bank['new_cost'])


def predict(dataset, root):
    fitted = json.loads(FIT.read_text(encoding='utf8'))
    assert digest(fitted['models']) == fitted['model_sha256']
    if dataset == 'nfcorpus':
        rows, source = external_inputs(root)
    else:
        packet = load(frozen_path(dataset))
        rows = packet['rows']
        assert digest(rows) == packet['sha256']
        source = dict(rank_sha256=packet['sha256'])
    out = []
    tick = perf_counter()
    for row in rows:
        model = fitted['models'][row['domain'] if dataset == 'native' else 'external']
        votes, base, flags = inputs(row)
        offsets = flags @ model['beta']
        perm = sorted(range(100), key=lambda i:hashlib.sha256(
            f"corroboration-v1|{row['domain']}|{row['qid']}|{i}".encode()).digest())
        ce = z(np.array(row['ce']))
        arms = dict(rrf=votes, nonzero_mean=base, calibrated=base+offsets, permuted=base+offsets[perm])
        ranks = {arm:[row['mixed'][i] for i in np.argsort(-(z(prior)+ce),kind='stable')]
                 for arm,prior in arms.items()}
        if 'ranks' in row:
            assert ranks['rrf'] == row['ranks']['shallow']
        out.append(dict(domain=row['domain'], qid=row['qid'], component=row.get('component'), ranks=ranks,
                        first_only=[d for d,f in zip(row['mixed'],flags[:,0],strict=True) if f],
                        second_only=[d for d,f in zip(row['mixed'],flags[:,1],strict=True) if f]))
    elapsed = perf_counter()-tick
    save(forecast_path(dataset), dict(rows=out, sha256=digest(out), fit_sha256=fitted['model_sha256'], source=source,
                                       all_four_policies_seconds=elapsed,new_neural_calls=0,generated_tokens=0))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('fit','native','scifact','nfcorpus'))
    cli.add_argument('--root',type=Path,default=Path('D:/RETECO'))
    a = cli.parse_args()
    if a.stage == 'fit':
        fit_native(a.root)
    else:
        predict(a.stage,a.root)
