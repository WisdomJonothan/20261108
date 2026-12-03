"""Trace held-corpus changes to positives seen only as unlabeled candidates or unseen in fitting."""
import argparse
from collections import defaultdict
from math import log2
from pathlib import Path

import numpy as np

from analyze_bright_boundary_transfer import paired_intervals
from conditional_residual_retrieval import DOMAINS, load, save
from score_query_fusion_ce import digest
from search_two_sided_dense import FROZEN, PUBLIC


def mass(ranking, gold, exposed):
    ideal = sum(1/log2(i+2) for i in range(min(10, len(gold))))
    metrics = np.zeros((2, 2))
    for i, doc in enumerate(ranking[:100]):
        if doc in gold:
            layer = int(doc in exposed)
            metrics[layer, 1] += 1/len(gold)
            if i < 10:
                metrics[layer, 0] += 1/(ideal*log2(i+2))
    return metrics


def analyze(work):
    fitting = load(work/'groups.private.json.gz')
    bank = load(FROZEN)
    scores = load(PUBLIC/'two_sided_dense_results_20261203.json.gz')
    assert digest(fitting['rows']) == fitting['sha256'] == bank['supervision_lock_sha256']
    assert digest(bank['rows']) == bank['sha256'] == scores['predictions']
    keys = {(r['domain'], r['qid']): r for r in fitting['rows']}
    seen, supervised = defaultdict(set), defaultdict(set)
    for r in fitting['rows']:
        for fold in range(3):
            if r['fold'] != fold and r['n_positive']:
                group = (fold, r['domain'])
                seen[group].update(r['group'])
                supervised[group].update(d for d, y in zip(r['group'], r['gold'], strict=True) if y)
    rows = []
    arms = ('frozen','query_taught','both_taught')
    for r, judged in zip(bank['rows'], scores['rows'], strict=True):
        d, q = r['domain'], r['qid']
        assert (d, q, r['fold']) == (judged['domain'], judged['qid'], judged['fold'])
        fit = keys[d, q]
        assert (fit['fold'], fit['component']) == (r['fold'], r['component'])
        gold = {doc for doc, y in zip(fit['group'], fit['gold'], strict=True) if y}
        group = (r['fold'], d)
        assert len(gold) == fit['n_positive'] and gold.isdisjoint(supervised[group])
        by_arm = {}
        for arm in arms:
            parts = mass(r['ranks'][arm], gold, seen[group])
            np.testing.assert_allclose(parts.sum(axis=0), judged['scores'][arm], rtol=0, atol=1e-12)
            by_arm[arm] = parts.ravel().tolist()
        rows.append(dict(domain=d, qid=q, component=r['component'], fold=r['fold'],
                         positive_unexposed=len(gold-seen[group]), positive_exposed=len(gold&seen[group]),
                         contributions=by_arm))
    groups = [np.array([i for i,r in enumerate(rows) if r['domain']==d]) for d in DOMAINS]
    measures = [f'{layer}_{metric}' for layer in ('unexposed','exposed') for metric in ('ndcg10','recall100')]
    arrays = {arm: np.array([r['contributions'][arm] for r in rows]) for arm in arms}
    contrasts = {}
    for control in ('frozen','query_taught'):
        contrasts[control] = paired_intervals(rows, groups, arrays['both_taught']-arrays[control],
                                              DOMAINS, measures, [r['component'] for r in rows])
    totals = {f:sum(r[f] for r in rows) for f in ('positive_unexposed','positive_exposed')}
    save(PUBLIC/'two_sided_dense_exposure_20261203.json.gz',
         dict(rows=rows, measures=measures, contrasts=contrasts, judged_query_document_pairs=totals,
              prediction_sha256=bank['sha256'], fitting_sha256=fitting['sha256']))
    print('Held judged query-document pairs by exposure', totals)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--work', type=Path, required=True)
    analyze(cli.parse_args().work)
