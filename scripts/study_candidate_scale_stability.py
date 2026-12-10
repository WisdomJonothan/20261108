"""Freeze and grade rankings that average document discounts over candidate-derived scales."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from study_ordered_window_evidence import (
    DATASETS, MODES, PUBLIC, ROOT, allocate, build, components, digest, judgments,
    ndcg_at_k, paired_intervals, read_json, sha, write_json,
)


PREFIX = 'candidate_scale_stability_20261211'
POLICIES = ('equal_z', 'rrf', 'mean_weight', 'mean_discount', 'uniform_discount')
DISCOUNT = 1 / np.log2(np.arange(2, 12))


def artifact(dataset, kind):
    return PUBLIC / f'{dataset}_{PREFIX}_{kind}.json.gz'


def score_order(values):
    return np.argsort(-values, kind='stable')


def averaging(dense, ce, weights, base):
    scores = (1 - weights[:, None]) * dense + weights[:, None] * ce
    orders = score_order(scores)[:, :10]
    values = np.bincount(orders.ravel(), weights=np.tile(DISCOUNT, len(orders)), minlength=len(base))
    return base[score_order(values[base])][:10], orders


def sensitivity(dense, ce, base):
    """Closed interval where every original in/out score difference stays nonnegative."""
    d = dense[base[:10], None] - dense[base[10:]]
    c = ce[base[:10], None] - ce[base[10:]]
    slope = c - d
    low = max(0., np.max(-d[slope > 0] / slope[slope > 0], initial=-np.inf))
    high = min(1., np.min(-d[slope < 0] / slope[slope < 0], initial=np.inf))
    assert low <= .5 + 1e-12 and high >= .5 - 1e-12
    return low, high


def rankings(dense, ce, rng):
    base = score_order(dense + ce)
    subsets = np.ones((32, len(base)), dtype=bool)
    for subset in subsets:
        subset[rng.choice(base[10:], 20, replace=False)] = False
    d_scale = np.maximum(np.std(np.broadcast_to(dense, subsets.shape), axis=1, where=subsets), 1e-12)
    c_scale = np.maximum(np.std(np.broadcast_to(ce, subsets.shape), axis=1, where=subsets), 1e-12)
    weight = d_scale / (d_scale + c_scale)
    average_weight = weight.mean()
    integrated, orders = averaging(dense, ce, weight, base)
    quantiles = np.quantile(weight, [.05, .95])
    uniform, _ = averaging(dense, ce, np.linspace(*quantiles, 32), base)
    rrf = 1 / (61 + np.argsort(score_order(dense))) + 1 / (61 + np.argsort(score_order(ce)))
    results = (base[:10], score_order(rrf)[:10], score_order((1-average_weight)*dense+average_weight*ce)[:10],
               integrated, uniform)
    low, high = sensitivity(dense, ce, base)
    changed = np.any(np.sort(orders, axis=1) != np.sort(base[:10]), axis=1)
    distant = (weight < low - 1e-12) | (weight > high + 1e-12)
    interior = (weight > low + 1e-12) & (weight < high - 1e-12)
    assert np.all(changed[distant]) and not np.any(changed[interior])
    return dict(zip(POLICIES, results, strict=True)), dict(
        weight_mean=float(average_weight), weight_std=float(weight.std()),
        stable_weight_interval=[float(low), float(high)], changed_draws=int(changed.sum()),
        changed_documents=len(set(integrated) - set(base[:10])), mask_sha256=digest(subsets.tolist()))


def freeze(root, dataset):
    start = perf_counter()
    records, banks, provenance = build(root, dataset)
    prepared = perf_counter()
    predictions = []
    for i, record in enumerate(records):
        key = (dataset, record['domain'], record['qid'])
        seed = int(digest([PREFIX, *key])[:16], 16)
        row = {k: record[k] for k in ('domain', 'qid', 'component')}
        row['pool_sha256'] = digest(record['docs'])
        row['ranks'], row['diagnostics'] = {}, {}
        for mode in MODES:
            dense, ce = banks[mode][0][i][:, :2].T
            output, audit = rankings(dense, ce, np.random.default_rng(seed))
            row['ranks'][mode] = {k: [record['docs'][j] for j in indices] for k, indices in output.items()}
            row['diagnostics'][mode] = audit
        predictions.append(row)
    cost = dict(input_seconds=prepared-start, rank_seconds=perf_counter()-prepared, new_model_calls=0, new_tokens=0)
    write_json(artifact(dataset, 'ranks'), dict(rows=predictions, sha256=digest(predictions), provenance=provenance, cost=cost))
    print(dataset, len(predictions), cost, flush=True)


def grade(root, dataset):
    import pytrec_eval

    packet = read_json(artifact(dataset, 'ranks'))
    assert digest(packet['rows']) == packet['sha256']
    rows = packet['rows']
    gold, metadata, _ = judgments(root, dataset, rows)
    for r in rows:
        key = r['domain'], r['qid']
        meta = metadata.get(key, {})
        r['positive_ids'] = sorted(gold[key])
        r['corpus_sha256'] = meta.get('corpus_sha256', key[0])
        r['overlap'] = bool(meta.get('native_exact_overlap') or meta.get('lexical_source_overlap'))
        r['scores'] = {m: [ndcg_at_k(r['ranks'][m][p], gold[key]) for p in POLICIES] for m in MODES}
        r['membership_and_order'] = {m: allocate(r['ranks'][m]['equal_z'], r['ranks'][m]['mean_discount'], gold[key]) for m in MODES}
        assert all(abs(sum(r['membership_and_order'][m]) - (r['scores'][m][3] - r['scores'][m][0])) < 1e-12 for m in MODES)
    scorer = pytrec_eval.RelevanceEvaluator({str(i): dict.fromkeys(r['positive_ids'], 1) for i, r in enumerate(rows)}, {'ndcg_cut.10'})
    for mode in MODES:
        for j, policy in enumerate(POLICIES):
            run = {str(i): {d: float(10-k) for k, d in enumerate(r['ranks'][mode][policy])} for i, r in enumerate(rows)}
            replay = scorer.evaluate(run)
            assert len(replay) == len(rows)
            assert max(abs(replay[str(i)]['ndcg_cut_10'] - r['scores'][mode][j]) for i, r in enumerate(rows)) < 1e-12

    cohorts = {'all': rows}
    if dataset == 'bright':
        cohorts['without_known_overlap'] = [r for r in rows if not r['overlap']]
        assert len(cohorts['without_known_overlap']) == 1377
    out = {}
    for name, selected in cohorts.items():
        groups = sorted({r['domain'] for r in selected})
        strata = [np.array([i for i, r in enumerate(selected) if r['domain'] == group]) for group in groups]
        cluster = [r['component'] for r in selected] if dataset == 'native' else components(selected)
        out[name] = dict(queries=len(selected), modes={})
        for mode in MODES:
            values = np.array([r['scores'][mode] for r in selected])
            mean = np.mean([values[idx].mean(0) for idx in strata], axis=0)
            comparisons = tuple(p for p in POLICIES if p != 'mean_discount')
            diff = np.column_stack([values[:, 3] - values[:, POLICIES.index(p)] for p in comparisons])
            events = np.array([[r['diagnostics'][mode]['changed_draws'] / 32,
                                r['diagnostics'][mode]['changed_documents'] > 0,
                                *r['membership_and_order'][mode]] for r in selected])
            macro = np.mean([events[idx].mean(0) for idx in strata], axis=0)
            out[name]['modes'][mode] = dict(macro=dict(zip(POLICIES, mean.tolist(), strict=True)),
                paired=paired_intervals(selected, strata, diff, groups, comparisons, cluster),
                diagnostics=dict(zip(('draw_membership_change', 'final_membership_change', 'membership', 'retained_order'), macro.tolist(), strict=True)))
    for row in rows:
        row.pop('ranks')
    write_json(artifact(dataset, 'results'), dict(cohorts=out, rows=rows, predictions_sha256=packet['sha256'],
               ranks_file_sha256=sha(artifact(dataset, 'ranks')), independent_score_checks=len(rows)*len(MODES)*len(POLICIES)))
    print(dataset, out['all']['modes']['tuned']['macro'], flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('freeze', 'grade'))
    cli.add_argument('dataset', choices=DATASETS)
    cli.add_argument('--root', type=Path, default=ROOT)
    args = cli.parse_args()
    (freeze if args.stage == 'freeze' else grade)(args.root, args.dataset)
