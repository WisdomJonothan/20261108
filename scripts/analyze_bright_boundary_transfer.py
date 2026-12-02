"""Attribute the frozen BRIGHT CE tuning gain to the initial dense top-ten boundary."""
import argparse
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
import psutil

from conditional_residual_retrieval import file_sha, load, save
from evaluate_bright_full_pipeline import components, ndcg
from prepare_bright_full_pipeline import DOMAINS
from score_query_fusion_ce import digest


GROUPS = ('dense_top10', 'dense_11_to_100')
MOVES = ('entry', 'exit', 'retained')
ESTIMATES = ('dense_top10', 'dense_11_to_100', 'outside_minus_inside')
DISCOUNT = 1 / np.log2(np.arange(10) + 2)


def attribute(dense, zero, tuned, gold):
    assert len(dense) == len(set(dense)) == 100
    assert set(dense) == set(zero) == set(tuned)
    first = set(dense[:10])
    ideal = DISCOUNT[:min(len(gold), 10)].sum()
    assert ideal > 0
    exposure = [dict(zip(rank[:10], DISCOUNT / ideal, strict=True)) for rank in (zero, tuned)]
    old, new = exposure
    change = np.zeros((2, 3))
    counts = np.zeros((2, 3), dtype=int)
    for doc in sorted(gold & (old.keys() | new.keys())):
        group = int(doc not in first)
        move = 0 if doc not in old else 1 if doc not in new else 2
        change[group, move] += new.get(doc, 0.) - old.get(doc, 0.)
        counts[group, move] += 1
    delta = ndcg(tuned, gold) - ndcg(zero, gold)
    assert abs(change.sum() - delta) < 1e-12
    return dict(change=change.tolist(), judged_document_counts=counts.tolist(), delta=delta,
                pool_has_positive=bool(gold.intersection(dense)),
                outside_has_positive=bool(gold.intersection(dense[10:])))


def paired_intervals(rows, by_collection, values, group_names, measures, cluster_labels=None):
    draws = 10000
    width = len(measures)
    assert values.shape == (len(rows), width) and len(by_collection) == len(group_names)
    point = np.mean([values[g].mean(axis=0) for g in by_collection], axis=0)
    rng = np.random.default_rng(20261203)
    query = np.zeros((draws, width))
    for g in by_collection:
        indices = rng.choice(g, size=(draws, len(g)), replace=True)
        query += values[indices].mean(axis=1) / len(by_collection)
    stderr = query.std(axis=0, ddof=1)
    centered = np.divide(np.abs(query-point), stderr, out=np.zeros_like(query), where=stderr>0)
    radius = np.quantile(centered.max(axis=1), .95) * stderr

    cluster = components(rows) if cluster_labels is None else np.unique(cluster_labels,return_inverse=True)[1]
    assert len(cluster)==len(rows)
    n = int(cluster.max()) + 1
    rng = np.random.default_rng(20261204)
    samples = []
    accepted = attempts = 0
    while accepted < draws:
        ids = rng.integers(0, n, size=(64, n))
        weights = np.zeros((64, n), dtype=int)
        np.add.at(weights, (np.arange(64)[:, None], ids), 1)
        batch = np.zeros((64, width))
        valid = np.ones(64, dtype=bool)
        for g in by_collection:
            w = weights[:, cluster[g]]
            size = w.sum(axis=1)
            valid &= size > 0
            batch += (w @ values[g]) / np.maximum(size, 1)[:, None] / len(by_collection)
        attempts += len(batch)
        samples.append(batch[valid])
        accepted += int(valid.sum())
    cluster_draws = np.concatenate(samples)[:draws]
    stats = {}
    for j, key in enumerate(measures):
        lodo = {name: float(np.mean([values[g, j].mean() for i, g in enumerate(by_collection) if i != k]))
                for k, name in enumerate(group_names) if len(by_collection)>1}
        stats[key] = dict(point=float(point[j]), paired_query_ci95=np.quantile(query[:, j], [.025,.975]).tolist(),
            simultaneous_ci95=[float(point[j]-radius[j]),float(point[j]+radius[j])],
            shared_support_ci95=np.quantile(cluster_draws[:, j], [.025,.975]).tolist(),
            leave_one_collection_out=lodo)
    return dict(estimates=stats, draws=draws, components=n, attempted_component_draws=attempts)


def summarize(rows):
    groups = [np.array([i for i, row in enumerate(rows) if row['domain'] == d]) for d in DOMAINS]
    assert all(len(g) for g in groups)
    cells = {}
    for key in rows[0]['cells']:
        records = [r['cells'][key] for r in rows]
        changes = np.array([r['change'] for r in records])
        counts = np.sum([r['judged_document_counts'] for r in records], axis=0)
        per_collection = np.array([changes[g].mean(axis=0) for g in groups])
        macro = per_collection.mean(axis=0)
        cells[key] = dict(macro_by_group_and_move=macro.tolist(), macro_total=float(macro.sum()),
            group_totals=dict(zip(GROUPS, macro.sum(axis=1).tolist(), strict=True)),
            per_collection=dict(zip(DOMAINS, per_collection.tolist(), strict=True)),
            unweighted_judged_document_counts=counts.tolist(),
            zero_positive_pools=sum(not r['pool_has_positive'] for r in records),
            questions_with_judged_outside_positive=sum(r['outside_has_positive'] for r in records))
        if key == 'frozen/fusion':
            inside, outside = changes.sum(axis=2).T
            cells[key]['paired_inference'] = paired_intervals(rows, groups, np.column_stack((inside,outside,outside-inside)), DOMAINS, ESTIMATES)
    return dict(questions=len(rows), cells=cells)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--work', type=Path, default=Path('D:/RETECO/experiments/bright-full-pipeline-20261202'))
    cli.add_argument('--public', type=Path, default=Path(__file__).resolve().parents[1]/'results/analysis')
    cli.add_argument('--output', type=Path, required=True)
    a = cli.parse_args()
    wall, cpu = perf_counter(), process_time()
    graded = load(a.work/'graded-query-metrics.private.json.gz')
    assert graded['sha256'] == digest(graded['rows'])
    reference = load(a.public/'bright_full_pipeline_results_20261202.json.gz')
    rows = []
    for domain in DOMAINS:
        path = a.public/f'bright_full_pipeline_{domain}_rankings_20261202.json.gz'
        assert file_sha(path) == reference['frozen_file_sha256'][domain]
        ranks = load(path)
        assert digest(ranks['rows']) == ranks['sha256']
        targets = [r for r in graded['rows'] if r['domain'] == domain]
        for prediction, target in zip(ranks['rows'], targets, strict=True):
            assert prediction['qid'] == target['qid']
            cells = {}
            for encoder in ('frozen','adapted'):
                dense = prediction['ranks'][encoder+'/dense']
                for arm in ('fusion','ce'):
                    zero = encoder+'/zero_'+arm
                    tuned = encoder+'/tuned_'+arm
                    result = attribute(dense, prediction['ranks'][zero], prediction['ranks'][tuned], set(target['positive_ids']))
                    assert abs(result['delta'] - (target['ndcg10'][tuned]-target['ndcg10'][zero])) < 1e-12
                    cells[encoder+'/'+arm] = result
            rows.append({**target,'cells':cells})
    clean = [r for r in rows if not (r['native_exact_overlap'] or r['lexical_source_overlap'])]
    assert (len(rows), len(clean)) == (1384, 1377)
    full, sensitivity = summarize(rows), summarize(clean)
    for summary, key in [(full,'full'), (sensitivity,'exact_or_lexical_source_overlap_removed')]:
        for encoder in ('frozen','adapted'):
            score = summary['cells'][encoder+'/fusion']['macro_total']
            expected = reference[key]['contrasts']['ce_tuning_with_'+encoder+'_queries']['delta']
            assert abs(score-expected) < 1e-12
    packet = dict(scope='Post-outcome explanation on twelve fixed external BRIGHT collections',
        groups=GROUPS, moves=MOVES, counts_note='Retained counts include documents staying at the same rank',
        full=full, exact_or_lexical_source_overlap_removed=sensitivity,
        frozen_rank_sha256=reference['frozen_file_sha256'], graded_input_sha256=graded['sha256'],
        cost=dict(wall_seconds_before_serialization=perf_counter()-wall,process_cpu_seconds=process_time()-cpu,
            peak_process_working_set_bytes=getattr(psutil.Process().memory_info(),'peak_wset',None),
            new_model_inputs=0, model_forwards=0, input_tokens=0, generated_tokens=0, gpu_hours=0, api_charge=0))
    save(a.output, packet)
    print(json.dumps(full['cells']['frozen/fusion']['group_totals'], indent=2))


if __name__ == '__main__':
    main()
