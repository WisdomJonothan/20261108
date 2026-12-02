"""Measure coverage relative to uniform choices at fixed binary relevance positions."""
import argparse
import json
from math import comb, isclose
from pathlib import Path

import numpy as np

from analyze_bright_boundary_transfer import paired_intervals
from conditional_residual_retrieval import DOMAINS, file_sha, load, save
from coverage_cf_bound import read_qrels
from evaluate_bright_full_pipeline import components
from score_query_fusion_ce import digest


MEASURES = ('observed', 'uniform', 'identity_advantage')


def measure(rank, gold, steps):
    pool = set(rank)
    assert len(rank) == len(pool) == 100 and steps and all(step <= gold for step in steps)
    head = set(rank[:10])
    positives, hits = len(pool & gold), len(head & gold)
    choices = comb(positives, hits)
    # Integer arithmetic counts subsets exactly, even when only one choice exists.
    covered = sum(bool(head & step) for step in steps)
    missing_subsets = sum(comb(positives - len(pool & step), hits) for step in steps)
    observed = covered / len(steps)
    possible = choices * len(steps)
    uniform = (possible - missing_subsets) / possible
    return dict(positive_pool=positives, positive_head=hits, observed=observed,
                uniform=uniform, identity_advantage=observed-uniform)


def record(domain, qid, component, ranks, gold, steps):
    masks = [set(rank) for rank in ranks.values()]
    assert all(pool == masks[0] for pool in masks)
    return dict(domain=domain, qid=qid, component=component, steps=len(steps),
                empty_steps=sum(not step for step in steps),
                multiple=all(steps) and not set.intersection(*steps),
                arms={name: measure(rank, gold, steps) for name, rank in ranks.items()})


def native(public, root, stage):
    design_path = public / 'native_minimum_evidence_inventory_20261203.json.gz'
    design = load(design_path)
    assert design['rows_sha256'] == digest(design['rows'])
    items = {(r['domain'], r['qid']): r for r in design['rows']}
    lineage = {'inventory': file_sha(design_path)}
    primary = None
    if stage == 'crossfit':
        result_path = public / 'native_crossfit_results_20261203.json.gz'
        if not result_path.is_file():
            raise SystemExit('Awaiting the complete three-fold evaluation.')
        primary = load(result_path)
        assert primary['queries'] == 1211 and primary['assignment_sha256'] == design['assignment_sha256']
        lineage['complete_evaluation'] = file_sha(result_path)
    gold = {}
    for d in DOMAINS:
        path = root / 'data/track1_tempo' / d / 'qrels_train.txt'
        assert file_sha(path) == design['source_sha256'][d][path.name]
        gold[d] = read_qrels(path)
    rows = []
    for fold in range(3):
        if primary is None:
            path = root / f'experiments/native-crossfit-20261203/fold{fold}/held-retrieval.json.gz'
            prep_path = public / f'native_crossfit_fold{fold}_preparation_20261203.json'
            expected = json.loads(prep_path.read_text())['held_retrieval_sha256']
        else:
            path = public / f'native_crossfit_fold{fold}_rankings_20261203.json.gz'
            assert file_sha(path) == primary['fold_costs'][str(fold)]['rank_file_sha256']
            expected = None
        bank = load(path)
        assert bank['sha256'] == digest(bank['rows'])
        if expected is not None:
            assert bank['sha256'] == expected
        lineage[f'fold{fold}'] = bank['sha256']
        for ranked in bank['rows']:
            d, q = ranked['domain'], ranked['qid']
            if (d, q) not in items:
                continue
            item = items[d, q]
            assert item['fold'] == fold
            ranks = {'dense': ranked['docs']} if primary is None else {
                arm: ranked['ranks'][arm] for arm in ('zero/fusion', 'tuned/fusion')}
            row = record(d, q, item['component'], ranks, gold[d][q], [set(s) for s in item['steps']])
            assert row['multiple'] == (item['corpus']['minimum'] >= 2)
            rows.append(row)
    assert len(rows) == len(items) == 1121 and {(r['domain'], r['qid']) for r in rows} == items.keys()
    assert sum(r['multiple'] for r in rows) == 584
    return rows, lineage


def godot(public, root):
    from grade_freshstack_godot import load_nugget_judgments

    result_path = public / 'freshstack_godot_results_20261203.json.gz'
    if not result_path.is_file():
        raise SystemExit('Awaiting complete Godot4 grading with the official metrics.')
    result = load(result_path)
    bank = load(public / 'freshstack_godot_rankings_20261203.json.gz')
    assert bank['sha256'] == digest(bank['rows']) == result['rank_sha256']
    lock = json.loads((public / 'freshstack_godot_lock_20261203.json').read_text())
    source = root / 'experiments/freshstack-godot-20261203/raw/queries.parquet'
    nuggets, mapping, qrels = load_nugget_judgments(source, lock['source']['queries']['archive_sha256'])
    qids = result['eligible_qids']
    assert set(qids) == qrels.keys() and len(qids) == len(qrels)
    ranked = {r['qid']: r['ranks'] for r in bank['rows']}
    gold = {q: {d for d,v in qrels[q].items() if v > 0} for q in qids}
    clusters = components([dict(corpus_sha256=lock['corpus_sha256'], positive_ids=gold[q]) for q in qids])
    rows = []
    for q, group in zip(qids, clusters, strict=True):
        steps = [{d for d,v in nuggets[s].items() if v > 0} for s in mapping[q]]
        ranks = {arm: ranked[q][arm] for arm in ('zero/fusion', 'tuned/fusion')}
        rows.append(record('Godot4', q, int(group), ranks, gold[q], steps))
    return rows, dict(rank_sha256=bank['sha256'], completed_evaluation=file_sha(result_path))


def summarize(rows):
    if not rows:
        return dict(queries=0)
    domains = sorted({r['domain'] for r in rows})
    groups = [np.array([i for i,r in enumerate(rows) if r['domain']==d]) for d in domains]
    arrays = {arm: np.array([[r['arms'][arm][m] for m in MEASURES] for r in rows])
              for arm in rows[0]['arms']}
    macro = {arm: dict(zip(MEASURES,np.mean([v[g].mean(axis=0) for g in groups],axis=0).tolist(),strict=True))
             for arm,v in arrays.items()}
    contrast = next(iter(arrays.values())) if 'dense' in arrays else arrays['tuned/fusion'] - arrays['zero/fusion']
    assert np.allclose(contrast[:,0], contrast[:,1]+contrast[:,2], atol=1e-13, rtol=0)
    labels = [r['component'] for r in rows]
    inference = paired_intervals(rows, groups, contrast, domains, MEASURES, labels)
    if len(set(labels)) == 1:
        for item in inference['estimates'].values():
            item['shared_support_ci95'] = None
    return dict(queries=len(rows), empty_step_queries=sum(r['empty_steps']>0 for r in rows),
                domains=domains, macro=macro, inference=inference,
                per_domain_contrast={d: dict(zip(MEASURES,contrast[g].mean(axis=0).tolist(),strict=True))
                                     for d,g in zip(domains,groups,strict=True)})


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('dense','crossfit','godot'))
    cli.add_argument('--root',type=Path,default=Path('D:/RETECO'))
    cli.add_argument('--public',type=Path,default=Path(__file__).resolve().parents[1]/'results/analysis')
    args=cli.parse_args()
    rows,lineage=godot(args.public,args.root) if args.stage=='godot' else native(args.public,args.root,args.stage)
    summaries={name:summarize(subset) for name,subset in [('all',rows),('multiple',[r for r in rows if r['multiple']])]}
    for group in summaries.values():
        for estimates in group.get('macro',{}).values():
            assert isclose(estimates['observed'],estimates['uniform']+estimates['identity_advantage'],abs_tol=1e-12)
    save(args.public/f'evidence_choice_{args.stage}_20261203.json.gz',
         dict(stage=args.stage, sources=lineage, groups=summaries, per_query=rows, additional_model_calls=0))
    print(args.stage,{name:v['macro'] for name,v in summaries.items() if v['queries']})


if __name__=='__main__':
    main()
