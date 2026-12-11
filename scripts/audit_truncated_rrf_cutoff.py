"""Separate the membership premium from rank credit in truncated reciprocal fusion."""

import argparse
from math import fsum
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np

from analyze_bright_boundary_transfer import paired_intervals
from audit_evidence_reading_width import indexed, movements
from compare_anchor_reference import load as read_json
from conditional_residual_retrieval import file_sha, load, save
from ir_metrics import ndcg_at_k
from official.scorer import load_qrels
from replay_consensus_head import head
from replay_evidence_ranking_consensus import reciprocal
from replay_incumbent_evidence import key
from replay_marginal_fusion_weights import prepare


EXTERNAL = {'musique': 192, 'multihop_news': 42}
ARMS = ('rrf60','centered','rrf2','borda')
CONTRASTS = (('centered','rrf60'), ('rrf2','rrf60'), ('borda','rrf60'), ('centered','rrf2'), ('centered','borda'))
CROSSED_CONTRASTS = (('rrf_membership_centered_order','rrf60'), ('centered','centered_membership_rrf_order'),
                     ('centered_membership_rrf_order','rrf60'), ('centered','rrf_membership_centered_order'))


def orders(lists, crossed=False):
    positions, scores = {}, {}
    for ballot in lists:
        if len(ballot) != 10 or len(set(ballot)) != 10:
            raise ValueError('Every input ballot must be a list of ten different documents')
        for rank, doc in enumerate(ballot, 1):
            positions.setdefault(doc, []).append(rank)
            scores[doc] = scores.get(doc, 0.) + 1/(60+rank)
    counts = {doc: len(ranks) for doc, ranks in positions.items()}
    baseline = reciprocal(lists, 60, top_k=None)
    centered = sorted(baseline, key=lambda d: -(scores[d] - counts[d]/71))
    if list(map(counts.get, baseline)) != sorted(counts.values(), reverse=True):
        raise ValueError('The original RRF order must respect vote count')
    for c in range(1, len(lists)+1):
        if [d for d in baseline if counts[d]==c] != [d for d in centered if counts[d]==c]:
            raise ValueError('Cutoff centering must preserve the order among equal-count documents')
    borda = sorted(positions, key=lambda d: -sum(11-rank for rank in positions[d]))
    variants = dict(rrf60=baseline[:10],centered=centered[:10],rrf2=reciprocal(lists,2),borda=borda[:10])
    if crossed:
        first, second = set(baseline[:10]), set(centered[:10])
        variants.update(rrf_membership_centered_order=[doc for doc in centered if doc in first],
                        centered_membership_rrf_order=[doc for doc in baseline if doc in second])
    return variants, counts


def native_data(source, crossed=False):
    for row in prepare(source):
        ballots = [list(ranks) for group in row['votes'] for ranks in group]
        ranks, counts = orders(ballots, crossed)
        for name, rank in ranks.items():
            ranks[name] = head(rank, row['pointwise'], row['proof'], True, .5)
        if ranks['rrf60'] != row['current']:
            raise ValueError(f'Unexpected maintained native reference for {key(row)}')
        yield {k: row[k] for k in ('domain','qid','panel')} | dict(rankings=ranks,counts=counts)


def external_data(path, dataset, crossed=False):
    rows = load(path)['rows']
    if len(indexed(rows)) != EXTERNAL[dataset]:
        raise ValueError(f'Unexpected question count for {dataset}')
    for row in rows:
        dense, tuned, zero = row['dense'],row['ranks']['tuned'],row['ranks']['zero']
        if not set(dense)==set(tuned)==set(zero) or len(set(dense)) != 100:
            raise ValueError(f'External paths must share their top hundred for {key(row)}')
        ranks, counts = orders([dense[:10], tuned[:10], zero[:10]], crossed)
        yield dict(domain=row['domain'],qid=row['qid'],panel=dataset,rankings=ranks,counts=counts)


def freeze(source, output, original=None):
    native_paths = ['paired-membership-20261127.tar.gz', 'temporal_conflict_disjoint_confirmation_20261126.tar.gz',
                    'near-adapter-reserve-20261126.tar.gz', 'locked-local-vote-reserve-242-20261126.tar.gz']
    paths = {d: source/f'boundary_replication_{d}_rankings_20261203.json.gz' for d in EXTERNAL}
    checksums = {p.name: file_sha(p) for p in [*paths.values(), *(source/name for name in native_paths)]}
    start = perf_counter()
    datasets = {'native': list(native_data(source, original is not None))}
    for coll, path in paths.items():
        datasets[coll] = list(external_data(path, coll, original is not None))
    frozen = dict(datasets=datasets,sources=checksums,cpu_replay_seconds=perf_counter()-start)
    if original is not None:
        original_frozen = load(original)
        if checksums != original_frozen['sources']:
            raise ValueError('The follow-up must use the same votes as the original comparison')
        for name, rows in datasets.items():
            for row, prior in zip(rows, original_frozen['datasets'][name], strict=True):
                if key(row)!=key(prior) or row['counts']!=prior['counts'] or any(row['rankings'][a]!=prior['rankings'][a] for a in ARMS):
                    raise ValueError(f'The original rankings changed for {key(row)}')
                r = row['rankings']
                if (set(r['rrf_membership_centered_order']) != set(r['rrf60']) or
                        set(r['centered_membership_rrf_order']) != set(r['centered'])):
                    raise ValueError('Crossing rank order must preserve its assigned membership')
        frozen['original_prediction_sha256'] = file_sha(original)
    save(output, frozen)


def macro(rows, name):
    domains = sorted({r['domain'] for r in rows})
    return mean(mean(r['scores'][name] for r in rows if r['domain']==d) for d in domains)


def evaluate(rows, judgment, crossed):
    outcomes, clusters = [], []
    for row in rows:
        d, q = key(row)
        positive = judgment[d,q]
        scores = {a: ndcg_at_k(r,positive) for a,r in row['rankings'].items()}
        before = row['rankings']['rrf60']
        counts = row['counts']
        changes = {}
        for arm, after in row['rankings'].items():
            old, new = set(before), set(after)
            lost, gained = old-new, new-old
            cross = {doc for doc in gained if any(counts[doc] < counts[removed] for removed in lost)}
            changes[arm] = movements(before, after, positive) | {
                'lower_vote_entries': len(cross), 'lower_vote_positive_entries': len(cross&positive),
                'total_entries': len(gained), 'total_removals': len(lost),
                'questions_changed': int(before!=after), 'count_inversions': sum(counts[x]<counts[y] for i,x in enumerate(after) for y in after[i+1:]),
            }
            reconstructed = fsum(changes[arm][f'{m}_ndcg'] for m in ('admission','departure','retained'))
            if abs(reconstructed - (scores[arm]-scores['rrf60'])) > 1e-12:
                raise ValueError(f'Rank attribution does not sum for {d}/{q}, {arm}')
        outcomes.append(dict(domain=d,qid=q,panel=row['panel'],scores=scores,changes=changes))
        clusters.append(dict(corpus_sha256=d,positive_ids=['family:'+q.rsplit('_',1)[0],*('doc:'+x for x in sorted(positive))]))
    domains = sorted({r['domain'] for r in outcomes})
    groups = [np.array([i for i,r in enumerate(outcomes) if r['domain']==d]) for d in domains]
    arms = tuple(outcomes[0]['scores'])
    contrasts = (*CONTRASTS, *CROSSED_CONTRASTS) if crossed else CONTRASTS
    values = np.array([[r['scores'][a]-r['scores'][b] for a,b in contrasts] for r in outcomes])
    names = [f'{a}_vs_{b}' for a,b in contrasts]
    if crossed:
        order_effects = values[:, len(CONTRASTS):len(CONTRASTS)+2]
        names.append('membership_by_order_interaction')
        values = np.column_stack((values, order_effects[:, 1]-order_effects[:, 0]))
    effects = {arm: {name: mean(mean(outcomes[i]['changes'][arm][name] for i in g) for g in groups)
                     if name.endswith('_ndcg') else sum(r['changes'][arm][name] for r in outcomes)
                     for name in outcomes[0]['changes'][arm]} for arm in arms}
    panels = {p: [r for r in outcomes if r['panel']==p] for p in sorted({r['panel'] for r in outcomes})}
    return dict(queries=len(outcomes),domains=domains,scores={a:macro(outcomes,a) for a in arms},
                by_panel={p:{a:macro(records,a) for a in arms} for p,records in panels.items()},
                paired=paired_intervals(clusters,groups,values,domains,names), effects=effects,rows=outcomes)


def score(source, data, predictions, output):
    frozen = load(predictions)
    if any(file_sha(source/n)!=sha for n,sha in frozen['sources'].items()):
        raise ValueError('A frozen source ranking changed')
    start = perf_counter()
    results, label_hashes = {}, {}
    for col, rows in frozen['datasets'].items():
        if col == 'native':
            paths = {r['domain']:data/r['domain']/'qrels_train.txt' for r in rows}
            bank = {d:load_qrels(p) for d,p in paths.items()}
            labels = {key(r):bank[r['domain']][r['qid']] for r in rows}
            label_hashes[col] = {d:file_sha(p) for d,p in paths.items()}
        else:
            path = source/f'{col}_external_head_transfer_results_20261211.json.gz'
            prior = load(path)
            if prior['dataset'] != col:
                raise ValueError('Incorrect independent annotation dataset')
            labels = {key(r):set(r['positive_ids']) for r in prior['rows']}
            label_hashes[col] = {path.name:file_sha(path)}
        if labels.keys() != {key(r) for r in rows}:
            raise ValueError(f'Judgment and prediction identities differ for {col}')
        results[col] = evaluate(rows, labels, 'original_prediction_sha256' in frozen)
    native = results['native']['paired']['estimates']['centered_vs_rrf60']
    transfer = any(r['scores']['centered']>max(r['scores']['rrf2'],r['scores']['borda']) for k,r in results.items() if k!='native')
    advance = native['point']>=.010 and native['shared_support_ci95'][0]>0 and transfer
    save(output, dict(datasets=results,advance=advance,cpu_grade_seconds=perf_counter()-start,
                      model_calls=0,prompt_tokens=0,gpu_seconds=0,api_cost=0,labels=label_hashes,
                      prediction_sha256=file_sha(predictions)))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('freeze','score'))
    for name in ('archive-dir','output'):
        cli.add_argument(f'--{name}',type=Path,required=True)
    cli.add_argument('--data-root',type=Path)
    cli.add_argument('--predictions',type=Path)
    cli.add_argument('--original',type=Path,help='Freeze the post-hoc membership-by-order crossing against these predictions')
    args=cli.parse_args()
    if args.output.exists():
        cli.error('Use a fresh output path')
    if args.stage=='freeze':
        freeze(args.archive_dir,args.output,args.original)
    else:
        if args.data_root is None or args.predictions is None:
            cli.error('Scoring needs DATA_ROOT and the frozen predictions')
        score(args.archive_dir,args.data_root,args.predictions,args.output)


if __name__=='__main__':
    main()
