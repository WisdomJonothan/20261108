"""Compare four fixed-budget evidence offers from two frozen ranking streams."""

import argparse
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np

from analyze_bright_boundary_transfer import paired_intervals
from audit_consensus_promotion import promote
from audit_promotion_landing import EXTERNAL, external_labels, key, native_labels
from conditional_residual_retrieval import file_sha, load, save
from ir_metrics import ndcg_at_k
from replay_incumbent_evidence import PANELS, read_parts
from replay_marginal_fusion_weights import prepare


NATIVE = ('reserve-109', 'reserve-242')
SELECTORS = ('mean', 'rrf', 'split', 'disagreement')
MEASURES = ('hit', 'positives', 'protected_gain', 'tail_gain')


def two_from_menus(rank, remaining, use_disagreement):
    indices = range(len(remaining))
    menus = [sorted(indices, key=lambda i: rank[i][side])[:4] for side in (0, 1)]

    def priority(pair):
        first, second = pair
        own = rank[first][0] + rank[second][1]
        other = rank[first][1] + rank[second][0]
        return ((own-other) if use_disagreement else own, own, first, second)

    first, second = min((pair for pair in product(*menus) if pair[0] != pair[1]), key=priority)
    return [remaining[first], remaining[second]]


def select(row, scope, ranked, base, graded, native):
    positions = [{doc: i for i, doc in enumerate(order, 1)} for order in ranked]
    if any(set(scope) != p.keys() or len(scope) != len(p) for p in positions):
        raise ValueError(f'Ranking candidates differ for {key(row)}')
    if not set(base).union(graded) <= set(scope) or len(base) != 10:
        raise ValueError(f'Archived ballots do not cover all protected documents for {key(row)}')
    ids = {doc: i for i, doc in enumerate(scope)}
    ranks = {doc: tuple(p[doc] for p in positions) for doc in scope}
    legal = [doc for doc in scope if doc not in base and doc not in graded]
    if len(legal) < 6:
        raise ValueError(f'Insufficient distinct ungraded documents for {key(row)}')
    mean = sorted(legal, key=lambda d: (sum(ranks[d]), ids[d]))
    shared, rest = mean[:2], mean[2:]
    sorted_rrf = sorted(rest, key=lambda d: (-sum(1/(60+r) for r in ranks[d]), ids[d]))
    rank = [ranks[d] for d in rest]
    offers = {'mean': mean[:4], 'rrf': shared+sorted_rrf[:2],
              'split': shared+two_from_menus(rank, rest, False),
              'disagreement': shared+two_from_menus(rank, rest, True)}
    fixed = {}
    if native:
        incumbent = ranks[base[7]]
        for name, docs in offers.items():
            margin = {doc: min(incumbent[i]-ranks[doc][i] for i in (0, 1)) for doc in docs}
            candidate = max(docs, key=margin.__getitem__)
            fixed[name] = ([*base[:7], candidate, *base[8:]] if margin[candidate] > 0 else base)
    if any(len(set(docs)) != 4 for docs in offers.values()):
        raise ValueError(f'Duplicate evidence offers for {key(row)}')
    return dict(domain=row['domain'], qid=row['qid'], current=base, offers=offers, fixed=fixed,
                legal_count=len(legal), source_rank={d: ranks[d] for d in set().union(*offers.values())})


def old_ballot(archive_path, pattern, revision):
    scores = {}
    for record in read_parts(archive_path, pattern):
        if record['model_revision'] != revision:
            raise ValueError('Use the pointwise archive from the frozen checkpoint')
        for row in record['per_query']:
            if key(row) in scores or len(row['scores']) != 60:
                raise ValueError('Every reserve needs exactly one full score vector')
            scores[key(row)] = row['scores']
    return scores


def freeze(root, output):
    started = perf_counter()
    native = prepare(root)
    panels, sources = {}, {'paired-membership-20261127.tar.gz': file_sha(root/'paired-membership-20261127.tar.gz')}
    for name, release, _ in PANELS:
        if name not in NATIVE:
            continue
        path = root / f'{release}.tar.gz'
        first = old_ballot(path, r'old-pointwise(?:-p\d)?', '77d193c791ed757ca307ee72715aa132723da912')
        second = old_ballot(path, r'old-junior', '0101299a7937a016848d8d55b092f6e31cfa312d')
        manifest, = read_parts(path, 'wide60')
        originals = {key(row): row for row in native if row['panel'] == name}
        if set(originals) != first.keys() or first.keys() != second.keys() or first.keys() != {key(r) for r in manifest['queries']}:
            raise ValueError(f'Expected exactly the reserve populations for {name}')
        selected = []
        for row in manifest['queries']:
            q, scope = key(row), row['docs']
            if set(scope) != first[q].keys() or first[q].keys() != second[q].keys():
                raise ValueError(f'Old pointwise scores differ from archive scope for {q}')
            orders = [sorted(scope, key=lambda d: -scores[q][d]) for scores in (first, second)]
            selected.append(select(row, scope, orders, originals[q]['current'], originals[q]['proof'], True))
        panels[name], sources[path.name] = selected, file_sha(path)
    if [len(panels[n]) for n in NATIVE] != [109, 242]:
        raise ValueError('Unexpected reserve population')
    for name in EXTERNAL:
        path = root / f'boundary_replication_{name}_rankings_20261203.json.gz'
        panels[name] = [select(row, ranks['tuned'], (ranks['tuned'], ranks['zero']), ranks['tuned'][:10], (), False)
                        for row in load(path)['rows'] for ranks in [row['ranks']]]
        sources[path.name] = file_sha(path)
    save(output, dict(panels=panels, sources=sources, cpu_seconds=perf_counter()-started))


def verify_sources(root, frozen):
    if any(file_sha(root/name) != digest for name, digest in frozen['sources'].items()):
        raise ValueError('Input archives changed after freezing offers')


def results(rows, labels, is_native, corpus_hash=None):
    started = perf_counter()
    domains = sorted({row['domain'] for row in rows})
    indices = [np.array([i for i, row in enumerate(rows) if row['domain'] == d]) for d in domains]
    report, cluster = [], []
    for row in rows:
        d, q = key(row)
        gold, base = labels[d, q], row['current']
        current = ndcg_at_k(base, gold)
        outcomes = {}
        for arm, offers in row['offers'].items():
            positives = [doc for doc in offers if doc in gold]
            scores = [ndcg_at_k(promote(base, positives[0], slot), gold)-current if positives else 0. for slot in (1, 7)]
            outcomes[arm] = dict(hit=int(bool(positives)), positives=len(positives), protected_gain=max(0.,scores[0]),
                                 tail_gain=max(0.,scores[1]))
            if is_native:
                fixed = row['fixed'][arm]
                outcomes[arm] |= {'fixed': ndcg_at_k(fixed,gold)-current, 'edited': int(base != fixed)}
        measures = (*MEASURES, 'fixed') if is_native else MEASURES
        report.append(dict(domain=d,qid=q,baseline=current,metrics=outcomes,
                           offers_differ=row['offers']['mean'] != row['offers']['disagreement']))
        cluster.append(dict(corpus_sha256=d if is_native else corpus_hash,
                            positive_ids=(['family:'+q.rsplit('_',1)[0], *('doc:'+v for v in sorted(gold))]
                                          if is_native else sorted(gold))))

    def macro(values):
        return np.asarray([np.mean([values[i] for i in g]) for g in indices]).mean().item()

    summary = {arm: {m: macro([r['metrics'][arm][m] for r in report]) for m in measures} for arm in SELECTORS}
    contrast = [(a,b,m) for a,b in [('disagreement','mean'),('disagreement','split'),('split','mean')] for m in measures]
    values = np.array([[r['metrics'][a][m]-r['metrics'][b][m] for a,b,m in contrast] for r in report])
    paired = paired_intervals(cluster, indices, values, domains, [f'{a}_vs_{b}_{m}' for a,b,m in contrast])
    baseline = macro([r['baseline'] for r in report])
    actual = {}
    if is_native:
        actual = {arm: dict(ndcg=baseline+summary[arm]['fixed'], edits=sum(r['metrics'][arm]['edited'] for r in report))
                  for arm in SELECTORS}
    return dict(questions=len(rows), baseline=baseline, metrics=summary, paired=paired, actual=actual,
                changed_offers=sum(r['offers_differ'] for r in report), cpu_seconds=perf_counter()-started, rows=report)


def evaluate(args):
    path = args.predictions
    frozen = load(path)
    verify_sources(args.archive_dir, frozen)
    scopes, reports, label_hashes = frozen['panels'], {}, {}
    native = [row for name in NATIVE for row in scopes[name]]
    labels, _, hashes = native_labels(args.data_root,args.archive_dir,[r['domain'] for r in native])
    for name in NATIVE:
        reports[name] = results(scopes[name],labels,True)
    reports['reteco_351'] = results(native,labels,True)
    label_hashes.update(hashes)
    for name in EXTERNAL:
        labels, released, sources = external_labels(args.archive_dir,name)
        reports[name] = results(scopes[name],labels,False,released['rows'][0]['corpus_sha256'])
        label_hashes.update(sources)
    effect = 'disagreement_vs_mean_hit'
    comparisons = {name: report['paired']['estimates'][effect] for name, report in reports.items()}
    advance = (all(comparisons[name]['point'] >= .04 for name in NATIVE)
               and comparisons['reteco_351']['shared_support_ci95'][0] > 0)
    save(args.output, dict(panels=reports, label_sha256=label_hashes, frozen_sha256=file_sha(path), advance=advance,
                           new_model_calls=0, prompt_tokens=0, gpu_seconds=0, api_cost=0))
    for name, report in reports.items():
        print(name, report['metrics'], 'actual', report['actual'], flush=True)
    print('Advance:', advance, flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('freeze','score'))
    for name in ('archive-dir','output'):
        cli.add_argument(f'--{name}', type=Path, required=True)
    cli.add_argument('--predictions', type=Path)
    cli.add_argument('--data-root', type=Path)
    args = cli.parse_args()
    if args.output.exists() or args.stage == 'score' and not (args.data_root and args.predictions):
        cli.error('Use a fresh output path and supply the predictions and data root for scoring')
    if args.stage == 'freeze':
        freeze(args.archive_dir,args.output)
    else:
        evaluate(args)


if __name__ == '__main__':
    main()
