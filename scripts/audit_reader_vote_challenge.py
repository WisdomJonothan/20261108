"""Evaluate one protected final-slot challenge from counterfactual reader votes."""

import argparse
from collections import Counter, defaultdict
from math import isclose
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np

from analyze_bright_boundary_transfer import paired_intervals
from audit_matched_reader_exposure import compare, indexed
from conditional_residual_retrieval import file_sha, load, save
from eval_evidence_reasoner import shared_prefix_scale
from ir_metrics import ndcg_at_k
from official.scorer import load_qrels
from replay_incumbent_evidence import key


MODELS = {'small': '4b', 'large': '8b'}
RULES = ('source', 'mean', 'unanimity')


def candidates(row, reference):
    ranks, _, _ = compare(row, reference)
    base = ranks['final']['mixed']
    docs = row['docs']
    offers = []
    other = {'small': 'large', 'large': 'small'}
    grades = {}
    for arm, model in MODELS.items():
        scores = [row['measures'][doc][model]['direct'] for doc in docs]
        grades[arm] = dict(zip(docs, shared_prefix_scale(scores).tolist(), strict=True))
    if base[-1] not in docs:
        raise ValueError(f'The fixed tenth document was not graded for {key(row)}')
    for arm in MODELS:
        for doc in ranks['final'][arm]:
            if doc in base or doc not in ranks['ballots'][arm] or doc in ranks['ballots'][other[arm]]:
                continue
            margins = {name: bank[doc] - bank[base[-1]] for name, bank in grades.items()}
            offers.append(dict(doc=doc, source=arm, margins=margins, priorities={
                'source': margins[arm], 'mean': mean(margins.values()), 'unanimity': min(margins.values()),
            }))
    by_doc = {offer['doc']: offer for offer in offers}
    if len(by_doc) != len(offers):
        raise ValueError('Exclusive sources must nominate distinct candidates')
    offers = [by_doc[doc] for doc in docs if doc in by_doc]
    selections = {}
    for rule in RULES:
        best = max(offers, key=lambda offer: offer['priorities'][rule], default=None)
        selections[rule] = best['doc'] if best is not None and best['priorities'][rule] > 0 else None
    return dict(domain=row['domain'], qid=row['qid'], base=base, offers=offers, selections=selections)


def freeze(args):
    start = perf_counter()
    matched, reference = load(args.matched), load(args.reference)
    digest = file_sha(args.reference)
    if matched['sources'].get(args.reference.name) != digest:
        raise ValueError('Wrong 4B reference archive')
    baseline = indexed(reference['rows'])
    cohort = indexed(matched['rows'])
    if len(cohort) != 109 or cohort.keys() != baseline.keys():
        raise ValueError('Expected the locked 109-question matched comparison')
    rows = [candidates(row, baseline[q]) for q, row in cohort.items()]
    save(args.output, dict(rows=rows, sources={args.matched.name: file_sha(args.matched), args.reference.name: digest},
                           replay_cpu_seconds=perf_counter()-start))
    print('Topics with offers:', sum(bool(row['offers']) for row in rows))
    print('Edits:', {rule: sum(row['selections'][rule] is not None for row in rows) for rule in RULES})


def evaluate(row, positive):
    base, offers = row['base'], row['offers']
    score = ndcg_at_k(base, positive)

    def replace(doc, rank):
        return ndcg_at_k([*base[:rank], doc, *base[rank+1:]], positive)

    def ceiling(candidates, ranks):
        return max([score, *(replace(offer['doc'], rank) for offer in candidates for rank in ranks)])

    scores = {'mixed': score}
    edits = {}
    for rule, doc in row['selections'].items():
        if doc is None:
            scores[rule] = score
            edits[rule] = 'abstain'
        else:
            scores[rule] = replace(doc, 9)
            outcome = int(doc in positive) - int(base[-1] in positive)
            edits[rule] = {1: 'improved', 0: 'tied', -1: 'worse'}[outcome]
            if isclose(scores[rule], score, abs_tol=1e-13) != (outcome == 0):
                raise ValueError('A rank-ten replacement must depend on membership alone')
    scores['oracle_ten'] = ceiling(offers, (9,))
    scores['oracle_tail'] = ceiling(offers, (7, 8, 9))
    scores.update({arm+'_oracle_ten': ceiling([o for o in offers if o['source'] == arm], (9,)) for arm in MODELS})
    return dict(domain=row['domain'], qid=row['qid'], scores=scores, edits=edits,
                counts={arm: dict(offers=sum(o['source']==arm for o in offers),
                                  positives=sum(o['source']==arm and o['doc'] in positive for o in offers)) for arm in MODELS},
                incumbent_positive=base[-1] in positive)


def score(args):
    start = perf_counter()
    frozen = load(args.predictions)
    domains = sorted({r['domain'] for r in frozen['rows']})
    paths = {d: args.data_root/d/'qrels_train.txt' for d in domains}
    labels = {d: load_qrels(path) for d, path in paths.items()}
    groups, blocks, rows = defaultdict(list), [], []
    for row in frozen['rows']:
        d, q = key(row)
        positive = labels[d][q]
        groups[d].append(len(rows))
        blocks.append(dict(corpus_sha256=d, positive_ids=['family:'+q.rsplit('_',1)[0],
                                                         *('doc:'+doc for doc in sorted(positive))]))
        rows.append(evaluate(row, positive))
    scores = {arm: mean(mean(rows[i]['scores'][arm] for i in groups[d]) for d in domains)
              for arm in rows[0]['scores']}
    comparisons = [(rule, 'mixed') for rule in RULES] + [('unanimity', 'source'), ('unanimity', 'mean')]
    deltas = np.asarray([[r['scores'][a]-r['scores'][b] for a,b in comparisons] for r in rows])
    intervals = paired_intervals(blocks, [np.asarray(groups[d]) for d in domains], deltas, domains,
                                 [f'{a}_vs_{b}' for a,b in comparisons])
    selected = {rule: dict(Counter(row['edits'][rule] for row in rows)) for rule in RULES}
    counts = {arm: {field: sum(row['counts'][arm][field] for row in rows) for field in ('offers', 'positives')} for arm in MODELS}
    effect = intervals['estimates']['unanimity_vs_mixed']
    advance = (effect['point']>=.005 and effect['shared_support_ci95'][0]>0
               and scores['unanimity']>max(scores['source'], scores['mean']))
    save(args.output, dict(rows=rows, scores=scores, intervals=intervals, selected=selected, counts=counts,
                           advance=advance, prediction_sha256=file_sha(args.predictions),
                           label_sha256={d:file_sha(path) for d,path in paths.items()},
                           score_cpu_seconds=perf_counter()-start, model_calls=0, prompt_tokens=0, gpu_seconds=0, paid_api_calls=0))
    print(scores, selected, counts, effect, flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    modes = cli.add_subparsers(dest='mode', required=True)
    for mode, flags in (('freeze', ('matched', 'reference')), ('score', ('predictions', 'data-root'))):
        options = modes.add_parser(mode)
        for flag in (*flags, 'output'):
            options.add_argument('--'+flag, required=True, type=Path)
    args = cli.parse_args()
    if args.output.exists():
        cli.error('Use a fresh output path')
    (freeze if args.mode == 'freeze' else score)(args)


if __name__ == '__main__':
    main()
