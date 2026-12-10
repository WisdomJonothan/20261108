"""Compare direct final-list promotions to the same reachable consensus edits."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil

from analyze_bright_boundary_transfer import paired_intervals
from audit_consensus_promotion import SCOPES, features, fit_domain, policies, position, promote, proposals
from compare_anchor_reference import load as load_json
from conditional_residual_retrieval import file_sha, load, save
from official.scorer import load_qrels, ndcg_at_k
from replay_anchor_fallback import discounted_changes
from replay_consensus_head import head
from replay_dependent_evidence_votes import contribution
from replay_evidence_ranking_consensus import reciprocal
from replay_incumbent_evidence import PANELS, key, macro, read_parts
from replay_marginal_fusion_weights import FAMILIES, prepare


REFERENCE = 'evidence_consensus_head_holdout_20261126.json'
VOTE_ARCHIVE = 'evidence_ranking_consensus_20261126.tar.gz'
GRADE_ARCHIVE = 'evidence_reasoner_holdout_scores_20261125.tar.gz'
PRIMARY = (('direct_full', 'current'), ('direct_full', 'matched_full'),
           ('direct_full', 'direct_pair'), ('matched_full', 'coupled_full'))


def holdout_records(directory):
    archived, = read_parts(directory/VOTE_ARCHIVE, 'evidence-consensus-extension-holdout')
    grades = {key(row): row['observations'] for part in read_parts(directory/GRADE_ARCHIVE, r'scores-only-evidence-reasoner-held-p\d')
              for row in part['per_query']}
    final = {key(row): row['rankings']['verified_0.5'] for row in load_json(directory/REFERENCE)['per_query']}
    if len(final) != 186 or final.keys() != grades.keys() or final.keys() != {key(r) for r in archived['per_query']}:
        raise ValueError('The 186 original holdout records must align across their three archives')
    result = []
    for row in archived['per_query']:
        q = key(row)
        source = row['rankings']
        lists = [source[arm] for family in FAMILIES for arm in family]
        if head(reciprocal(lists, 60), source['pointwise'], grades[q], True, .5) != final[q]:
            raise ValueError(f'Four votes fail to reproduce the fixed 186-question comparator for {q}')
        result.append(dict(domain=q[0], qid=q[1], panel='archived-186', current=final[q], pointwise=source['pointwise'],
                           proof=grades[q], votes=[tuple(contribution(source[arm]) for arm in family) for family in FAMILIES]))
    return result


def action_sets(row):
    same = proposals(row, {'coupled': SCOPES['coupled']})
    reachable = dict.fromkeys((doc, position(output, doc)) for doc, _, output in same['coupled'])
    original = row['current']
    matched = [(doc, rank, promote(original, doc, rank)) for doc, rank in reachable]
    return dict(coupled=same['coupled'], matched=matched, direct=same['final'],
                protect_head=[action for action in same['final'] if action[1] > 0])


def freeze(training, transfer, labels, previous):
    fit_inputs = [(row, *features(row)) for row in training]
    prediction_inputs = [*fit_inputs, *((row, *features(row)) for row in transfer)]
    prior = {key(row): row for row in previous}
    predictions, fits = [], {}
    prediction_seconds = 0.
    for holdout in sorted(labels):
        model, fits[holdout] = fit_domain(fit_inputs, labels, holdout)
        started = perf_counter()
        for row, docs, x in prediction_inputs:
            if row['domain'] != holdout:
                continue
            probs = dict(zip(docs, model.predict_proba(x)[:, 1], strict=True))
            orders, choices = {'current': row['current']}, {}
            for scope, actions in action_sets(row).items():
                for objective, (gain, output, action) in policies(row['current'], actions, probs).items():
                    arm = f'{scope}_{objective}'
                    orders[arm] = output
                    choices[arm] = dict(predicted_gain=gain, action=action)
            if key(row) in prior and any(orders[arm] != prior[key(row)]['rankings'][arm] or
                                          choices[arm] != prior[key(row)]['choices'][arm]
                                          for arm in ('coupled_pair', 'coupled_full')):
                raise ValueError(f'The matched baseline changed for {key(row)}')
            predictions.append({k: row[k] for k in ('domain', 'qid', 'panel')} | dict(rankings=orders, choices=choices))
        prediction_seconds += perf_counter()-started
    if len(predictions) != len(prediction_inputs):
        raise ValueError('An evaluation domain does not have an out-of-domain model')
    memory = psutil.Process().memory_info()
    return dict(rows=predictions, fits=fits, inference_seconds=prediction_seconds,
                rss_bytes=memory.rss, peak_working_set_bytes=getattr(memory, 'peak_wset', None),
                neural_calls=0, new_model_tokens=0, gpu_seconds=0, api_cost=0)


def aggregate(rows, labels):
    domains = sorted({r['domain'] for r in rows})
    groups = [np.array([i for i, r in enumerate(rows) if r['domain'] == d]) for d in domains]
    shared = [dict(corpus_sha256=d, positive_ids=['family:'+q.rsplit('_', 1)[0],
                                                 *('doc:'+doc for doc in sorted(labels[d][q]))]) for d, q in map(key, rows)]
    names = [f'{after}_vs_{before}' for after, before in PRIMARY]
    values = np.array([[r['scores'][after]-r['scores'][before] for after, before in PRIMARY] for r in rows])
    parts = {term: float(np.mean([np.mean([rows[i]['effects'][term] for i in group]) for group in groups]))
             for term in ('added_documents', 'removed_documents', 'retained_documents')}
    buckets = defaultdict(list)
    for r in rows:
        buckets[r['choice_group']].append(r)
    counts = Counter(r['domain'] for r in rows)
    accounting = {name: dict(queries=len(group), contribution=sum(
        (r['scores']['direct_full']-r['scores']['matched_full'])/counts[r['domain']]/len(domains) for r in group))
        for name, group in buckets.items()}
    overall = macro(rows, 'direct_full') - macro(rows, 'matched_full')
    if abs(sum(v['contribution'] for v in accounting.values()) - overall) > 1e-12:
        raise ValueError('Choice-group contributions must sum to the domain-macro contrast')
    rank_one = {arm: sum(r['selected_ranks'][arm] == 1 for r in rows) for arm in ('direct_full', 'matched_full')}
    return dict(queries=len(rows), domains=domains, attribution=parts, choice_accounting=accounting, rank_one=rank_one,
                scores={arm: macro(rows, arm) for arm in rows[0]['scores']},
                contrasts=paired_intervals(shared, groups, values, domains, names))


def choice_group(direct, matched):
    if direct is None and matched is None:
        return 'both_abstain'
    if direct is None or matched is None:
        return 'direct_only' if matched is None else 'matched_only'
    if direct[0] != matched[0]:
        return 'different_document'
    return 'different_rank' if direct[2] != matched[2] else 'same_document_and_rank'


def evaluate(training, transfer, frozen, labels):
    source = {key(r): r for r in [*training, *transfer]}
    if len(source) != len(frozen) or source.keys() != {key(r) for r in frozen}:
        raise ValueError('Unexpected or repeated evaluation IDs')
    results = []
    for row in frozen:
        d, q = key(row)
        gold = labels[d][q]
        if not gold or row['rankings']['current'] != source[d, q]['current']:
            raise ValueError(f'Invalid training qrels or current ranking for {d}/{q}')
        orders = row['rankings']
        outcomes = {arm: ndcg_at_k(order, gold) for arm, order in orders.items()}
        effects = discounted_changes(orders['current'], orders['direct_full'], gold)
        chosen = {arm: row['choices'][arm]['action'] for arm in ('direct_full', 'matched_full')}
        selected_ranks = {arm: None if action is None else action[2]+1 for arm, action in chosen.items()}
        results.append({k: row[k] for k in ('domain', 'qid', 'panel')} |
                       dict(scores=outcomes, effects=effects, selected_ranks=selected_ranks,
                            choice_group=choice_group(chosen['direct_full'], chosen['matched_full'])))
    panels = {p: [r for r in results if r['panel'] == p] for p in sorted({r['panel'] for r in results})}
    main = [row for row in results if row['panel'] != 'archived-186']
    summary = {'previous_506': aggregate(main, labels), 'archived_186': aggregate(panels['archived-186'], labels)}
    estimates = [s['contrasts']['estimates'] for s in summary.values()]
    scores = {p: {arm: macro(group, arm) for arm in group[0]['scores']} for p, group in panels.items()}
    advance = (all(s['direct_full'] > s['current'] for p, s in scores.items() if p != 'archived-186')
               and all(e['direct_full_vs_matched_full']['point'] > 0 for e in estimates)
               and estimates[1]['direct_full_vs_current']['shared_support_ci95'][0] > 0.)
    return dict(summary=summary, panels=scores, advance=advance, rows=results)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--step', choices=('predict', 'evaluate'), required=True)
    for name in ('archive-dir', 'data-root', 'prior', 'predictions'):
        cli.add_argument(f'--{name}', type=Path, required=True)
    cli.add_argument('--output', type=Path)
    args = cli.parse_args()
    destination = args.predictions if args.step == 'predict' else args.output
    if destination is None or destination.exists():
        cli.error('Use a fresh output path')
    started = perf_counter()
    training, transfer = prepare(args.archive_dir), holdout_records(args.archive_dir)
    if {key(r) for r in training} & {key(r) for r in transfer} or any(len(r['proof']) != 14 for r in (*training, *transfer)):
        raise ValueError('Require disjoint questions and the same 14-document grading budget')
    sources = ('paired-membership-20261127.tar.gz', *(f'{release}.tar.gz' for _, release, _ in PANELS),
               REFERENCE, VOTE_ARCHIVE, GRADE_ARCHIVE)
    hashes = {name: file_sha(args.archive_dir/name) for name in sources}
    labels_by_domain = {d: args.data_root/d/'qrels_train.txt' for d in {r['domain'] for r in training}}
    label_hashes = {d: file_sha(p) for d, p in sorted(labels_by_domain.items())}
    labels = {d: load_qrels(p) for d, p in labels_by_domain.items()}
    lineage = dict(archives_sha256=hashes, labels_sha256=label_hashes, prior_sha256=file_sha(args.prior))
    if args.step == 'predict':
        result = freeze(training, transfer, labels, load(args.prior)['rows'])
        result.update(lineage=lineage, seconds=perf_counter()-started)
    else:
        frozen = load(args.predictions)
        if frozen['lineage'] != lineage:
            raise ValueError('Inputs changed after predictions were frozen')
        result = evaluate(training, transfer, frozen['rows'], labels)
        result.update(predictions_sha256=file_sha(args.predictions), seconds=perf_counter()-started)
        print({k: {a: round(v, 6) for a, v in s['scores'].items()} for k, s in result['summary'].items()}, flush=True)
        print('Advance:', result['advance'], flush=True)
    save(destination, result)


if __name__ == '__main__':
    main()
