"""Replay the fixed native context and dense rankings with trec_eval semantics."""
import argparse
import json
from pathlib import Path
from statistics import mean

import pytrec_eval

from conditional_residual_retrieval import DOMAINS, file_sha, load
from grade_contextual_evidence import FROZEN as CONTEXT, LOCK
from score_query_fusion_ce import digest
from search_two_sided_dense import FROZEN as DENSE, PUBLIC


def verify(study, data):
    dense = study == 'two_sided_dense'
    scores_path = PUBLIC / f'{study}_results_20261203.json.gz'
    scores = load(scores_path)
    preds = load(DENSE if dense else CONTEXT)
    assert digest(preds['rows']) == preds['sha256']
    assert scores['predictions' if dense else 'scored_sha256'] == preds['sha256']
    fields = ('ndcg_cut_10', 'recall_100') if dense else ('ndcg_cut_10',)
    requested = {'ndcg_cut.10', 'recall.100'} if dense else {'ndcg_cut.10'}
    predictions = {(r['domain'], r['qid']): r['ranks'] for r in preds['rows']}
    if dense:
        replay = load(PUBLIC / 'two_sided_dense_host_replay_20261203.json.gz')
        assert replay['primary_sha256'] == preds['sha256']
        changes = {(r['domain'], r['qid']): r['ranks'] for r in replay['rows_with_changes']}
    else:
        held = load(LOCK)
        assert digest(held['rows']) == held['sha256']
        for r in held['rows']:
            predictions[r['domain'], r['qid']]['baseline'] = r['original']
        changes = {}
    arms = sorted(next(iter(predictions.values())))
    checked = 0
    max_error = 0.
    per_domain = {}
    replay_domain = {}
    for domain in DOMAINS:
        rows = [r for r in scores['rows'] if r['domain'] == domain]
        qrels = {r['qid']: {} for r in rows}
        for line in (data/domain/'qrels_train.txt').read_text(encoding='utf8').splitlines():
            q, _, doc, rel = line.split()
            if q in qrels:
                assert int(rel) in (0, 1)
                qrels[q][doc] = int(rel)
        assert all(any(judgments.values()) for judgments in qrels.values())
        evaluator = pytrec_eval.RelevanceEvaluator(qrels, requested)
        per_domain[domain], replay_domain[domain] = {}, {}
        for arm in arms:
            primary, replayed = {}, {}
            for r in rows:
                q = r['qid']
                rank = predictions[domain, q][arm]
                alt = changes.get((domain, q), {}).get(arm, rank)
                primary[q] = {doc: -float(i) for i, doc in enumerate(rank)}
                replayed[q] = {doc: -float(i) for i, doc in enumerate(alt)}
            actual = evaluator.evaluate(primary)
            assert actual.keys() == qrels.keys()
            for r in rows:
                expected = r['scores'][arm] if dense else [r['metrics'][arm]]
                errors = [abs(actual[r['qid']][f] - x) for f, x in zip(fields, expected, strict=True)]
                max_error = max(max_error, *errors)
                checked += len(errors)
            per_domain[domain][arm] = {f: mean(row[f] for row in actual.values()) for f in fields}
            if dense:
                other = actual if primary == replayed else evaluator.evaluate(replayed)
                replay_domain[domain][arm] = {f: mean(row[f] for row in other.values()) for f in fields}
    assert max_error < 1e-12
    def aggregate(domains):
        return {arm: {f: mean(d[arm][f] for d in domains.values()) for f in fields} for arm in arms}
    macro = aggregate(per_domain)
    for arm in arms:
        expected = [scores['macro'][arm][m] for m in ('ndcg10','recall100')] if dense else [scores['macro'][arm]]
        assert all(abs(macro[arm][f]-x) < 1e-12 for f, x in zip(fields, expected, strict=True))
    result = dict(study=study, source_sha256=file_sha(scores_path), checked_query_metrics=checked,
                  maximum_absolute_error=max_error, equal_domain_macro=macro)
    if dense:
        result['windows_replay_macro'] = aggregate(replay_domain)
        result['windows_row_sha256'] = replay['replay_sha256']
    path = PUBLIC/f'{study}_independent_scores_20261203.json'
    path.write_text(json.dumps(result, indent=2)+'\n', encoding='utf8')
    print(study, checked, 'query metrics, maximum discrepancy', max_error)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('study', choices=('two_sided_dense', 'native_context_order'))
    cli.add_argument('--data', type=Path, default=Path('D:/RETECO/data/track1_tempo'))
    args = cli.parse_args()
    verify(args.study, args.data)
