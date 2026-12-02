"""Grade all frozen native TRAIN-panel predictions; never read dev/test qrels."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from conditional_residual_retrieval import load, save
from score_query_fusion_ce import digest


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--work', type=Path, default=Path('D:/RETECO/experiments/strong-dense-backbone-20261202'))
    cli.add_argument('--data-root', type=Path, default=Path('D:/RETECO/data/track1_tempo'))
    cli.add_argument('--output', type=Path, required=True)
    a = cli.parse_args()
    public = Path(__file__).resolve().parents[1] / 'results/analysis'
    locked = load(a.work / 'queries.private.json.gz')
    assert digest(locked['rows']) == locked['sha256']
    old_packet = load(public / 'adapted_probe_bge_rankings_20261202.json.gz')
    assert digest(old_packet['rows']) == old_packet['sha256']
    old = {(r['domain'], r['qid']): r for r in old_packet['rows']}
    rows, retrievals, prediction_sha = [], {}, {}
    for domain in sorted(locked['source_corpora']):
        path = public / f'strong_dense_backbone_{domain}_rankings_20261202.json.gz'
        assert path.exists(), f'No partial grading: missing {domain}'
        packet = load(path)
        assert packet['no_gold_read'] and digest(packet['rows']) == packet['sha256']
        expected = [r['qid'] for r in locked['rows'] if r['domain'] == domain]
        assert [r['qid'] for r in packet['rows']] == expected
        retrieval = load(a.work / domain / 'retrieval.json.gz')
        assert digest(retrieval['rows']) == retrieval['sha256'] == packet['retrieval_sha256']
        for r, source in zip(packet['rows'], retrieval['rows'], strict=True):
            assert r['ranks']['old_original/fusion'] == old[domain, r['qid']]['ranks']['original/local'], 'Archived baseline replay changed'
            assert all(len(rank) == len(set(rank)) == 100 for rank in r['ranks'].values())
            retrievals[domain, r['qid']] = source
        rows.extend(packet['rows'])
        prediction_sha[domain] = packet['sha256']
    assert len(rows) == len(locked['rows']) == 433
    # Gold access starts only after complete prediction and baseline-replay checks.
    from check_head_release import label_bank
    from test_support_anchors import bootstrap
    from ir_metrics import ndcg_at_k
    gold = label_bank(rows, a.data_root, None, 'reteco')
    profile = {cap: json.loads((a.work / f'server/query-profile-{cap}.json').read_text(encoding='utf8'))
               for cap in (2048, 512)}
    token_same = {(r['domain'], r['qid']): left['token_ids_sha256'] == right['token_ids_sha256']
                  for r, left, right in zip(locked['rows'], profile[2048]['token_records'], profile[512]['token_records'], strict=True)}
    records = defaultdict(lambda: defaultdict(list))
    query_stats = []
    for r in rows:
        key = r['domain'], r['qid']
        relevant = gold[key]
        source = retrievals[key]
        metrics = {arm: ndcg_at_k(rank, relevant, 10) for arm, rank in r['ranks'].items()}
        metrics['primary_delta'] = metrics['2048/fusion'] - metrics['old_original/fusion']
        metrics['query_budget_delta'] = metrics['2048/fusion'] - metrics['512/fusion']
        metrics['old_pool_new_score_delta'] = metrics['2048/old_pool_fusion'] - metrics['old_original/fusion']
        metrics['candidate_change_fixed_reference_delta'] = metrics['2048/original_reference_fusion'] - metrics['2048/old_pool_fusion']
        metrics['new_pool_reference_change_delta'] = metrics['2048/fusion'] - metrics['2048/original_reference_fusion']
        metrics['candidate_effect_new_space_symmetric'] = .5 * (
            metrics['2048/original_reference_fusion'] - metrics['2048/old_pool_fusion']
            + metrics['2048/fusion'] - metrics['2048/old_pool_new_reference_fusion'])
        metrics['reference_effect_new_space_symmetric'] = .5 * (
            metrics['2048/old_pool_new_reference_fusion'] - metrics['2048/old_pool_fusion']
            + metrics['2048/fusion'] - metrics['2048/original_reference_fusion'])
        assert abs(metrics['candidate_effect_new_space_symmetric']+metrics['reference_effect_new_space_symmetric']
                   - (metrics['2048/fusion']-metrics['2048/old_pool_fusion'])) < 1e-12
        metrics['dense_score_effect_on_new_pool'] = metrics['2048/fusion'] - metrics['2048/old_score_fusion']
        for arm, pool in source['pools'].items():
            hits = [doc for doc in pool if doc in relevant]
            metrics[arm+'/recall100'] = len(hits) / len(relevant) if relevant else 0.
            metrics[arm+'/oracle_ndcg10'] = ndcg_at_k(hits, relevant, 10)
            metrics[arm+'/zero_positive_pool'] = float(not hits)
        panels = [r['cohort']]
        if r['domain'] != 'iota':
            panels.append(r['cohort']+'_no_iota')
        for panel in panels:
            for metric, value in metrics.items():
                records[panel][metric].append((r['domain'], r['qid'], value))
        stratum = 'identical_token_inputs' if token_same[key] else 'changed_token_inputs'
        records[r['cohort']+'/'+stratum]['query_budget_delta'].append((r['domain'], r['qid'], metrics['query_budget_delta']))
        query_stats.append(dict(domain=r['domain'], qid=r['qid'], cohort=r['cohort'], identical_budget_tokens=token_same[key], metrics=metrics))
    summaries = {panel: {metric: bootstrap(values) for metric, values in group.items()} for panel, group in records.items()}
    primary = [summaries[panel]['primary_delta'] for panel in ('242', '191')]
    eligible = (all(p['point'] > 0 and p['leave_one_domain_range'][0] > 0 for p in primary)
                and any(p['point'] >= .01 for p in primary)
                and any(p['ci95'][0] > 0 for p in primary))
    save(a.output, dict(panels=summaries, primary_advancement_gate=eligible,
        prediction_sha256=prediction_sha, primary='2048/fusion',
        uncertainty='Paired source-query-family bootstrap within fixed domains,5000 draws; singleton iota has no within-domain replication',
        query_budget_caveat='Strata separate identical real tokens from added content; numerical execution effects persist, and stratum domain mixes differ',
        scope='Reused official TRAIN screening panels only, not official dev or independent confirmation',
        next_step='A passing primary advances to a separately locked independent transfer check; no automatic dev scoring'))
    save(a.work / 'graded-query-metrics.private.json.gz', dict(rows=query_stats, sha256=digest(query_stats)))
    print('Full-backbone TRAIN-panel advancement gate', eligible)
    for panel in ('242', '191'):
        print(panel, summaries[panel]['primary_delta'])


if __name__ == '__main__':
    main()
