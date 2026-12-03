"""Compare two exact-search prediction packets without consulting relevance labels."""
import argparse
from collections import Counter
import json
from pathlib import Path

from conditional_residual_retrieval import DOMAINS, load, save
from score_query_fusion_ce import digest
from search_two_sided_dense import ARMS, FROZEN, PUBLIC


def compare(primary_path, replay_path, output_path):
    primary, replay = load(primary_path), load(replay_path)
    for packet in (primary, replay):
        assert digest(packet['rows']) == packet['sha256']
        assert len(packet['rows']) == 1211
        assert set(packet['search_cost']) == set(DOMAINS)
    for field in ('training_cost', 'inputs_sha256', 'supervision_lock_sha256'):
        assert primary[field] == replay[field], field
    lock = json.loads((PUBLIC/'two_sided_dense_windows_lock_20261203.json').read_text(encoding='utf8'))
    assert replay['sha256'] == lock['prediction_sha256']
    assert {k:v['model_sha256'] for k,v in replay['training_cost'].items()} == lock['models']

    matches = {arm: Counter() for arm in ARMS}
    replacements = []
    for linux, windows in zip(primary['rows'], replay['rows'], strict=True):
        identity = {k: v for k, v in linux.items() if k != 'ranks'}
        assert identity == {k: v for k, v in windows.items() if k != 'ranks'}
        assert set(linux['ranks']) == set(windows['ranks']) == set(ARMS)
        changed = {}
        for arm in ARMS:
            a, b = linux['ranks'][arm], windows['ranks'][arm]
            assert len(a) == len(b) == len(set(a)) == len(set(b)) == 100
            matches[arm].update(
                queries=1, exact_order_10=int(a[:10] == b[:10]),
                same_members_10=int(set(a[:10]) == set(b[:10])),
                same_members_100=int(set(a) == set(b)), exact_order_100=int(a == b),
            )
            if a != b:
                changed[arm] = b
        if changed:
            replacements.append(dict(**identity, ranks=changed))

    # Store only changed rankings. Verify they can reconstruct every replay row.
    patches = {(r['domain'], r['qid']): r['ranks'] for r in replacements}
    restored = [dict(r, ranks={**r['ranks'], **patches.get((r['domain'], r['qid']), {})})
                for r in primary['rows']]
    assert digest(restored) == replay['sha256']
    save(output_path, dict(primary_sha256=primary['sha256'], replay_sha256=replay['sha256'],
                           rows_with_changes=replacements, matches=matches,
                           replay_cost=replay['search_cost'], primary_signature=primary['signature'],
                           replay_signature=replay['signature']))
    print('Host agreement', matches, flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--primary', type=Path, default=FROZEN)
    cli.add_argument('--replay', type=Path, required=True)
    cli.add_argument('--output', type=Path, default=PUBLIC/'two_sided_dense_host_replay_20261203.json.gz')
    args = cli.parse_args()
    compare(args.primary, args.replay, args.output)
