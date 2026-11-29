"""Check the rank-ten replay using the vendored organizer scorer."""

import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
from statistics import mean

from ir_metrics import ndcg_at_k
from lib_reteco import load_qrels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('ranks', 'summary', 'data'):
        parser.add_argument('--'+name, required=True, type=Path)
    args = parser.parse_args()
    with gzip.open(args.ranks, 'rt', encoding='utf-8') as stream:
        rows = json.load(stream)['rows']
    report = json.loads(args.summary.read_text(encoding='utf-8'))
    gold = {domain: load_qrels(args.data/domain, 'train') for domain in {r['domain'] for r in rows}}
    groups = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for row in rows:
        domain, size = row['domain'], str(row['size'])
        rel = {doc: relevance for doc, relevance in gold[domain].get(row['qid'], {}).items()
               if relevance > 0}
        prefix, incumbent = row['current'][:9], row['current'][9]
        allowed = row['docs'][9:]
        for arm, doc in row['last'].items():
            if doc not in allowed:
                raise ValueError(f'Document is outside the eligible tail set for {row["qid"]}')
            value = ndcg_at_k(prefix+[doc], rel, 10)
            if arm == 'current' and abs(value-row['prior_score']) > 1e-12:
                raise ValueError(f'The official scorer changes the archived score for {row["qid"]}')
            groups[size][arm][domain].append(value)
        oracles = [ndcg_at_k(prefix+[doc], rel, 10) for doc in allowed]
        groups[size]['oracle'][domain].append(max(oracles))
        swaps = [ndcg_at_k(row['current'][:i]+[doc]+row['current'][i+1:], rel, 10)
                 for i in range(10) for doc in row['docs'][10:]]
        groups[size]['one_anywhere'][domain].append(max([row['prior_score'], *swaps]))
        for name, doclist in (('reorder_ten', row['current']), ('rerank_union', row['docs'])):
            ideal = sorted(doclist, key=lambda d: -rel.get(d, 0))
            groups[size][name][domain].append(ndcg_at_k(ideal, rel, 10))
    for size, methods in groups.items():
        for arm, values in methods.items():
            got = mean(mean(v) for v in values.values())
            panel = report['panels'][size]
            expected = (panel['scores'] | panel['wider_oracles'])[arm]
            if abs(got-expected) > 1e-12:
                raise ValueError(f'Panel {size}, arm {arm}: {got} != {expected}')
    print(f'Organizer nDCG@10 agrees on {len(rows)} queries and all panel-arm means.')


if __name__ == '__main__':
    main()
