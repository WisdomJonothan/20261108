"""Reserve new multi-evidence and temporal transfer questions before inference."""

import argparse
from collections import Counter
from pathlib import Path

import prepare_head_release_transfer as reserve


DESIGN = {
    'musique': (256, 32, ('2-hop', '3-hop', '4-hop'), 21100, 'musique-dev.jsonl'),
    'multihop_news': (136, 32, ('temporal_query',), 609, 'news-queries.json'),
}


if __name__ == '__main__':
    check = argparse.ArgumentParser(add_help=False)
    check.add_argument('--external', required=True, type=Path)
    check.add_argument('--dataset', required=True, choices=DESIGN)
    args, _ = check.parse_known_args()
    offset, count, groups, _, _ = DESIGN[args.dataset]
    _, rows = reserve.external(args.external, args.dataset, offset+count)
    counts = Counter()
    previous, chosen = set(), set()
    for row in rows:
        counts[row['group']] += 1
        text = ' '.join(row['query'].casefold().split())
        if counts[row['group']] <= offset:
            previous.add(text)
        elif row['group'] in groups:
            chosen.add(text)
    if len(chosen) != count*len(groups) or previous & chosen:
        raise ValueError('The reserved normalized questions overlap or have an unexpected count')
    reserve.DESIGN.update(DESIGN)
    reserve.main()
