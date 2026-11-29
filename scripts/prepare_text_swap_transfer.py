"""Reserve the next frozen MuSiQue cohort for the text exchange experiment."""

from collections import Counter
from pathlib import Path
import argparse
import sys

import prepare_head_release_transfer as reserve


if __name__ == '__main__':
    check = argparse.ArgumentParser(add_help=False)
    check.add_argument('--external', required=True, type=Path)
    args, _ = check.parse_known_args()
    _, pool = reserve.external(args.external, 'musique', 256)
    counts = Counter()
    earlier, fresh = set(), set()
    for row in pool:
        counts[row['group']] += 1
        normalized = ' '.join(row['query'].casefold().split())
        (earlier if counts[row['group']] <= 224 else fresh).add(normalized)
    if len(fresh) != 96 or earlier & fresh:
        raise ValueError('The new normalized questions must be distinct from all earlier blocks')
    reserve.DESIGN['musique'] = (224, 32, ('2-hop', '3-hop', '4-hop'), 21100, 'musique-dev.jsonl')
    sys.argv.extend(('--dataset', 'musique'))
    reserve.main()
