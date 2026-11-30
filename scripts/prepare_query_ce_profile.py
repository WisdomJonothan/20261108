"""Extract one locked candidate arm for uncached CE timing, without labels."""

import argparse
import gzip
import json
from pathlib import Path

from replay_independent_evidence_tail import digest, read


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--inputs', type=Path, required=True)
    cli.add_argument('--arm', required=True)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    if args.output.exists():
        cli.error('Use a fresh output')
    packet = read(args.inputs)
    if digest(packet['rows']) != packet['input_sha256']:
        raise ValueError('The locked candidate inputs changed')
    rows = []
    for row in packet['rows']:
        docs = row['candidate_sets'][args.arm]
        if len(docs) != len(set(docs)) or len(docs) != 100:
            raise ValueError('Expected exactly 100 distinct documents')
        rows.append({k: row[k] for k in ('dataset', 'domain', 'qid', 'query')} | {'docs': docs})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.output, 'wt', encoding='utf-8', compresslevel=1) as stream:
        json.dump({'rows': rows, 'input_sha256': digest(rows), 'query_sha256': packet['query_sha256']},
                  stream, separators=(',', ':'))
    print('Prepared', len(rows), 'uncached timing inputs', digest(rows))


if __name__ == '__main__':
    main()
