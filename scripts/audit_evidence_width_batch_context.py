"""Check the shared fourteen direct grades in two physical reading schedules."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean

from audit_evidence_reading_width import measurements, votes_for_width
from audit_pinned_pointwise_models import key, read, sha, write


def batches(rows):
    domains = defaultdict(list)
    for row in rows:
        domains[row['domain']].extend((key(row), doc) for doc in row['docs'])
    result = {}
    for items in domains.values():
        for start in range(0, len(items), 8):
            block = tuple(items[start:start+8])
            result.update(dict.fromkeys(block, block))
    return result


def summarize(rows):
    errors = defaultdict(list)
    for row in rows:
        for o in row['observations'].values():
            errors['same_batch' if o['same_batch'] else 'different_batch'].append(abs(o['direct_14']-o['direct_60']))
    return {'queries': len(rows), 'grade_comparisons': {name: {'documents': len(values),
             'changed': sum(v != 0 for v in values), 'mae': mean(values), 'max_error': max(values)}
             for name, values in errors.items()},
            'ballot_order_changes': sum(r['ballot_14'] != r['ballot_60'] for r in rows),
            'final_order_changes': sum(r['final_14'] != r['final_60'] for r in rows),
            'final_membership_changes': sum(set(r['final_14']) != set(r['final_60']) for r in rows)}


def run(args):
    lock = read(args.lock)
    direct = read(args.direct_predictions)
    timing = read(args.narrow_timing)
    paths = {width: args.work / name for width, name in ((14, 'reasoned-14.json'), (60, 'direct-60.json'))}
    hashes = {p.name: sha(p) for p in paths.values()}
    if (lock['panel'] != 'reserve-109' or direct['lock_sha256'] != sha(args.lock)
            or timing['input_lock_sha256'] != sha(args.lock)
            or timing['run_sha256'] != hashes[paths[14].name]
            or direct['measurement_sha256'][paths[60].name] != hashes[paths[60].name]):
        raise ValueError('Expected the two published physical runs for the same reserve')
    references = lock['rows']
    prediction_rows = {key(row): row for row in direct['rows']}
    schedules, observations = {}, {}
    for width, path in paths.items():
        manifest = args.work/f'width-{width}.json'
        if sha(manifest) != lock['manifests'][str(width)]:
            raise ValueError('Physical manifest changed')
        source = read(manifest)['queries']
        if [(key(r), r['docs']) for r in source] != [(key(r), r['docs'][:width]) for r in references]:
            raise ValueError('Physical manifest differs from candidate lock')
        schedules[width] = batches(source)
        observations[width], direct_only, _ = measurements(path, references, width)
        if direct_only != (width == 60):
            raise ValueError('Expected separate three-pass narrow and direct wide banks')
    rows = []
    for row in references:
        q = key(row)
        narrow, wide = observations[14][q], observations[60][q]
        compared = {}
        for doc in narrow:
            n, w = narrow[doc], wide[doc]
            if n['input_tokens'][0] != w['input_tokens'][0]:
                raise ValueError(f'Changed direct prompt token count on {q}/{doc}')
            compared[doc] = dict(direct_14=n['direct'], direct_60=w['direct'], input_tokens=w['input_tokens'][0],
                                 same_batch=schedules[14][q, doc] == schedules[60][q, doc])
        final_14, ballot_14, _ = votes_for_width(row, narrow, 14, True)
        final_60, ballot_60, _ = votes_for_width(row, wide, 14, True)
        if final_60 != prediction_rows[q]['rankings']['consensus_14']:
            raise ValueError('Archived fourteen-prefix direct ranking failed to replay')
        rows.append(dict(domain=q[0], qid=q[1], observations=compared, final_14=final_14, final_60=final_60,
                         ballot_14=ballot_14, ballot_60=ballot_60))
    return {'summary': summarize(rows), 'rows': rows, 'sources': {'lock': sha(args.lock),
            'direct_predictions': sha(args.direct_predictions), 'narrow_timing': sha(args.narrow_timing), **hashes},
            'added_model_calls': 0, 'added_prompt_tokens': 0, 'added_gpu_seconds': 0, 'paid_api_calls': 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('work', 'lock', 'direct-predictions', 'narrow-timing', 'output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Use a fresh output path')
    result = run(args)
    write(args.output, result)
    print(result['summary'])


if __name__ == '__main__':
    main()
