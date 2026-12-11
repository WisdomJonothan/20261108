"""Follow judged positives from matched wide readers into the frozen fusion ranks."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

from audit_evidence_reading_width import indexed
from conditional_residual_retrieval import file_sha, load, save
from replay_evidence_ranking_consensus import reciprocal
from replay_incumbent_evidence import key


def compare(matched, reference):
    ranks = matched['rankings']['60']
    upstream, pointwise = reference['original_votes']
    small, large = (ranks['ballots'][model] for model in ('small', 'large'))
    votes = {
        'small': [upstream, small, small, pointwise],
        'large': [upstream, large, large, pointwise],
        'mixed': [upstream, small, large, pointwise],
    }
    counts, cutoff = {}, {}
    for arm, lists in votes.items():
        final = ranks['final'][arm]
        if (any(len(vote) != 10 or len(set(vote)) != 10 for vote in lists)
                or reciprocal(lists, 60) != final):
            raise ValueError(f'Cannot replay {arm} fusion for {key(matched)}')
        counts[arm] = Counter(doc for vote in lists for doc in vote)
        cutoff[arm] = min(counts[arm][doc] for doc in final)
    return ranks, counts, cutoff


def trace(matched, reference, visibility):
    scoring = indexed(matched['rows'])
    baseline = indexed(reference['rows'])
    if scoring.keys() != baseline.keys() or len(scoring) != 109:
        raise ValueError('The two prediction artifacts must cover the same 109 queries')
    maps = {q: compare(row, baseline[q]) for q, row in scoring.items()}
    groups = defaultdict(Counter)
    rows = []
    for item in visibility['rows']:
        q, doc = key(item), item['docid']
        ranks, counts, cutoff = maps[q]
        if doc not in scoring[q]['docs'][14:]:
            raise ValueError(f'Expected a newly read document for {q}')
        missed = doc not in ranks['grade_only']['small'] and doc not in ranks['ballots']['small']
        if missed != (item['stage'] == 'missed_both'):
            raise ValueError(f'Visibility stage disagrees with frozen rankings for {q}')
        if not missed:
            continue
        raw = doc in ranks['grade_only']['large']
        ballot = doc in ranks['ballots']['large']
        large_final = doc in ranks['final']['large']
        mixed_final = doc in ranks['final']['mixed']
        lost = large_final and not mixed_final
        if lost and counts['large'][doc] - counts['mixed'][doc] != 1:
            raise ValueError(f'Missing expected vote change for {q}')
        below_cutoff = lost and counts['mixed'][doc] < cutoff['mixed']
        outcome = dict(count=1, raw_8b=int(raw), ballot_8b=int(ballot), final_8b=int(large_final),
                       final_mixed=int(mixed_final), lost_8b_admissions_below_mixed_vote_cutoff=int(below_cutoff),
                       lost_8b_admissions_within_mixed_vote_cutoff=int(lost and not below_cutoff))
        state = item['event_state']
        for group in ('all', state):
            groups[group].update(outcome)
        rows.append(dict(domain=q[0], qid=q[1], docid=doc, event_state=state,
                         votes={arm: counter[doc] for arm, counter in counts.items()},
                         cutoffs=cutoff, **outcome))
    if len(rows) != 62 or len({(*key(row), row['docid']) for row in rows}) != 62:
        raise ValueError('Expected 62 distinct positions that 4B missed in both rankings')
    return dict(groups={name: dict(counts) for name, counts in groups.items()}, rows=rows)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('matched', 'reference', 'visibility', 'output'):
        cli.add_argument('--' + name, type=Path, required=True)
    args = cli.parse_args()
    if args.output.exists():
        cli.error('Use a fresh output path')
    paths = (args.matched, args.reference, args.visibility)
    matched, reference, visibility = map(load, paths)
    hashes = {p.name: file_sha(p) for p in paths}
    if matched['sources'].get(args.reference.name) != hashes[args.reference.name]:
        raise ValueError('The reference predictions differ from the matched-reader freeze')
    if reference['lock_sha256'] not in visibility['sources'].values():
        raise ValueError('The visibility audit and reference use different candidate locks')
    result = trace(matched, reference, visibility)
    save(args.output, result | dict(sources=hashes, model_calls=0, prompt_tokens=0, gpu_seconds=0, paid_api_calls=0))
    print(result['groups'])
    for row in result['rows']:
        if row['final_8b']:
            print(row['domain'], row['event_state'], row['votes'], row['cutoffs'])


if __name__ == '__main__':
    main()
