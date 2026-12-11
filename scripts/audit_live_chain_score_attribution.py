"""Cross original and live evidence scores at identical document membership."""

import argparse
from itertools import product
from pathlib import Path
from statistics import mean
from time import perf_counter

from audit_pinned_pointwise_models import read, sha, write
from build_temporal_confirmation import locked_consensus
from predict_maintained_consensus import archived_dev
from verify_live_consensus_chain_report import indexed


FIELDS = ('direct', 'reasoned', 'verified')
SIDES = ('archive', 'live')


def prediction(bundle, observations):
    pointwise, reasoned, verified, fused, final = locked_consensus(
        bundle['docs'], bundle['pointwise_8b'], bundle['reference'], bundle['evidence_docs'], observations)
    return dict(pointwise=pointwise, reasoned=reasoned, verified=verified, fusion=fused, final=final)


def counts(rows, field, controls):
    return {arm: sum(row[field][arm]['final']==row['ends']['archive']['final'] for row in rows) for arm in controls}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('work','archive','lock','output'):
        cli.add_argument(f'--{name}', type=Path, required=True)
    args = cli.parse_args()
    if args.output.exists():
        cli.error('Use a fresh output path')
    start = perf_counter()
    paths = {name:args.work/file for name,file in (
        ('expected','archive-expected.json'), ('live','live-pending.json'),
        ('grades','evidence-live.json'), ('comparison','chain-comparison.json'))}
    locks = {name:sha(path) for name,path in paths.items()}
    declared = read(args.lock)
    actual = read(paths['comparison'])
    if (actual['lock_sha256'] != sha(args.lock) or locks['expected'] != declared['archive_expected_sha256']
            or actual['score_sha256']['grades'] != locks['grades']):
        raise ValueError('The live rehearsal and archived evidence locks must match')
    expected = indexed(read(paths['expected'])['rows'])
    live = indexed(read(paths['live'])['queries'])
    grades = indexed(read(paths['grades'])['per_query'])
    final = indexed(actual['rows'])
    if not (expected.keys()==live.keys()==grades.keys()==final.keys()):
        raise ValueError('Unmatched rehearsal topics')
    archived = {(r['domain'],r['qid']):r for r in archived_dev(args.archive) if (r['domain'],r['qid']) in expected}
    rows, equal_set, equal_order = [], [], []
    for topic, old in expected.items():
        previous, now = archived[topic], live[topic]
        old_grades, new_grades = previous['observations'], grades[topic]['observations']
        if (previous['docs'] != now['docs'] or previous['pointwise_8b'] != now['pointwise_8b']
                or previous['reference'] != old['reference'] or list(old_grades) != old['evidence_docs']
                or list(new_grades) != now['evidence_docs']):
            raise ValueError(f'Changed wide list, lock or observation order on {topic}')
        context = {'archive': previous | {'evidence_docs': old['evidence_docs']}, 'live': now}
        obs = dict(archive=old_grades, live=new_grades)
        ends = {side:prediction(context[side],obs[side]) for side in SIDES}
        if ends['archive']['final'] != old['final'] or ends['live']['final'] != final[topic]['final']:
            raise ValueError(f'Deployed ranking fails to replay for {topic}')
        same_set = set(old_grades)==set(new_grades)
        same_order = old['reference']==now['reference'] and old['evidence_docs']==now['evidence_docs']
        row = dict(domain=topic[0], qid=topic[1], equal_evidence_set=same_set, equal_inputs=same_order,
                   ends=ends)
        rows.append(row)
        if same_set:
            row['crossed'] = {f'{ctx}_context_{bank}_grades':prediction(context[ctx],obs[bank])
                              for ctx,bank in product(SIDES, repeat=2)}
            equal_set.append(row)
        if same_order:
            row['factorial'] = {}
            for sides in product(SIDES, repeat=len(FIELDS)):
                arm = '_'.join(sides)
                selected = {d:{field:obs[side][d][field] for field,side in zip(FIELDS,sides,strict=True)}
                            for d in old_grades}
                row['factorial'][arm] = prediction(context['archive'],selected)
            row['deltas'] = {field:[new_grades[d][field]-old_grades[d][field] for d in old_grades]
                             for field in FIELDS}
            equal_order.append(row)
    if (len(equal_set),len(equal_order)) != (24,17):
        raise ValueError('Unexpected number of topics with matched reader inputs')
    mismatches = [r for r in equal_order if r['ends']['archive']['final'] != r['ends']['live']['final']]
    crossed_controls = tuple(equal_set[0]['crossed'])
    factorial = tuple(equal_order[0]['factorial'])
    drift = {field:[v for row in equal_order for v in row['deltas'][field]] for field in FIELDS}
    summary = dict(topics=len(rows), shared_evidence_set=len(equal_set), identical_inputs=len(equal_order),
                   final_order_mismatch_on_identical_inputs=len(mismatches),
                   match_archive_on_same_set=counts(equal_set,'crossed',crossed_controls),
                   match_archive_on_identical_inputs=counts(equal_order,'factorial',factorial),
                   mismatch_repairs_by_score_fields=counts(mismatches,'factorial',factorial),
                   changed_scores={k:sum(v!=0 for v in vs) for k,vs in drift.items()},
                   mean_absolute_change={k:mean(abs(v) for v in vs) for k,vs in drift.items()})
    archive_sources = {n:sha(args.archive/n) for n in ('reasoner_candidate_official_scores_20261126.tar.gz',
        'evidence_reasoner_official_scores_20261126.tar.gz', 'evidence_document_repair_20261125.json')}
    write(args.output,dict(summary=summary, rows=rows, sources=locks | {'lock':sha(args.lock),'archive':archive_sources},
                           cpu_seconds=perf_counter()-start, prompt_tokens=0, gpu_seconds=0, paid_api_calls=0))
    print(summary)


if __name__ == '__main__':
    main()
