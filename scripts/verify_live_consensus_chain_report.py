"""Independently verify stage agreement and costs for the 26-topic live chain."""

import argparse
from collections import Counter
import json
from pathlib import Path

from score_anchor_inference import file_sha, load


def indexed(rows):
    table = {(r['domain'], r['qid']): r for r in rows}
    if len(table) != 26 or len(rows) != 26:
        raise ValueError('Expected exactly 26 distinct topic IDs')
    return table


def verify(args):
    work = args.work
    paths = dict(reference=work/'reference-live.json', grades=work/'evidence-live.json', wide=args.wide,
                 junior=work/'yuanbao.json', archive=work/'archive-expected.json', pending=work/'live-pending.json',
                 format=work/'format-check.json', comparison=work/'chain-comparison.json', lock=args.lock)
    fingerprints = {n: file_sha(p) for n,p in paths.items()}
    comparison = load(paths['comparison'])
    lock, format_audit = load(paths['lock']), load(paths['format'])
    if comparison['lock_sha256'] != fingerprints['lock'] or lock['archive_expected_sha256'] != fingerprints['archive']:
        raise ValueError('The 26-topic rehearsal inputs changed')
    if any(comparison['score_sha256'][k]!=fingerprints[k] for k in ('reference','wide','junior','grades')):
        raise ValueError('A live score source differs from the rehearsal report')
    if format_audit['total_errors'] or format_audit['qrels_enabled'] or format_audit['exact_count'] != 10:
        raise ValueError('Expected the successful label-free top-ten format audit')
    if not format_audit['require_all_domains'] or len(format_audit['files'])!=13 or any(
            (entry['topics'],entry['lines'],entry['errors'])!=(2,20,[]) for entry in format_audit['files']):
        raise ValueError('The 13 domain exports must contain two ten-document runs each')

    archived = indexed(load(paths['archive'])['rows'])
    live = indexed(load(paths['pending'])['queries'])
    grades = load(paths['grades'])
    read = indexed(grades['per_query'])
    final = indexed(comparison['rows'])
    if not (archived.keys() == live.keys() == read.keys() == final.keys()):
        raise ValueError('Topic IDs differ between stages')
    totals, positions = Counter(), Counter()
    evidence_tokens = 0
    for key, current in final.items():
        old, new = archived[key], live[key]
        if current['original_final']!=old['final'] or len(set(current['final']))!=10:
            raise ValueError(f'Invalid original or live ranking on {key}')
        observations = read[key]['observations']
        if new['evidence_docs']!=list(observations) or len(observations)!=14:
            raise ValueError(f'Inconsistent graded documents on {key}')
        for grade in observations.values():
            if len(grade['input_tokens'])!=3:
                raise ValueError(f'Expected three recorded passes on {key}')
            evidence_tokens += sum(grade['input_tokens'])
        exact = dict(exact_reference=old['reference']==new['reference'],
                     exact_evidence_order=old['evidence_docs']==new['evidence_docs'],
                     exact_evidence_set=set(old['evidence_docs'])==set(new['evidence_docs']),
                     exact_final_order=old['final']==current['final'],
                     exact_final_set=set(old['final'])==set(current['final']))
        if any(current[k]!=truth for k,truth in exact.items()):
            raise ValueError(f'Exported stage agreement differs for {key}')
        totals.update({k:int(v) for k,v in exact.items()})
        positions['identical_final_positions'] += sum(a==b for a,b in zip(old['final'],current['final'],strict=True))
        positions['new_final_documents'] += len(set(current['final'])-set(old['final']))
        positions['changed_final_order_with_same_evidence_order'] += exact['exact_evidence_order'] and not exact['exact_final_order']
        positions['changed_final_set_with_same_evidence_order'] += exact['exact_evidence_order'] and not exact['exact_final_set']
    if dict(totals) != comparison['totals']:
        raise ValueError('Aggregate negotiation of rank agreement differs')

    reference = load(paths['reference'])
    errors = {view: dict(changed_logits=sum(row['views'][view]['changed_logits'] for row in reference['agreement']),
                         max_logit_delta=max(row['views'][view]['max_logit_delta'] for row in reference['agreement']),
                         exact_ballot_top10=sum(row['views'][view]['exact_top10'] for row in reference['agreement']))
              for view in reference['view_costs']}
    cost = comparison['costs']
    tables = [*cost['reference_4b'].values(), *cost['wide_8b'].values(), cost['yuanbao']]
    measured = [*tables, *cost['evidence_reader'].values()]
    n = len(final)
    seconds = sum(row['seconds'] for row in measured)
    return dict(topics=n, domains=len(format_audit['files']), trec_rows=sum(e['lines'] for e in format_audit['files']),
                format_errors=format_audit['total_errors'], qrels_enabled=format_audit['qrels_enabled'],
                totals=dict(totals), positions=dict(positions), reference_drift=errors,
                cost=dict(logical_evaluations=sum(c['prompts'] for c in tables)+n*14*3,
                          input_tokens=sum(c['tokens'] for c in tables)+evidence_tokens,
                          evidence_reader_tokens=evidence_tokens, summed_stage_gpu_seconds=seconds,
                          summed_stage_gpu_seconds_per_question=seconds/n, throughput=n/seconds,
                          gpu_hours_per_thousand=seconds/n/3.6,
                          peak_allocated_mib=max(c.get('peak_allocated_mib',c.get('peak_mib',0)) for c in measured),
                          peak_reported_reserved_mib=max(c.get('peak_reserved_mib',0) for c in measured),
                          paid_api_calls=0), sources=fingerprints)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('work','lock','wide','output'):
        cli.add_argument(f'--{name}',type=Path,required=True)
    args = cli.parse_args()
    if args.output.exists():
        cli.error('Use a fresh output path')
    report = verify(args)
    with args.output.open('x',encoding='utf-8') as out:
        json.dump(report,out,indent=2)
        out.write('\n')
    print(report['totals'], report['positions'], report['cost'])


if __name__ == '__main__':
    main()
