"""Connect scored shortlists to the maintained evidence judge and TREC exporter without qrels."""

import argparse
import math
from pathlib import Path

from audit_official_consensus_compute import archived, identity, load
from eval_anchor_reranker import write_checkpoint
from eval_evidence_reasoner import select_evidence_pool
from predict_maintained_consensus import compute_reference, export


def unique_rows(rows, context):
    indexed = {}
    for row in rows:
        key = identity(row)
        if key in indexed:
            raise ValueError(f'Duplicate {context} record for {key}')
        indexed[key] = row
    return indexed


def load_bank(files):
    results = []
    for path in files:
        packets = archived(path).values() if path.name.endswith('.tar.gz') else [load(path)]
        for packet in packets:
            results.extend(packet['per_query'])
    return unique_rows(results, 'score')


def scores(bank, key, documents):
    values = bank[key]['scores']
    if set(documents) != values.keys() or not all(math.isfinite(v) for v in values.values()):
        raise ValueError(f'Incomplete or invalid score bank for {key}')
    return values


def prepare(args):
    narrow = unique_rows(load(args.reference30)['queries'], 'reference shortlist')
    wide = unique_rows(load(args.wide60)['queries'], 'wide shortlist')
    single, double, large, small = (load_bank(files) for files in
                                    (args.temporal, args.dispersed, args.pointwise_8b, args.yuanbao))
    if not narrow or any(narrow.keys() != bank.keys() for bank in (wide, single, double, large, small)):
        raise ValueError('All shortlists and score banks must share the same query IDs')
    model = load(args.reference_model)
    pending, evidence = [], []
    for key, expanded in wide.items():
        first = narrow[key]
        shortlist, docs = first['docs'], expanded['docs']
        if (len(set(docs)) != len(docs) or len(docs) != 60 or len(shortlist) != 30
                or docs[:30] != shortlist or first['query'] != expanded['query']):
            raise ValueError(f'Unaligned 30- and 60-document shortlists for {key}')
        reference_scores = {'temporal': scores(single, key, shortlist), 'dispersed': scores(double, key, shortlist)}
        current = compute_reference(shortlist, reference_scores, model)
        qwen = scores(large, key, docs)
        yuanbao = scores(small, key, docs)
        selected = select_evidence_pool(docs, current, (qwen, yuanbao), 2)
        if len(selected) != 14 or len(set(selected)) != 14:
            raise ValueError(f'Expected fourteen separate evidence documents for {key}')
        evidence.append(expanded | dict(docs=selected))
        pending.append(dict(domain=key[0], qid=key[1], docs=docs, reference=current,
                            pointwise_8b=qwen, yuanbao=yuanbao, evidence_docs=selected))
    for file, packet in ((args.reasoner_manifest, dict(queries=evidence)), (args.pending, dict(queries=pending))):
        file.parent.mkdir(parents=True, exist_ok=True)
        write_checkpoint(file, packet)
    print(f'Prepared evidence for {len(evidence)} topics', flush=True)


def complete(args):
    pending = unique_rows(load(args.pending)['queries'], 'pending topic')
    grades = load_bank(args.grades)
    if pending.keys() != grades.keys():
        raise ValueError('Expected evidence grades for every pending topic')
    rows = []
    for key, row in pending.items():
        obs = grades[key]['observations']
        if obs.keys() != set(row['evidence_docs']):
            raise ValueError(f'Unexpected evidence observations for {key}')
        observations = {doc: {k: value[k] for k in ('direct','reasoned','verified') if k in value}
                        for doc, value in obs.items()}
        result = {k: v for k, v in row.items() if k != 'evidence_docs'} | dict(observations=observations)
        rows.append(result)
    export(rows, args.out)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    stages = cli.add_subparsers(dest='stage', required=True)
    candidate = stages.add_parser('prepare')
    for name in ('reference30', 'wide60', 'reference-model', 'reasoner-manifest', 'pending'):
        candidate.add_argument(f'--{name}', required=True, type=Path)
    for name in ('temporal', 'dispersed', 'pointwise-8b', 'yuanbao'):
        candidate.add_argument(f'--{name}', required=True, type=Path, nargs='+')
    final = stages.add_parser('complete')
    final.add_argument('--pending', required=True, type=Path)
    final.add_argument('--grades', required=True, type=Path, nargs='+')
    final.add_argument('--out', required=True, type=Path)
    args = cli.parse_args()
    if args.stage == 'prepare':
        if (args.reasoner_manifest.exists() or args.pending.exists()
                or args.reasoner_manifest.resolve() == args.pending.resolve()):
            cli.error('Use two distinct fresh output paths')
        prepare(args)
    else:
        complete(args)
