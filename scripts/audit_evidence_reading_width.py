"""Replay and widen the evidence reader on two preserved RETECO TRAIN reserves."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

from audit_rejected_swap_evidence import read_documents
from conditional_residual_retrieval import file_sha, load, save
from eval_anchor_reranker import write_checkpoint
from eval_evidence_reasoner import INSTRUCTION
from lib_reteco import load_examples
from replay_incumbent_evidence import PANELS, key, read_parts
from audit_grade_budget_reallocation import verify_original


WIDTHS = (14, 30, 60)
RESERVES = dict(zip(('reserve-109', 'reserve-242'), (109, 242), strict=True))
DOMAIN_COUNTS = {'reserve-109': 4, 'reserve-242': 13}
PIN = 'cdbee75f17c01a7cc42f958dc650907174af0554'


def indexed(rows):
    by_query = {key(row): row for row in rows}
    if len(by_query) != len(rows):
        raise ValueError('Query identities must be unique')
    return by_query


def read_reserve(archive_dir, panel):
    _, release, stem = next(item for item in PANELS if item[0] == panel)
    archive = archive_dir / f'{release}.tar.gz'
    wide, = read_parts(archive, 'wide60')
    votes, = read_parts(archive, 'consensus')
    final, = read_parts(archive, 'head')
    proof_parts = list(read_parts(archive, stem))
    if not proof_parts or any((part['model'], part['instruction'], part['evidence_mode']) !=
                              ('Qwen3-4B-Instruct-2507', INSTRUCTION, 'dispersed') for part in proof_parts):
        raise ValueError('The archived grader configuration changed')
    candidates = indexed(wide['queries'])
    orders = indexed(votes['per_query'])
    targets = indexed(final['per_query'])
    proofs = indexed([r for part in proof_parts for r in part['per_query']])
    if len(candidates) != RESERVES[panel] or not candidates.keys() == orders.keys() == targets.keys() == proofs.keys():
        raise ValueError('Reserve manifests, votes and evidence must cover the same topics')
    rows = []
    for identity, row in candidates.items():
        obs = proofs[identity]['observations']
        archived = targets[identity]['rankings']['verified_0.5']
        ballots = orders[identity]['rankings']
        verify_original(list(obs), obs, ballots, archived)
        if row['split'] != 'train' or len(set(row['docs'])) != WIDTHS[-1] or not set(obs) <= set(row['docs']):
            raise ValueError(f'Invalid nested evidence shortlist for {identity}')
        selected = list(obs) + [doc for doc in row['docs'] if doc not in obs]
        rows.append(row | {'docs': selected, 'archived': archived,
                           'upstream': ballots['current'], 'pointwise': ballots['pointwise']})
    return archive, rows


def prepare(args):
    archive, rows = read_reserve(args.archive_dir, args.panel)
    groups = defaultdict(list)
    for row in rows:
        groups[row['domain']].append(row)
    if len(groups) != DOMAIN_COUNTS[args.panel]:
        raise ValueError('Unexpected domain coverage in the archived reserve')
    args.work.mkdir(parents=True, exist_ok=False)
    sources = {}
    for domain, population in sorted(groups.items()):
        source = args.data_root / domain
        ids, texts = load_examples(source, 'train')
        queries = dict(zip(ids, texts, strict=True))
        for row in population:
            row['query'] = queries[row['qid']]
        wanted = {doc for row in population for doc in row['docs']}
        documents = read_documents(source / 'documents.jsonl', wanted)
        output = args.work / 'corpus' / domain / 'documents.jsonl'
        output.parent.mkdir(parents=True)
        with output.open('x', encoding='utf-8', newline='\n') as stream:
            for doc, content in sorted(documents.items()):
                stream.write(json.dumps({'id': doc, 'content': content}, ensure_ascii=False) + '\n')
        sources[domain] = {'corpus_subset_sha256': file_sha(output),
                           'train_examples_sha256': file_sha(source / 'examples_train.jsonl')}
    for width in (WIDTHS[0], WIDTHS[-1]):
        manifest = {'queries': [{k: r[k] for k in ('domain', 'qid', 'query', 'cohort', 'split')}
                                | {'docs': r['docs'][:width]} for r in rows]}
        write_checkpoint(args.work / f'width-{width}.json', manifest)
    public = [{k: v for k, v in row.items() if k != 'query'} |
              {'query_sha256': hashlib.sha256(row['query'].encode()).hexdigest()} for row in rows]
    save(args.output, dict(panel=args.panel, rows=public, sources=sources, weights_revision=PIN,
                          archive_sha256=file_sha(archive), archive=archive.name, widths=WIDTHS,
                          manifests={str(w): file_sha(args.work / f'width-{w}.json') for w in (WIDTHS[0], WIDTHS[-1])}))
    print(f'Frozen {len(rows)} topics and {sum(len(r["docs"]) for r in rows)} evidence candidates', flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--archive-dir', type=Path, required=True)
    cli.add_argument('--data-root', type=Path, required=True)
    cli.add_argument('--work', type=Path, required=True)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--panel', choices=tuple(RESERVES), required=True)
    args = cli.parse_args()
    if args.output.exists():
        cli.error('Use a fresh output path')
    prepare(args)


if __name__ == '__main__':
    main()
