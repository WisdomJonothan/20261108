"""Route anchor-scored topics and build the maintained 30- and 60-document shortlists."""

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from audit_accepted_weight_changes import orders, protect
from expand_actions3 import B, propose_actions, read_run, score
from extend_evidence_adapter_pools import picks
from replay_anchor_edit_scope import z
from replay_shortlist_calibrated_expansion import contained_by
from replay_shortlist_near_duplicates import greedy, shingles, similarities
from score_anchor_inference import file_sha, load, write_checkpoint


def at_ranks(scores, count):
    return sorted(scores, key=lambda doc: scores[doc][0])[:count]


def read_text(path, wanted):
    result = {}
    with path.open(encoding='utf-8') as stream:
        for line in stream:
            if not line.strip():
                continue
            document = json.loads(line)
            if document['id'] in wanted:
                result[document['id']] = document['content']
                if result.keys() == wanted:
                    return result
    raise ValueError(f'Missing {len(wanted-result.keys())} candidate texts in {path}')


def fallback(row, corpus):
    start = set(row['top'])
    dense = row['dense'][:100]
    keep = start | set([doc for doc in dense if doc not in start][:24])
    docs = [doc for doc in dense if doc in keep]
    if len(docs) != 34:
        raise ValueError(f'Invalid 34-document pool for {row["qid"]}')
    vocabulary = B.terms(row['query'])
    windows = [shingles(B.passages(corpus[d], vocabulary)[0]) for d in docs]
    sim = similarities(windows)
    overlap = contained_by(windows)
    penalty = np.maximum(np.where(sim >= .95, 2 * sim, sim), np.where(overlap >= .90, 2 * overlap, 0.))
    values = .7*z([row['base'][d][1] for d in docs]) + .3*z([row['scores'][d] for d in docs])
    return greedy(docs, values, penalty, 1.)


def prepare(args, anchor):
    partition = defaultdict(list)
    for row in anchor['per_query']:
        partition[row['domain']].append(row)
    rows, source_hashes = [], {}
    for domain, group in partition.items():
        paths = {name: Path(getattr(args, f'{name}_pattern').format(domain=domain))
                 for name in ('topics', 'dense', 'base', 'ce', 'other')}
        runs = {name: read_run(path) for name, path in paths.items() if name != 'topics'}
        with paths['topics'].open(encoding='utf-8') as stream:
            topics = [json.loads(line) for line in stream if line.strip()]
        by_id = {t['id']: t['query'] for t in topics}
        qids = {r['qid'] for r in group}
        if len(qids) != len(group) or len(by_id) != len(topics) or qids != by_id.keys():
            raise ValueError(f'Anchor and topic identities differ for {domain}')

        domain_rows = []
        needed = set()
        for record in sorted(group, key=lambda r: r['qid']):
            qid = record['qid']
            dense, base, ce, other = (runs[name][qid] for name in ('dense', 'base', 'ce', 'other'))
            ordered = at_ranks(dense, 300)
            top = at_ranks(base, 10)
            full = set(ordered[:100])
            if (len(ordered) != 300 or ordered[:100] != record['pool'] or top != record['top']
                    or record['anchor'] != top[4] or full != set(at_ranks(base, 100))
                    or full != record['scores'].keys() or full != set(record['blended'])
                    or len(record['blended']) != 100 or not all(map(math.isfinite, record['scores'].values()))):
                raise ValueError(f'Invalid anchor/dense/base alignment for {domain}/{qid}')
            actions = propose_actions(top, dense, ce, 18, 'prior', None)
            if len(actions) != 18:
                raise ValueError(f'Expected 18 proposed actions for {domain}/{qid}')
            needed.update(record['pool'])
            needed.update(a['challenger'] for a in actions)
            domain_rows.append(record | dict(query=B.strip_html(by_id[qid]), dense=ordered, base=base,
                                               other=at_ranks(other, 300), actions=actions))

        corpus_file = args.data_root/domain/'documents.jsonl'
        corpus = read_text(corpus_file, needed)
        for row in domain_rows:
            row['fallback'] = fallback(row, corpus)
            if args.model:
                vocabulary = B.terms(row['query'])
                docs = {a[field] for a in row['actions'] for field in ('incumbent', 'challenger')}
                excerpts = {doc: B.passages(corpus[doc], vocabulary)[0] for doc in docs}
                for action in row['actions']:
                    action['inc_text'] = excerpts[action['incumbent']]
                    action['ch_text'] = excerpts[action['challenger']]
        rows.extend(domain_rows)
        source_hashes[domain] = {name: file_sha(file) for name, file in (paths | {'corpus': corpus_file}).items()}
        print(f'Prepared shortlist routes for {domain}: {len(domain_rows)} topics', flush=True)
    return rows, source_hashes


def import_actions(rows, archive):
    saved = {(r['domain'], r['qid']): r['actions'] for r in archive['budgets']['18']['per_query']}
    for row in rows:
        key = row['domain'], row['qid']
        for current, previous in zip(row['actions'], saved[key], strict=True):
            if (any(current[k] != previous[k] for k in ('slot', 'incumbent', 'challenger'))
                    or not math.isclose(current['prior'], previous['prior'], rel_tol=0., abs_tol=1e-12)):
                raise ValueError(f'Six-pair proposal changed for {key}')
            current.update(mp=previous['mp'], agree=previous['agree'])


def live_actions(rows, args):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, padding_side='left')
    model = AutoModelForCausalLM.from_pretrained(args.model, local_files_only=True, dtype=torch.bfloat16).to('cuda').eval()
    options = [tokenizer.encode(choice, add_special_tokens=False) for choice in 'ABC']
    if any(len(ids) != 1 for ids in options):
        raise ValueError('Expected three one-token choices')
    torch.cuda.reset_peak_memory_stats()
    started = perf_counter()
    count = score(model, tokenizer, rows, args.batch_size, [ids[0] for ids in options])
    seconds = perf_counter()-started
    for row in rows:
        for action in row['actions']:
            forward, reverse = (action['p'][direction] for direction in ('fwd', 'rev'))
            action.update(mp=(forward['challenger'] + reverse['challenger'])/2,
                          agree=all(max(v, key=v.get) == 'challenger' for v in (forward, reverse)))
    if count != 36*len(rows):
        raise ValueError('Original judge schedule requires 18 actions in both presentation orders')
    return dict(prompts=count, seconds=seconds, peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20)


def provisional_head(row):
    head_first = sorted(row['actions'], key=lambda a: (a['slot'], -a['prior']))[:6]
    selected = max((a for a in head_first if a['agree'] and a['mp'] > .5), key=lambda a: a['mp'], default=None)
    if selected is None:
        return row['fallback'], None
    changed = row['top'].copy()
    changed[selected['slot']-1] = selected['challenger']
    full = row['dense'][:100]
    if not set(changed) <= set(full):
        raise ValueError(f'Six-pair replacement lies outside the dense top hundred for {row["qid"]}')
    docs = [d for d in full if d in changed]
    base_z = dict(zip(full, z([row['base'][d][1] for d in full]), strict=True))
    columns = ([base_z[d] for d in docs], z([row['scores'][d] for d in docs]), np.zeros(len(docs)))
    before, after = orders(dict(docs=docs, features=np.column_stack(columns)))
    return protect(before, after, 1), {k: selected[k] for k in ('slot','incumbent','challenger','mp')}


def shortlists(row):
    start, action = provisional_head(row)
    dense, anchor = row['dense'], row['blended']
    seen = set(start)
    near = picks(anchor, seen, 10)
    deep = picks(dense[100:110], seen, 10)
    narrow = [*start, *near, *deep]
    inside = picks(anchor, seen, 15)
    tail = picks(dense[100:], seen, 7)
    outside = picks(row['other'], set(dense[:100]) | seen, 8)
    wide = [*narrow, *inside, *tail, *outside]
    if len(set(narrow)) != 30 or len(set(wide)) != 60:
        raise ValueError(f'Unexpected pool size for {row["domain"]}/{row["qid"]}')
    return narrow, wide, action


def main():
    started = perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('data-root', 'anchor', 'output-dir'):
        parser.add_argument(f'--{name}', required=True, type=Path)
    for name in ('topics', 'dense', 'base', 'ce', 'other'):
        parser.add_argument(f'--{name}-pattern', required=True, help='Per-domain file path with a {domain} placeholder')
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--archived-actions', type=Path, help='Replay the 18-action score bank without loading a model')
    mode.add_argument('--model', type=Path, help='Local Qwen3-4B-Instruct-2507 checkpoint')
    parser.add_argument('--batch-size', type=int, default=16)
    args = parser.parse_args()
    if args.output_dir.exists() or args.batch_size < 1:
        parser.error('Use a fresh output directory and positive batch size')
    rows, sources = prepare(args, load(args.anchor))
    if not rows:
        parser.error('The supplied anchor file contains no topics')
    if args.archived_actions:
        import_actions(rows, load(args.archived_actions))
        cost = dict(prompts=0, archive_sha256=file_sha(args.archived_actions))
    else:
        cost = live_actions(rows, args)
    out30, out60, routes = [], [], []
    for row in rows:
        small, large, action = shortlists(row)
        fields = {k: row[k] for k in ('domain','qid','query')} | dict(split='inference', cohort='inference')
        out30.append(fields | dict(docs=small))
        out60.append(fields | dict(docs=large))
        routes.append(dict(domain=row['domain'], qid=row['qid'], accepted=action))
    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output_dir.parent) as temporary:
        staging = Path(temporary)/'shortlists'
        staging.mkdir()
        write_checkpoint(staging/'reference30.json', dict(queries=out30))
        write_checkpoint(staging/'wide60.json', dict(queries=out60))
        write_checkpoint(staging/'audit.json', dict(routes=routes, input_sha256=sources, anchor_sha256=file_sha(args.anchor),
                         judge=cost, seconds=perf_counter()-started, accepted=sum(r['accepted'] is not None for r in routes)))
        staging.rename(args.output_dir)
    print(f'Built 30- and 60-document lists for {len(rows)} topics', flush=True)


if __name__ == '__main__':
    main()
