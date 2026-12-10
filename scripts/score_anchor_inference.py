"""Prepare and run the maintained shared-reference stage on topics without judgments."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from eval_anchor_reranker import checkpointed_score, judge, load, write_checkpoint, z
from lib_reteco import read_trec_run


def file_sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def prepare(args):
    rows, sources = [], {}
    for domain in args.domains:
        paths = {name: Path(getattr(args, f'{name}_pattern').format(domain=domain))
                 for name in ('topics', 'dense', 'base')}
        corpus_path = args.data_root/domain/'documents.jsonl'
        with paths['topics'].open(encoding='utf-8') as stream:
            topics = [json.loads(line) for line in stream if line.strip()]
        by_id = {topic['id']: topic['query'] for topic in topics}
        if len(by_id) != len(topics) or not by_id:
            raise ValueError(f'Expected distinct nonempty topics for {domain}')
        dense, base = (read_trec_run(paths[name]) for name in ('dense', 'base'))
        if by_id.keys() - dense.keys() or by_id.keys() - base.keys():
            raise ValueError(f'Retrieval or fusion is missing topics in {domain}')

        pools, baselines = {}, {}
        for qid in by_id:
            pool = [doc for _, _, doc in dense[qid][:100]]
            selected = set(pool)
            eligible = [(doc, score) for _, score, doc in base[qid] if doc in selected]
            fused = dict(eligible)
            if len(pool) != 100 or len(selected) != 100 or len(eligible) != 100 or fused.keys() != selected:
                raise ValueError(f'Expected identical 100-candidate dense and fused pools for {domain}/{qid}')
            if not all(math.isfinite(score) for score in fused.values()):
                raise ValueError(f'Invalid fusion scores for {domain}/{qid}')
            pools[qid], baselines[qid] = pool, fused

        need = set().union(*map(set, pools.values()))
        texts = {}
        with corpus_path.open(encoding='utf-8') as stream:
            for line in stream:
                if not line.strip():
                    continue
                doc = json.loads(line)
                if doc['id'] in need:
                    texts[doc['id']] = doc['content']
                    if len(texts) == len(need):
                        break
        if texts.keys() != need:
            raise ValueError(f'Candidate IDs missing from {domain} corpus')
        for qid, raw in sorted(by_id.items()):
            pool, fused = pools[qid], baselines[qid]
            top = list(fused)[:10]
            anchor = top[4]
            query = judge.strip_html(raw)
            terms = judge.terms(query)
            spans = {doc: judge.passages(texts[doc], terms)[0] for doc in pool}
            pairs = [{'doc': d, 'incumbent_text': spans[anchor], 'challenger_text': spans[d]} for d in pool if d != anchor]
            rows.append(dict(domain=domain, qid=qid, fold='inference', query=query, top=top, pool=pool,
                             anchor=anchor, base_scores=fused, pairs=pairs))
        sources[domain] = {name: file_sha(path) for name, path in (paths | {'corpus': corpus_path}).items()}
        print(f'Prepared {domain} {len(topics)} topics', flush=True)
    return rows, sources


def rank(row, scores):
    pool = row['pool']
    if set(pool) != scores.keys() or not all(math.isfinite(score) for score in scores.values()):
        raise ValueError(f'Anchor scores do not cover {row["domain"]}/{row["qid"]}')
    original = z(np.array([row['base_scores'][doc] for doc in pool]))
    anchor = z(np.array([scores[doc] for doc in pool]))
    ranked = [pool[i] for i in np.argsort(-(.7*original+.3*anchor), kind='stable')]
    return ranked


def prompt_source_sha(row):
    source = json.dumps([row['query'], row['pairs']], ensure_ascii=False, sort_keys=True).encode()
    return hashlib.sha256(source).hexdigest()


def replay(rows, archive, frozen_archive=None):
    archived = {(r['domain'], r['qid']): r for r in archive['per_query']}
    if len(archived) != len(archive['per_query']):
        raise ValueError('Duplicate identities in replay archive')
    frozen = {(r['domain'], r['qid']): r['frozen_scores'] for r in frozen_archive['per_query']} if frozen_archive else {}
    for row in rows:
        key = row['domain'], row['qid']
        cached = archived[key]
        if cached['anchor'] != row['anchor'] or cached['arms']['base']['ranking'] != row['top']:
            raise ValueError(f'Original anchor or head changed for {row["qid"]}')
        row['document_scores'] = cached['scores']
        ranking = rank(row, cached['scores'])
        if ranking[:10] != cached['arms']['base_plus_anchor30']['ranking']:
            raise ValueError(f'Anchor replay changed the published top ten for {row["qid"]}')
        if frozen_archive:
            archived_docs, archived_base = zip(*frozen[key], strict=True)
            anchored = np.array([cached['scores'][doc] for doc in archived_docs])
            fused = .7*z(np.array(archived_base)) + .3*z(anchored)
            reference = [archived_docs[i] for i in np.argsort(-fused, kind='stable')]
            if reference != ranking:
                raise ValueError(f'Anchor replay changed the archived candidate order for {key}')


def production_score(args, rows):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from run_anchor_with_oom_retry import install_oom_retry

    args.split = 'inference'
    install_oom_retry()
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, local_files_only=True,
                                                 dtype=torch.bfloat16).to('cuda').eval()
    choice = [tokenizer.encode(c, add_special_tokens=False) for c in 'ABC']
    if any(len(tokens) != 1 for tokens in choice):
        raise ValueError('Expected exactly one token per A/B/C choice')
    stats = checkpointed_score(args, model, tokenizer, rows, {'enable_thinking': False}, [t[0] for t in choice])
    assert stats['prompts'] == 198*len(rows)
    return stats


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--data-root', type=Path, required=True)
    cli.add_argument('--domains', choices=judge.DOMAINS, nargs='+', default=judge.DOMAINS)
    for name in ('topics', 'dense', 'base'):
        cli.add_argument(f'--{name}-pattern', required=True, help='A file path with a {domain} placeholder')
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument('--prepare-only', action='store_true')
    mode.add_argument('--replay-anchor-scores', type=Path)
    mode.add_argument('--model', type=Path)
    cli.add_argument('--replay-reference-base', type=Path, help='Archived ordered baseline scores for a 100-position replay check')
    cli.add_argument('--batch-size', type=int, default=12)
    cli.add_argument('--checkpoint-dir', type=Path)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    if len(set(args.domains)) != len(args.domains) or args.batch_size < 1 or args.output.exists():
        cli.error('Use unique domains, a positive batch size and a fresh output')
    if args.model and not args.checkpoint_dir:
        cli.error('Live scoring requires --checkpoint-dir')
    if args.replay_reference_base and not args.replay_anchor_scores:
        cli.error('--replay-reference-base requires --replay-anchor-scores')

    rows, sources = prepare(args)
    fingerprints = [prompt_source_sha(row) for row in rows]
    inference = replay_checks = None
    if args.replay_anchor_scores:
        baseline = load(args.replay_reference_base) if args.replay_reference_base else None
        replay(rows, load(args.replay_anchor_scores), baseline)
        replay_checks = dict(score_archive_sha256=file_sha(args.replay_anchor_scores),
                             matching_top10_queries=len(rows))
        if baseline is not None:
            replay_checks['reference_base_sha256'] = file_sha(args.replay_reference_base)
            replay_checks['matching_candidate_positions'] = sum(len(row['pool']) for row in rows)
    elif args.model:
        inference = production_score(args, rows)
    output = []
    for row, fingerprint in zip(rows, fingerprints, strict=True):
        record = {k: row[k] for k in ('domain', 'qid', 'anchor', 'pool', 'top')}
        record['prompt_source_sha256'] = fingerprint
        if not args.prepare_only:
            record['scores'] = row['document_scores']
            record['blended'] = rank(row, record['scores'])
        output.append(record)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_checkpoint(args.output, dict(per_query=output, sources=sources, inference=inference,
                                      queries=len(output), prompts_per_query=198, domains=args.domains,
                                      replay_checks=replay_checks))
    print(f'Wrote {len(output)} anchor records in {len(args.domains)} domains', flush=True)


if __name__ == '__main__':
    main()
