"""Rehearse the maintained upstream pipeline on one frozen, relabeled topic per domain."""

import argparse
import gc
import json
import os
import sys
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

import torch

import fuse_scores
import run_chunk_rerank
import run_dense_bge
import run_dense_generic
import score_anchor_inference as anchor
import score_full_ce_inference
from lib_reteco import read_trec_run


ARCHIVE = {
    'mxbai': 'dense_mxbai_{domain}_dev.trec',
    'bge': 'dense_bge_{domain}_dev.trec',
    'title_ce': 'rerank_sft_e2bc_{domain}_dev.trec',
    'base': 'sub_sft_e2bc_{domain}_dev.trec',
    'full_ce': 'fusion100_full_ce_s17_20261115_{domain}_dev_ce.trec',
}


def run(entry, *arguments):
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    with patch.object(sys, 'argv', [entry.__module__, *map(str, arguments)]):
        entry()
    torch.cuda.synchronize()
    return {'elapsed_seconds': perf_counter() - start,
            'peak_allocated_mib': torch.cuda.max_memory_allocated() / 2**20,
            'peak_reserved_mib': torch.cuda.max_memory_reserved() / 2**20}


def compare(current, archived, qid, archived_id, limit):
    old = read_trec_run(archived)[archived_id][:limit]
    new = read_trec_run(current)[qid][:limit]
    expected, observed = ({doc: score for _, score, doc in rows} for rows in (old, new))
    if len(expected) != limit or len(observed) != limit:
        raise ValueError(f'Expected {limit} distinct results in {current.name}')
    shared = expected.keys() & observed.keys()
    return {'positions': limit, 'matched_positions': sum(a[2] == b[2] for a, b in zip(old, new, strict=True)),
            'matched_top10_members': len({r[2] for r in old[:10]} & {r[2] for r in new[:10]}),
            'shared_documents': len(shared),
            'matched_exported_scores': sum(expected[doc] == observed[doc] for doc in shared),
            'max_score_difference': max((abs(expected[d] - observed[d]) for d in shared), default=None),
            'archived_sha256': anchor.file_sha(archived), 'new_sha256': anchor.file_sha(current)}


def rehearse(args, domain, archived_id, inventory, models, archive):
    folder = args.work / domain
    folder.mkdir()
    source = args.root / 'data' / 'track1_tempo' / domain
    corpus = source / 'documents.jsonl'
    emb = args.root / 'emb'
    if anchor.file_sha(corpus) != inventory['corpus_sha256']:
        raise ValueError(f'Corpus digest mismatch for {domain}')
    if anchor.file_sha(emb / inventory['bge']['file']) != inventory['bge']['sha256']:
        raise ValueError(f'BGE index digest mismatch for {domain}')
    os.link(corpus, folder / corpus.name)
    with (source / 'examples_dev.jsonl').open(encoding='utf-8') as stream:
        text = next(row['query'] for row in map(json.loads, stream) if row['id'] == archived_id)
    qid = f'rehearsal-{domain}'
    topics, old_topics = folder / 'examples_test.jsonl', folder / 'archived-topic.jsonl'
    for path, topic in ((topics, qid), (old_topics, archived_id)):
        path.write_text(json.dumps({'id': topic, 'query': text}, ensure_ascii=False) + '\n', encoding='utf-8')

    fresh = {name: folder / f'{name}.trec' for name in ARCHIVE}
    common = ('--index-data', folder, '--split', 'test', '--examples', topics, '--work', emb)
    costs = {}
    costs['mxbai'] = run(run_dense_generic.main, *common, '--model', models['mxbai'], '--tag', 'mxbai',
                        '--pooling', 'mean', '--dtype', 'fp16', '--index-sha256', inventory['mxbai']['sha256'],
                        '--query-prefix', 'Represent this sentence for searching relevant passages: ',
                        '--out', fresh['mxbai'], '--meta', folder / 'mxbai.json')
    costs['bge'] = run(run_dense_bge.main, *common, '--model', models['bge'], '--require-cache',
                      '--out', fresh['bge'], '--meta', folder / 'bge.json')
    costs['title_ce'] = run(run_chunk_rerank.main, '--data-root', args.work, '--domain', domain,
                           '--split', 'test', '--examples', topics, '--run', fresh['mxbai'],
                           '--model', models['title_ce'], '--k', 100, '--q-mode', 'title', '--q-cap', 256,
                           '--win', 250, '--stride', 192, '--pool', 'max', '--batch', 32,
                           '--out', fresh['title_ce'], '--meta', folder / 'title_ce.json')
    costs['base'] = run(fuse_scores.main, '--run-a', fresh['mxbai'], '--run-b', fresh['title_ce'],
                       '--norm', 'z', '--wa', 1, '--wb', 1, '--out', fresh['base'], '--json', folder / 'base.json')
    costs['full_ce'] = run(score_full_ce_inference.main, '--topics', topics, '--corpus', folder / corpus.name,
                          '--dense', fresh['mxbai'], '--model', models['full_ce'], '--out', fresh['full_ce'],
                          '--audit', folder / 'full_ce.json')
    prepared = []
    for path, runs in ((old_topics, archive), (topics, fresh)):
        rows, _ = anchor.prepare(SimpleNamespace(domains=[domain], data_root=args.work, topics_pattern=str(path),
                                                 dense_pattern=str(runs['mxbai']), base_pattern=str(runs['base'])))
        prepared.append(rows[0])
    old, new = prepared
    return {'domain': domain, 'archived_topic_id': archived_id, 'new_topic_id': qid, 'costs': costs,
            'comparisons': {name: compare(fresh[name], archive[name], qid, archived_id,
                                          1000 if name in ('mxbai', 'bge') else 100) for name in ARCHIVE},
            'same_anchor': new['anchor'] == old['anchor'], 'anchor': new['anchor'],
            'anchor_pool_size': len(new['pool']), 'same_anchor_pool': set(old['pool']) == set(new['pool']),
            'archive_anchor_prompt_sha256': anchor.prompt_source_sha(old),
            'new_anchor_prompt_sha256': anchor.prompt_source_sha(new)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'work', 'analysis'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    parser.add_argument('--archive-runs', type=Path, nargs='+', required=True)
    parser.add_argument('--domains', nargs='+')
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error('This archive check expects GPU inference')
    samples = dict(anchor.load(args.analysis / 'anchor_pinned_8b_input_lock_20261211.json')['sample_ids'])
    domains = args.domains or sorted(samples)
    if len(domains) != len(set(domains)) or set(domains) - samples.keys():
        parser.error('Select distinct domains in the frozen sample')
    archives = {}
    for domain in domains:
        archives[domain] = {}
        for name, pattern in ARCHIVE.items():
            filename = pattern.format(domain=domain)
            paths = [directory / filename for directory in args.archive_runs]
            match = next((path for path in paths if path.is_file()), None)
            if match is None:
                parser.error(f'Cannot locate archived run {filename}')
            archives[domain][name] = match
    inventory = anchor.load(args.analysis / 'maintained_index_inventory_20261211.json')['domains']
    models = {'mxbai': args.root / 'models' / 'mxbai-embed-large-v1',
              'bge': args.root / 'models' / 'bge-base-en-v1.5',
              'title_ce': args.root / 'results/ce_ft/v2m3_pool8_e2/best',
              'full_ce': args.root / 'results/ce_ft/fusion100_full_ce_s17_20261115/best'}
    expected = anchor.load(args.analysis / 'maintained_upstream_iota_20261211.json')['model_sha256']
    bge = anchor.load(args.analysis / 'maintained_bge_fresh_topics_20261211.json')['sha256']
    expected['bge'] = {'model.safetensors': bge['checkpoint'], 'tokenizer.json': bge['tokenizer']}
    for stage, hashes in expected.items():
        if any(anchor.file_sha(models[stage] / name) != digest for name, digest in hashes.items()):
            raise ValueError(f'{stage} checkpoint differs from the IOTA rehearsal')
    args.work.mkdir(parents=True)
    results = {'qrels_read': False, 'device': torch.cuda.get_device_name(), 'model_sha256': expected, 'domains': {}}
    for domain in domains:
        print(f'Starting {domain}', flush=True)
        try:
            result = rehearse(args, domain, samples[domain], inventory[domain], models, archives[domain])
        except (OSError, RuntimeError, ValueError, MemoryError, KeyError, StopIteration, SystemExit) as error:
            result = {'error': str(error)}
            print(f'{domain} failed: {error}', flush=True)
        results['domains'][domain] = result
        anchor.write_checkpoint(args.work / 'results.json', results)
    if any('error' in result for result in results['domains'].values()):
        raise SystemExit('One or more domains failed; completed rows are available in results.json')


if __name__ == '__main__':
    main()
