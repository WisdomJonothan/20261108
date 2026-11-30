"""Freeze dense-only top-ten excerpts without opening external relevance labels."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from audit_rejected_swap_evidence import read_documents
from benchmark_pairwise_replacement_v2 import terms
from replay_independent_evidence_tail import digest, file_digest, read, write
from score_specialist_shortlists import evidence


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('prepared', 'vectors', 'transfer', 'output'):
        cli.add_argument('--'+name, required=True, type=Path)
    args = cli.parse_args()
    if args.output.exists():
        cli.error('Use a fresh output')
    metadata = read(args.prepared/'prepared.json.gz')
    if digest(metadata['queries']) != metadata['query_sha256']:
        raise ValueError('The frozen query manifest changed')
    plan = json.loads((args.transfer/'transfer-plan.json').read_text(encoding='utf-8'))
    dataset = plan['dataset']
    chosen = [i for i, r in enumerate(metadata['queries']) if r['dataset'] == dataset]
    vectors = np.load(args.vectors/'vectors-frozen.npy')
    if vectors.shape != (len(metadata['queries']), 1024):
        raise ValueError('The frozen vector population changed')
    selected = [metadata['queries'][i] for i in chosen]
    if [r['qid'] for r in selected] != [r['qid'] for r in plan['topic_manifest']]:
        raise ValueError('The transfer query order differs from its reserved manifest')
    root = args.transfer/'data/track1_tempo'/dataset
    with (root/'documents.jsonl').open(encoding='utf-8') as stream:
        ids = [json.loads(line)['id'] for line in stream]
    path = args.transfer/'emb'/f'doc_emb_mxbai_{len(ids)}.npy'
    docs = np.load(path, mmap_mode='r')
    import torch

    torch.set_num_threads(3)
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    tensor = torch.from_numpy(np.array(docs, copy=True)).to('cuda')
    with torch.inference_mode():
        queries = torch.from_numpy(vectors[chosen]).to('cuda')
        positions = torch.topk(queries @ tensor.T, 10, dim=-1).indices.cpu().tolist()
    torch.cuda.synchronize()
    seconds = perf_counter()-start
    current = [[ids[j] for j in order] for order in positions]
    corpus = read_documents(root/'documents.jsonl', {d for order in current for d in order})
    rows = [{'domain': r['domain'], 'qid': r['qid'], 'panel': 'external',
             'size': 'external', 'query': r['query'], 'current': order, 'docs': order,
             'excerpts': [evidence(corpus[d], terms(r['query']), 'dispersed') for d in order]}
            for r, order in zip(selected, current)]
    write(args.output, {'dataset': dataset, 'per_query': rows, 'input_sha256': digest(rows),
                        'population': {k: v for k, v in plan.items() if k != 'topic_manifest'},
                        'base_profiles': {'starting_ranker': 'frozen dense top ten',
                                          'query_manifest_sha256': metadata['query_sha256'],
                                          'query_vectors_sha256': file_digest(args.vectors/'vectors-frozen.npy'),
                                          'document_vectors_sha256': file_digest(path),
                                          'document_ids_sha256': digest(ids),
                                          'search_seconds': seconds,
                                          'gpu': torch.cuda.get_device_name(),
                                          'peak_allocated_mib': torch.cuda.max_memory_allocated()/2**20}})
    print('Locked dense-only inputs', dataset, len(rows), digest(rows), flush=True)


if __name__ == '__main__':
    main()
