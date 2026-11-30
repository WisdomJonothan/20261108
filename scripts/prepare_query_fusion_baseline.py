"""Freeze fresh external dense top-100 inputs for the unchanged paper reranker."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('prepared', 'vectors', 'output'):
        cli.add_argument('--'+name, type=Path, required=True)
    cli.add_argument('--transfer', type=Path, nargs=2, required=True)
    args = cli.parse_args()
    if args.output.exists():
        cli.error('Use a fresh output')
    with gzip.open(args.prepared/'prepared.json.gz', 'rt', encoding='utf-8') as stream:
        prepared = json.load(stream)
    metadata = json.loads((args.vectors/'summary.json').read_text(encoding='utf-8'))
    if metadata['query_sha256'] != prepared['query_sha256']:
        raise ValueError('The frozen query vectors use another manifest')
    vectors = np.load(args.vectors/'vectors-frozen.npy')
    import torch
    torch.set_num_threads(3)
    rows = []
    for transfer in args.transfer:
        plan = json.loads((transfer/'transfer-plan.json').read_text(encoding='utf-8'))
        dataset = plan['dataset']
        selected = [i for i, row in enumerate(prepared['queries']) if row['dataset'] == dataset]
        with (transfer/'data/track1_tempo'/dataset/'documents.jsonl').open(encoding='utf-8') as stream:
            ids = [json.loads(line)['id'] for line in stream]
        matrix = np.load(transfer/'emb'/f'doc_emb_mxbai_{len(ids)}.npy')
        docs = torch.from_numpy(matrix).to('cuda')
        with torch.inference_mode():
            for start in range(0, len(selected), 32):
                batch = selected[start:start+32]
                scores, indices = torch.topk(torch.from_numpy(vectors[batch]).to('cuda') @ docs.T, 100, dim=-1)
                for i, positions, values in zip(batch, indices.cpu().tolist(), scores.cpu().tolist()):
                    row = prepared['queries'][i]
                    order = [ids[j] for j in positions]
                    rows.append({k: row[k] for k in ('dataset', 'domain', 'qid', 'query')} |
                                {'docs': order, 'candidate_sets': {'frozen': order},
                                 'dense_scores': {'frozen': values}})
        del docs
        torch.cuda.empty_cache()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with gzip.open(args.output, 'wt', encoding='utf-8', compresslevel=1) as stream:
        json.dump({'rows': rows, 'input_sha256': digest(rows), 'query_sha256': metadata['query_sha256']},
                  stream, separators=(',', ':'))
    print('Frozen baseline fusion inputs', len(rows), digest(rows), flush=True)


if __name__ == '__main__':
    main()
