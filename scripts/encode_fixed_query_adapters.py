"""Profile frozen query/adaptor inference on an explicit label-free query manifest."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('inputs', 'model', 'output'):
        cli.add_argument('--'+name, type=Path, required=True)
    cli.add_argument('--adapter', action='append', default=[], help='output_name=checkpoint.pt')
    cli.add_argument('--gpu-fraction', type=float, default=.2)
    args = cli.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    with gzip.open(args.inputs, 'rt', encoding='utf-8') as stream:
        raw = json.load(stream)
    rows = [{k: r[k] for k in ('dataset', 'domain', 'qid', 'query')} |
            {'size': r.get('size', 'external')} for r in raw['rows']]
    import torch
    from transformers import AutoModel, AutoTokenizer
    from train_step_query_adapter import PREFIX, install_adapters, reset_adapters, load_adapter, query_vectors

    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(args.gpu_fraction)
    begun = perf_counter()
    model = AutoModel.from_pretrained(args.model, local_files_only=True, torch_dtype=torch.bfloat16,
                                      attn_implementation='sdpa').to('cuda')
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    paths = install_adapters(model)
    reset_adapters(paths)
    encoded = [tokenizer(PREFIX+r['query'], truncation=True, max_length=512) for r in rows]
    setup = perf_counter()-begun
    arrays, profiles, hashes = {}, {}, {}
    arrays['frozen'], profiles['frozen'] = query_vectors(model, tokenizer, encoded, list(range(len(rows))))
    for item in args.adapter:
        name, source = item.split('=', 1)
        if not name or name in arrays:
            raise ValueError('Duplicate or empty adapter name')
        source = Path(source)
        state = torch.load(source, map_location='cpu', weights_only=True)
        load_adapter(paths, state)
        arrays[name], profiles[name] = query_vectors(model, tokenizer, encoded, list(range(len(rows))))
        with source.open('rb') as stream:
            hashes[name] = hashlib.file_digest(stream, 'sha256').hexdigest()
    for name, values in arrays.items():
        np.save(args.output/f'vectors-{name}.npy', values)
    summary = {'queries': [{k: v for k, v in r.items() if k != 'query'} for r in rows],
               'query_sha256': digest(rows), 'source_query_sha256': raw.get('query_sha256'),
               'arms': list(arrays), 'query_profiles': profiles, 'checkpoint_sha256': hashes,
               'gpu': torch.cuda.get_device_name(), 'query_dtype': 'bfloat16', 'setup_seconds': setup}
    (args.output/'summary.json').write_text(json.dumps(summary, indent=2)+'\n', encoding='utf-8')
    print('Encoded and profiled label-free query manifest', len(rows), list(arrays), flush=True)


if __name__ == '__main__':
    main()
