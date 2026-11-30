"""Score a shared candidate union with the unchanged canonical BGE window recipe."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np


def load(path):
    with gzip.open(path, 'rt', encoding='utf-8') as stream:
        return json.load(stream)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def key(row):
    return row['dataset'], row['domain'], row['qid']


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('inputs', 'data-root', 'model', 'output'):
        cli.add_argument('--'+name, type=Path, required=True)
    cli.add_argument('--cache', type=Path)
    cli.add_argument('--gpu-fraction', type=float, default=.35)
    args = cli.parse_args()
    if args.output.exists():
        cli.error('Use a fresh output')
    packet = load(args.inputs)
    if digest(packet['rows']) != packet['input_sha256']:
        raise ValueError('The locked CE input rows changed')
    model_hash = hashlib.file_digest((args.model/'model.safetensors').open('rb'), 'sha256').hexdigest()
    previous = load(args.cache) if args.cache else None
    if previous and (previous['model_sha256'] != model_hash or
                     previous['query_sha256'] != packet['query_sha256'] or
                     digest(previous['rows']) != previous['row_sha256']):
        raise ValueError('The CE cache model, questions or content changed')
    expected = {'q_mode': 'title', 'q_cap_words': 256, 'q_tokens': 256,
                'window': 250, 'stride': 192, 'max_length': 510, 'pool': 'max', 'batch': 32}
    if previous and previous['recipe'] != expected:
        raise ValueError('The cached CE uses different query/window settings')
    cached = {key(r): r for r in previous['rows']} if previous else {}
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    from lib_reteco import load_corpus
    from run_chunk_rerank import windows_of
    from train_ce import clean_query, compose_query, split_raw_query

    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(args.gpu_fraction)
    begun = perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, torch_dtype=torch.float16, local_files_only=True).eval().to('cuda')
    torch.cuda.synchronize()
    loading = perf_counter()-begun
    torch.cuda.reset_peak_memory_stats()
    corpora, window_cache, output = {}, {}, []
    total_sequences, total_tokens, total_padded, forwards, scoring_seconds, preparation_seconds = 0, 0, 0, 0, 0., 0.
    for index, row in enumerate(packet['rows']):
        started = perf_counter()
        dataset = row['dataset']
        if dataset not in corpora:
            ids, texts = load_corpus(args.data_root/dataset)
            corpora[dataset] = dict(zip(ids, texts))
        old = cached.get(key(row))
        query_hash = digest(row['query'])
        if old and old['query_sha256'] != query_hash:
            raise ValueError('A cached query text differs')
        book = {d: v for d, v in zip(old['docs'], old['documents'])} if old else {}
        missing = [d for d in row['docs'] if d not in book]
        if len(set(row['docs'])) != len(row['docs']):
            raise ValueError('Repeated candidate document')
        title, body = split_raw_query(row['query'])
        query = compose_query(clean_query(title), clean_query(body), 'title', 256)
        query = tokenizer.decode(tokenizer(query, add_special_tokens=False,
                                           truncation=True, max_length=256)['input_ids'])
        for doc in row['docs']:
            if doc not in book or 'window_input_lengths' in book[doc]:
                continue
            if (dataset, doc) not in window_cache:
                window_cache[dataset, doc] = windows_of(tokenizer, corpora[dataset][doc], 250, 192)
            chunks = window_cache[dataset, doc]
            encoded = tokenizer([query]*len(chunks), chunks, padding=False, truncation=True, max_length=510)
            lengths = [len(ids) for ids in encoded['input_ids']]
            if len(lengths) != book[doc]['model_inputs'] or sum(lengths) != book[doc]['input_tokens']:
                raise ValueError('Reconstructed canonical input lengths differ from the CE cache')
            book[doc] = book[doc] | {'window_input_lengths': lengths}
        flat, spans = [], []
        for doc in missing:
            if doc not in corpora[dataset]:
                raise ValueError('A candidate document is missing from the corpus')
            if (dataset, doc) not in window_cache:
                window_cache[dataset, doc] = windows_of(tokenizer, corpora[dataset][doc], 250, 192)
            chunks = window_cache[dataset, doc]
            spans.append((doc, len(flat), len(flat)+len(chunks)))
            flat.extend(chunks)
        preparation_seconds += perf_counter()-started
        values, real, padded = [], [], []
        torch.cuda.synchronize()
        started = perf_counter()
        with torch.inference_mode():
            for start in range(0, len(flat), 32):
                batch = flat[start:start+32]
                inputs = tokenizer([query]*len(batch), batch, padding=True, truncation=True,
                                   max_length=510, return_tensors='pt')
                real.extend(inputs['attention_mask'].sum(axis=1).tolist())
                padded.extend([inputs['attention_mask'].shape[1]]*len(batch))
                inputs = {k: v.to('cuda') for k, v in inputs.items()}
                scores = model(**inputs).logits.view(-1).float().cpu().tolist()
                if len(scores) != len(batch):
                    raise ValueError('Expected one CE logit per query/window input')
                values.extend(scores)
                forwards += 1
        torch.cuda.synchronize()
        elapsed = perf_counter()-started
        scoring_seconds += elapsed
        for doc, start, end in spans:
            book[doc] = {'score': float(max(values[start:end])), 'model_inputs': end-start,
                         'input_tokens': sum(real[start:end]), 'shared_batch_padded_tokens': sum(padded[start:end]),
                         'window_input_lengths': real[start:end]}
        output.append({k: row[k] for k in ('dataset', 'domain', 'qid')} |
                      {'query_sha256': query_hash, 'docs': row['docs'],
                       'documents': [book[d] for d in row['docs']], 'new_documents': len(missing),
                       'new_scoring_seconds': elapsed})
        total_sequences += len(flat)
        total_tokens += sum(real)
        total_padded += sum(padded)
        if (index+1) % 8 == 0 or index+1 == len(packet['rows']):
            print('CE union', index+1, '/', len(packet['rows']), 'new windows', total_sequences, flush=True)
    payload = {'rows': output, 'row_sha256': digest(output), 'query_sha256': packet['query_sha256'],
               'input_sha256': packet['input_sha256'], 'model_sha256': model_hash,
               'recipe': {'q_mode': 'title', 'q_cap_words': 256, 'q_tokens': 256,
                          'window': 250, 'stride': 192, 'max_length': 510, 'pool': 'max', 'batch': 32},
               'new_cost': {'model_inputs': total_sequences, 'forward_batches': forwards,
                            'input_tokens': total_tokens, 'padded_tokens': total_padded, 'generated_tokens': 0,
                            'scoring_seconds': scoring_seconds, 'loading_seconds': loading,
                            'preparation_seconds': preparation_seconds, 'total_seconds': perf_counter()-begun,
                            'peak_allocated_mib': torch.cuda.max_memory_allocated()/2**20,
                            'peak_reserved_mib': torch.cuda.max_memory_reserved()/2**20,
                            'gpu': torch.cuda.get_device_name()},
               'inherited_cache': {'row_sha256': previous['row_sha256'], 'new_cost': previous['new_cost']} if previous else None}
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with gzip.open(args.output, 'wt', encoding='utf-8', compresslevel=1) as stream:
        json.dump(payload, stream, separators=(',', ':'), allow_nan=False)
    print('CE cache locked', payload['row_sha256'], flush=True)


if __name__ == '__main__':
    main()
