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


def atomic_packet(path, packet):
    temp = path.with_name(path.name + '.tmp')
    with gzip.open(temp, 'wt', encoding='utf-8', compresslevel=1) as stream:
        json.dump(packet, stream, separators=(',', ':'), allow_nan=False)
    temp.replace(path)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('inputs', 'data-root', 'model', 'output'):
        cli.add_argument('--'+name, type=Path, required=True)
    cli.add_argument('--cache', type=Path)
    cli.add_argument('--checkpoint', type=Path)
    cli.add_argument('--trainable-snapshot', type=Path,
                     help='Restore a lossless cross-fit BF16 snapshot over the original base before FP16 inference')
    cli.add_argument('--gpu-fraction', type=float, default=.35)
    cli.add_argument('--device', choices=('cuda','cpu'), default='cuda',
                     help='CPU uses FP32 for bounded diagnostic runs')
    cli.add_argument('--single-window-full-query', action='store_true',
                     help='Use the full query prefix and exactly one 250-token text window per document')
    cli.add_argument('--retain-window-scores', action='store_true',
                     help='Retain individual logits for aggregation research; existing default caches are unchanged')
    cli.add_argument('--stream-domains', action='store_true',
                     help='Discard previous domains’ raw corpus and window caches when changing datasets')
    cli.add_argument('--time-fresh-queries', action='store_true',
                     help='Measure each complete reranking request with the corpus resident and uncached windows')
    args = cli.parse_args()
    if args.time_fresh_queries and args.cache:
        cli.error('Full-request clocks require uncached model scores')
    if args.output.exists():
        cli.error('Use a fresh output')
    packet = load(args.inputs)
    if digest(packet['rows']) != packet['input_sha256']:
        raise ValueError('The locked CE input rows changed')
    model_hash = hashlib.file_digest((args.model/'model.safetensors').open('rb'), 'sha256').hexdigest()
    base_hash = model_hash
    snapshot_info = None
    if args.trainable_snapshot:
        snapshot_info = json.loads(args.trainable_snapshot.with_suffix('.json').read_text())
        assert snapshot_info['base_sha256'] == base_hash
        model_hash = snapshot_info['full_state_sha256']
    previous = load(args.cache) if args.cache else None
    if previous and previous['new_cost'].get('inference_dtype','float16') != ('float32' if args.device=='cpu' else 'float16'):
        raise ValueError('The cached and requested scoring precision differ')
    if previous and (previous['model_sha256'] != model_hash or
                     previous['query_sha256'] != packet['query_sha256'] or
                     digest(previous['rows']) != previous['row_sha256']):
        raise ValueError('The CE cache model, questions or content changed')
    expected = {'q_mode': 'title', 'q_cap_words': 256, 'q_tokens': 256,
                'window': 250, 'stride': 192, 'max_length': 510, 'pool': 'max', 'batch': 32}
    if args.single_window_full_query:
        expected = expected | {'q_mode': 'full', 'q_cap_words': 0, 'doc_window_limit': 1}
    if args.retain_window_scores:
        expected = expected | {'retain_window_scores': True}
    if previous and previous['recipe'] != expected:
        raise ValueError('The cached CE uses different query/window settings')
    cached = {key(r): r for r in previous['rows']} if previous else {}
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    from lib_reteco import load_corpus
    from run_chunk_rerank import windows_of
    from train_ce import clean_query, compose_query, split_raw_query

    torch.set_num_threads(4)
    use_gpu = args.device == 'cuda'
    device_identity = torch.cuda.get_device_name() if use_gpu else 'CPU FP32, four threads'
    if use_gpu:
        torch.cuda.set_per_process_memory_fraction(args.gpu_fraction)
    def peak_memory():
        return (torch.cuda.max_memory_allocated()/2**20,torch.cuda.max_memory_reserved()/2**20) if use_gpu else (0.,0.)
    begun = perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    inference_dtype = torch.float16 if use_gpu else torch.float32
    load_dtype = torch.bfloat16 if args.trainable_snapshot else inference_dtype
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, torch_dtype=load_dtype, local_files_only=True).eval()
    if args.trainable_snapshot:
        from crossfit_snapshot import restore_snapshot
        assert restore_snapshot(model,base_hash,args.trainable_snapshot) == snapshot_info
        model.to(dtype=inference_dtype)
    model.to(args.device)
    if use_gpu:
        torch.cuda.synchronize()
    loading = perf_counter()-begun
    if use_gpu:
        torch.cuda.reset_peak_memory_stats()
    corpora, window_cache, output = {}, {}, []
    total_sequences, total_tokens, total_padded, forwards, scoring_seconds, preparation_seconds = 0, 0, 0, 0, 0., 0.
    prior_wall = prior_allocated = prior_reserved = 0.
    signature = digest([packet['input_sha256'], packet['query_sha256'], model_hash, expected,
                        previous['row_sha256'] if previous else None, device_identity])
    if args.checkpoint and args.checkpoint.exists():
        saved = load(args.checkpoint)
        assert saved['signature'] == signature and saved['rows_sha256'] == digest(saved['rows'])
        output = saved['rows']
        assert [key(r) for r in output] == [key(r) for r in packet['rows'][:len(output)]]
        total_sequences, total_tokens, total_padded, forwards, scoring_seconds, preparation_seconds = saved['totals']
        prior_wall, saved_loading, prior_allocated, prior_reserved = saved['session_cost']
        loading += saved_loading
        print('Resuming CE after', len(output), 'verified rows', flush=True)
    def document_windows(text):
        if not args.single_window_full_query:
            return windows_of(tokenizer, text, 250, 192)
        prefix = tokenizer(text, add_special_tokens=False, truncation=True, max_length=250)['input_ids']
        return [tokenizer.decode(prefix)]

    for index, row in enumerate(packet['rows']):
        if index < len(output):
            continue
        started = perf_counter()
        dataset = row['dataset']
        if dataset not in corpora:
            if args.stream_domains:
                corpora.clear()
                window_cache.clear()
            ids, texts = load_corpus(args.data_root/dataset)
            corpora[dataset] = dict(zip(ids, texts))
            del ids, texts
        old = cached.get(key(row))
        if args.time_fresh_queries:
            window_cache.clear()
            request_start = perf_counter()
        query_hash = digest(row['query'])
        if old and old['query_sha256'] != query_hash:
            raise ValueError('A cached query text differs')
        book = {d: v for d, v in zip(old['docs'], old['documents'])} if old else {}
        missing = [d for d in row['docs'] if d not in book]
        if len(set(row['docs'])) != len(row['docs']):
            raise ValueError('Repeated candidate document')
        title, body = split_raw_query(row['query'])
        query = compose_query(clean_query(title), clean_query(body), expected['q_mode'], expected['q_cap_words'])
        query = tokenizer.decode(tokenizer(query, add_special_tokens=False,
                                           truncation=True, max_length=256)['input_ids'])
        for doc in row['docs']:
            if doc not in book or 'window_input_lengths' in book[doc]:
                continue
            if (dataset, doc) not in window_cache:
                window_cache[dataset, doc] = document_windows(corpora[dataset][doc])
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
                window_cache[dataset, doc] = document_windows(corpora[dataset][doc])
            chunks = window_cache[dataset, doc]
            spans.append((doc, len(flat), len(flat)+len(chunks)))
            flat.extend(chunks)
        preparation_seconds += perf_counter()-started
        values, real, padded = [], [], []
        if use_gpu:
            torch.cuda.synchronize()
        started = perf_counter()
        with torch.inference_mode():
            for start in range(0, len(flat), 32):
                batch = flat[start:start+32]
                inputs = tokenizer([query]*len(batch), batch, padding=True, truncation=True,
                                   max_length=510, return_tensors='pt')
                real.extend(inputs['attention_mask'].sum(axis=1).tolist())
                padded.extend([inputs['attention_mask'].shape[1]]*len(batch))
                inputs = {k: v.to(args.device) for k, v in inputs.items()}
                scores = model(**inputs).logits.view(-1).float().cpu().tolist()
                if len(scores) != len(batch):
                    raise ValueError('Expected one CE logit per query/window input')
                values.extend(scores)
                forwards += 1
        if use_gpu:
            torch.cuda.synchronize()
        elapsed = perf_counter()-started
        scoring_seconds += elapsed
        for doc, start, end in spans:
            book[doc] = {'score': float(max(values[start:end])), 'model_inputs': end-start,
                         'input_tokens': sum(real[start:end]), 'shared_batch_padded_tokens': sum(padded[start:end]),
                         'window_input_lengths': real[start:end]}
            if args.retain_window_scores:
                book[doc]['window_scores'] = values[start:end]
        output.append({k: row[k] for k in ('dataset', 'domain', 'qid')} |
                      {'query_sha256': query_hash, 'docs': row['docs'],
                       'documents': [book[d] for d in row['docs']], 'new_documents': len(missing),
                       'new_scoring_seconds': elapsed})
        if args.time_fresh_queries:
            output[-1]['resident_request_seconds'] = perf_counter() - request_start
        total_sequences += len(flat)
        total_tokens += sum(real)
        total_padded += sum(padded)
        if args.checkpoint and ((index + 1) % 4 == 0 or index + 1 == len(packet['rows'])):
            allocated,reserved = peak_memory()
            atomic_packet(args.checkpoint, dict(signature=signature, rows=output, rows_sha256=digest(output),
                          totals=[total_sequences, total_tokens, total_padded, forwards, scoring_seconds, preparation_seconds],
                          session_cost=[prior_wall + perf_counter()-begun, loading,
                                        max(prior_allocated, allocated),max(prior_reserved, reserved)]))
        if (index+1) % 8 == 0 or index+1 == len(packet['rows']):
            print('CE union', index+1, '/', len(packet['rows']), 'new windows', total_sequences, flush=True)
    allocated,reserved = peak_memory()
    payload = {'rows': output, 'row_sha256': digest(output), 'query_sha256': packet['query_sha256'],
               'input_sha256': packet['input_sha256'], 'model_sha256': model_hash,
               'recipe': expected,
               'new_cost': {'model_inputs': total_sequences, 'forward_batches': forwards,
                            'input_tokens': total_tokens, 'padded_tokens': total_padded, 'generated_tokens': 0,
                            'scoring_seconds': scoring_seconds, 'loading_seconds': loading,
                            'preparation_seconds': preparation_seconds, 'total_seconds': prior_wall + perf_counter()-begun,
                            'peak_allocated_mib': max(prior_allocated,allocated),
                            'peak_reserved_mib': max(prior_reserved,reserved),
                            'gpu': device_identity if use_gpu else None},
               'inherited_cache': {'row_sha256': previous['row_sha256'], 'new_cost': previous['new_cost']} if previous else None}
    if not use_gpu:
        payload['new_cost'].update(device=device_identity,inference_dtype='float32',cpu_threads=torch.get_num_threads())
    if snapshot_info is not None:
        payload['crossfit_snapshot'] = {k:snapshot_info[k] for k in ('base_sha256','snapshot_sha256','full_state_sha256','dtype')}
    args.output.parent.mkdir(exist_ok=True, parents=True)
    atomic_packet(args.output, payload)
    print('CE cache locked', payload['row_sha256'], flush=True)


if __name__ == '__main__':
    main()
