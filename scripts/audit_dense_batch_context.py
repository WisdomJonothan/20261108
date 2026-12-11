"""Separate original batch membership from padding and tensor shape in dense replay."""

import argparse
import gc
import json
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer
import transformers

import run_dense_bge
import run_dense_generic
from lib_reteco import read_trec_run
from score_anchor_inference import file_sha, load, write_checkpoint


METHODS = ('mxbai', 'bge')
PREFIX = 'Represent this sentence for searching relevant passages: '
BATCH = 16
LIMIT = 512


def topics(path, target):
    with path.open(encoding='utf-8') as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    position, = [i for i,row in enumerate(rows) if row['id'] == target]
    start = (position // BATCH) * BATCH
    return [PREFIX+row['query'] for row in rows[start:start+BATCH]], position-start


def compare(matrix, ids, embedding, old):
    sims = matrix @ torch.from_numpy(embedding).to('cuda')
    values, indices = torch.topk(sims, 1000)
    new = {ids[i]: float(f'{v:.6f}') for i,v in zip(indices.tolist(), values.tolist(), strict=True)}
    order = list(new)
    if len(old) != 1000 or len(order) != 1000:
        raise ValueError('Each ranking must contain 1,000 distinct results')
    return {'positions': sum(doc == old_doc for doc, (_,_,old_doc) in zip(order, old, strict=True)),
            'scores': sum(doc in new and new[doc] == score for _,score,doc in old),
            'matching_top10': len(set(order[:10]) & {d for _,_,d in old[:10]}),
            'top100_sha256': json_digest(sorted(order[:100])),
            'first_100_order_digest': json_digest(order[:100])}


def json_digest(value):
    return sha256(json.dumps(value, separators=(',', ':'), ensure_ascii=False).encode()).hexdigest()


def replay_encoder(args, method, samples, inventory, checksums, archive_runs, report):
    model_path = args.root/'models'/('mxbai-embed-large-v1' if method == 'mxbai' else 'bge-base-en-v1.5')
    if any(file_sha(model_path/name) != digest for name,digest in checksums[method].items()):
        raise ValueError(f'{method} checkpoint differs from the original rehearsal')
    model = AutoModel.from_pretrained(model_path, local_files_only=True).eval().to('cuda').half()
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    if tokenizer.padding_side != 'right':
        raise ValueError('Shape-only matching assumes the archived right-padding recipe')
    results = report['streams'][method]
    for domain, q in samples:
        corpus_dir = args.root/'data'/'track1_tempo'/domain
        corpus = corpus_dir/'documents.jsonl'
        index = args.root/'emb'/inventory[domain][method]['file']
        if file_sha(index) != inventory[domain][method]['sha256'] or file_sha(corpus) != inventory[domain]['corpus_sha256']:
            raise ValueError(f'Index or corpus differs from audited input for {domain}')
        with corpus.open(encoding='utf-8') as stream:
            ids = [json.loads(line)['id'] for line in stream if line.strip()]
        matrix = torch.from_numpy(np.load(index, mmap_mode='c')).to('cuda')
        batch, chosen = topics(corpus_dir/'examples_dev.jsonl',q)
        if method == 'mxbai':
            batch = [query[:LIMIT*100] for query in batch]
        lengths = [len(tokens) for tokens in tokenizer(batch, truncation=True, max_length=LIMIT)['input_ids']]
        width = max(lengths)
        focus = batch[chosen]

        def padded(sentences, **kwargs):
            return tokenizer(sentences, truncation=True, max_length=width, padding='max_length',
                             return_tensors=kwargs['return_tensors'])

        archive = archive_runs/f'dense_{method}_{domain}_dev.trec'
        old = read_trec_run(archive)[q]
        row = {'qid': q, 'batch_size': len(batch), 'target_index': chosen, 'target_tokens': lengths[chosen],
               'width': width, 'archive_sha256': file_sha(archive), 'variants': {}}
        for name, text, tok, i, actual_tokens, padded_tokens in (
                ('singleton',[focus],tokenizer,0,lengths[chosen],lengths[chosen]),
                ('archived_batch',batch,tokenizer,chosen,sum(lengths),len(batch)*width),
                ('same_shape',[focus]*len(batch),padded,chosen,len(batch)*lengths[chosen],len(batch)*width)):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            started = perf_counter()
            arguments = (text,model,tok,'cuda',BATCH,LIMIT)
            if method == 'mxbai':
                embedding = run_dense_generic.encode(*arguments,'mean',name)[i]
            else:
                embedding = run_dense_bge.encode(*arguments,name)[i]
            values = compare(matrix,ids,embedding,old)
            torch.cuda.synchronize()
            row['variants'][name] = values | {'seconds': perf_counter()-started,'input_tokens':actual_tokens,
                                              'padded_tokens':padded_tokens,'peak_mib':torch.cuda.max_memory_allocated()/2**20}
        results[domain] = row
        print(method,domain,{a:r['positions'] for a,r in row['variants'].items()},flush=True)
        write_checkpoint(args.output,report)
        del matrix
    del model
    gc.collect()
    torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('root','analysis','archive-runs','output'):
        parser.add_argument(f'--{name}',type=Path,required=True)
    args = parser.parse_args()
    if args.output.exists() or not torch.cuda.is_available():
        parser.error('Use a fresh output path and CUDA')
    samples = load(args.analysis/'anchor_pinned_8b_input_lock_20261211.json')['sample_ids']
    previous = load(args.analysis/'maintained_upstream_all_domains_20261211.json')
    inventory = load(args.analysis/'maintained_index_inventory_20261211.json')['domains']
    report = {'qrels_read': False, 'device': torch.cuda.get_device_name(), 'torch':torch.__version__,
              'transformers':transformers.__version__, 'streams': {method:{} for method in METHODS}}
    for method in METHODS:
        replay_encoder(args,method,samples,inventory,previous['model_sha256'],args.archive_runs,report)


if __name__ == '__main__':
    main()
