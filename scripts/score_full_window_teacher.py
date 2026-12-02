"""Frozen Qwen specialist over every prepared canonical BGE window."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
from time import perf_counter


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def save(path, value):
    temp = path.with_suffix('.tmp')
    with gzip.open(temp, 'wt', encoding='utf8') as stream:
        json.dump(value, stream, allow_nan=False)
    temp.replace(path)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('inputs', 'model', 'output'):
        cli.add_argument('--'+name, type=Path, required=True)
    cli.add_argument('--smoke', action='store_true')
    a = cli.parse_args()
    if a.output.exists():
        cli.error('Use a new output path')
    with gzip.open(a.inputs, 'rt', encoding='utf8') as stream:
        packet = json.load(stream)
    assert digest(packet['rows']) == packet['sha256']
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.45)
    began = perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(a.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float16,
                 local_files_only=True, attn_implementation='sdpa').eval().to('cuda')
    torch.cuda.synchronize()
    loading = perf_counter()-began
    hashes = {}
    for path in sorted(a.model.glob('*.safetensors')):
        with path.open('rb') as stream:
            hashes[path.name] = hashlib.file_digest(stream, 'sha256').hexdigest()
    prefix = '<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n'
    suffix = '<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
    pref = tokenizer.encode(prefix, add_special_tokens=False)
    suff = tokenizer.encode(suffix, add_special_tokens=False)
    no, yes = [tokenizer.convert_tokens_to_ids(s) for s in ('no', 'yes')]
    assert no != yes and no is not None and yes is not None
    rows = []
    clock = dict(inputs=0, input_tokens=0, padded_tokens=0, forward_batches=0, generated_tokens=0, scoring_seconds=0.)
    torch.cuda.reset_peak_memory_stats()
    checkpoint = a.output.with_suffix('.progress.json.gz')
    if checkpoint.exists():
        with gzip.open(checkpoint, 'rt', encoding='utf8') as stream:
            saved = json.load(stream)
        assert saved['input_sha256'] == packet['sha256'] and saved['model_hashes'] == hashes
        rows, clock = saved['rows'], saved['cost']
        assert digest(rows) == saved['rows_sha256']
    for r in packet['rows'][len(rows):]:
        result = {k: r[k] for k in ('domain', 'cohort', 'qid', 'dense')}
        result['documents'] = []
        for doc in r['documents'][:1] if a.smoke else r['documents']:
            windows = doc['windows'][:1] if a.smoke else doc['windows']
            scores = {}
            for arm in ('title', 'full'):
                query_ids = tokenizer.encode(r[arm], add_special_tokens=False)
                if arm == 'full' and len(query_ids) > 1024:
                    query_ids = query_ids[:512]+query_ids[-512:]
                query = tokenizer.decode(query_ids)
                logits = []
                for window in windows:
                    body = '<Instruct>: Given a web search query, retrieve relevant passages that answer the query\n<Query>: '+query+'\n<Document>: '+window
                    ids = pref+tokenizer.encode(body, add_special_tokens=False)+suff
                    if len(ids) > 2560:
                        raise ValueError('Window exceeds registered prompt budget; do not truncate its evidence silently')
                    encoded = torch.tensor([ids], device='cuda')
                    torch.cuda.synchronize()
                    tick = perf_counter()
                    with torch.inference_mode():
                        out = model(input_ids=encoded, attention_mask=torch.ones_like(encoded), use_cache=False,
                                    logits_to_keep=1).logits[0, -1, [no, yes]].float()
                    torch.cuda.synchronize()
                    clock['scoring_seconds'] += perf_counter()-tick
                    logits.append(float((out[1]-out[0]).item()))
                    clock['inputs'] += 1
                    clock['forward_batches'] += 1
                    clock['input_tokens'] += len(ids)
                    clock['padded_tokens'] += len(ids)
                scores[arm] = dict(window_logits=logits, max_logit=max(logits))
            result['documents'].append(dict(id=doc['id'], scores=scores))
        rows.append(result)
        value = dict(rows=rows, rows_sha256=digest(rows), input_sha256=packet['sha256'], model_hashes=hashes,
                     cost=clock, loading_seconds=loading, gpu=torch.cuda.get_device_name(), smoke=a.smoke,
                     peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                     peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
                     total_process_seconds=perf_counter()-began)
        save(checkpoint, value)
        print('Scored', len(rows), '/', len(packet['rows']), 'inputs', clock['inputs'], flush=True)
        if a.smoke:
            break
    save(a.output, value)


if __name__ == '__main__':
    main()
