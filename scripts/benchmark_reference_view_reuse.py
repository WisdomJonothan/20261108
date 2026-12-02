"""Prepare a label-free 13-domain panel and time two schedules for the original 4B checkpoint."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import time


def prepare(repo, root, output):
    from transformers import AutoTokenizer
    from audit_official_consensus_compute import identity, load, sha
    from audit_rejected_swap_evidence import read_documents
    from benchmark_pairwise_replacement_v2 import terms
    from predict_maintained_consensus import archived_dev
    from score_specialist_shortlists import PREFIX, SUFFIX, TEMPORAL_INSTRUCT, evidence
    work = root / 'experiments/official-inference-cost-20261203'
    path = work / 'pointwise-tokenizer'
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    encode = lambda s: tokenizer.encode(s, add_special_tokens=False)
    first, last = encode(PREFIX), encode(SUFFIX)
    queries = {identity(r): r['query'] for r in load(work / 'evidence-reasoner-dev.json')['queries']}
    heads = archived_dev(repo / 'results/analysis')
    rows = []
    for domain in sorted({r['domain'] for r in heads}):
        sample = min((r for r in heads if r['domain'] == domain),
                     key=lambda r: hashlib.sha256(f"reference-view-clock-v1|{domain}|{r['qid']}".encode()).digest())
        docs = sample['docs'][:30]
        corpus = read_documents(root / f'data/track1_tempo/{domain}/documents.jsonl', set(docs))
        q = queries[identity(sample)]
        prefix = f'<Instruct>: {TEMPORAL_INSTRUCT}\n<Query>: {q}\n<Document>: '
        vocab = terms(q)
        inputs = {s: [first + encode(prefix + evidence(corpus[d], vocab, s)) + last for d in docs]
                  for s in ('temporal', 'dispersed')}
        assert all(len(ids) <= 4096 for view in inputs.values() for ids in view)
        rows.append(dict(domain=domain, qid=sample['qid'], docs=docs, inputs=inputs))
    temporary = output.with_suffix(output.suffix + '.partial')
    with gzip.open(temporary, 'wt', encoding='utf8') as f:
        json.dump(dict(rows=rows, tokenizer_sha256=sha(path / 'tokenizer.json')), f, separators=(',', ':'))
    temporary.replace(output)


def measure(inputs, model_path, output):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    with gzip.open(inputs, 'rt', encoding='utf8') as f:
        packet = json.load(f)
    rows = packet['rows']
    assert len(rows) == len({r['domain'] for r in rows}) == 13
    assert hashlib.sha256((model_path / 'tokenizer.json').read_bytes()).hexdigest() == packet['tokenizer_sha256']
    free, cap = torch.cuda.mem_get_info()
    if free < 15 * 1024**3:
        raise RuntimeError(f'Insufficient free space for timing on selected device: {free/1024**3:.2f} GiB')
    torch.cuda.set_per_process_memory_fraction(.56)
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, padding_side='left')
    yes, no = [tokenizer.encode(v, add_special_tokens=False) for v in ('yes', 'no')]
    assert len(yes) == len(no) == 1
    load_start = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.bfloat16, local_files_only=True).to('cuda').eval()
    torch.cuda.synchronize()
    cold = time.perf_counter() - load_start

    def score(sequences, cost):
        scores = []
        for i in range(0, len(sequences), 8):
            part = sequences[i:i+8]
            batch = tokenizer.pad({'input_ids': part}, padding=True, return_tensors='pt').to(model.device)
            logits = model(**batch, use_cache=False, logits_to_keep=1).logits[:, -1, :].float()
            scores.extend((logits[:, yes[0]] - logits[:, no[0]]).cpu().tolist())
            cost.update(forwards=1, prompts=len(part), real_tokens=sum(map(len, part)), padded_tokens=batch.input_ids.numel())
        return scores

    measures = []
    with torch.inference_mode():
        score(rows[0]['inputs']['temporal'][:8], Counter())
        for index, row in enumerate(rows):
            left, right = [row['inputs'][k] for k in ('temporal', 'dispersed')]
            assert len(left) == len(right) == len(set(row['docs'])) == 30
            pair = ('full', 'reuse') if index % 2 == 0 else ('reuse', 'full')
            for policy in (*pair, *reversed(pair)):
                cost = Counter()
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                started = time.perf_counter()
                temporal = score(left, cost)
                needed = [i for i in range(30) if policy == 'full' or left[i] != right[i]]
                dispersed = temporal.copy()
                for i, value in zip(needed, score([right[i] for i in needed], cost), strict=True):
                    dispersed[i] = value
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - started
                measures.append(dict(domain=row['domain'], qid=row['qid'], docs=row['docs'], policy=policy,
                    seconds=elapsed, peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                    peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20, cost=dict(cost),
                    scores=dict(temporal=temporal, dispersed=dispersed)))
            print('Completed', row['domain'], index+1, flush=True)
    hashes = {}
    for path in sorted(model_path.glob('*.safetensors')):
        h = hashlib.sha256()
        with path.open('rb') as f:
            for chunk in iter(lambda: f.read(4*1024*1024), b''):
                h.update(chunk)
        hashes[path.name] = h.hexdigest()
    assert hashes
    result = dict(measures=measures, load_seconds=cold, torch=str(torch.__version__), gpu=torch.cuda.get_device_name(),
                  tokenizer_sha256=packet['tokenizer_sha256'], private_input_file_sha256=hashlib.sha256(inputs.read_bytes()).hexdigest(),
                  initial_free_mib=free/2**20, capacity_mib=cap/2**20,
                  model_files=hashes)
    with gzip.open(output, 'wt', encoding='utf8') as f:
        json.dump(result, f, separators=(',', ':'), allow_nan=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    cmd = parser.add_subparsers(dest='stage', required=True)
    p = cmd.add_parser('prepare')
    p.add_argument('--root', type=Path, default=Path('D:/RETECO'))
    p.add_argument('--repo', type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument('--output', type=Path, required=True)
    run = cmd.add_parser('measure')
    run.add_argument('--inputs', type=Path, required=True)
    run.add_argument('--model', type=Path, required=True)
    run.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.stage == 'prepare':
        prepare(args.repo, args.root, args.output)
    else:
        measure(args.inputs, args.model, args.output)
