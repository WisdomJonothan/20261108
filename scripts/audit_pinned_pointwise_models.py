"""Lock and replay the two official Qwen pointwise stages without qrels."""

import argparse
from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path
from time import perf_counter


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    if path.suffix == '.gz':
        with gzip.open(path, 'rt', encoding='utf-8') as stream:
            return json.load(stream)
    return json.loads(path.read_bytes())


def write(path, record):
    if path.exists():
        raise FileExistsError(path)
    staged = path.with_suffix(path.suffix+'.partial')
    if path.suffix == '.gz':
        with gzip.open(staged, 'wt', encoding='utf-8') as stream:
            json.dump(record, stream, separators=(',', ':'), allow_nan=False)
    else:
        staged.write_text(json.dumps(record, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    staged.replace(path)


def key(row):
    return row['domain'], row['qid']


def inputs_4b(source, archive):
    historical = read(archive/'reference_view_clock_20261203.json.gz')['hardware_traces']
    if sha(source) != historical['private_input_file_sha256']:
        raise ValueError('Use the original 13-domain reference-view packet')
    packet = read(source)
    scores = {}
    for row in historical['measures']:
        if row['policy'] == 'full':
            if key(row) in scores and scores[key(row)]['scores'] != row['scores']:
                raise ValueError('Earlier full-schedule repeats do not agree')
            scores[key(row)] = row
    rows = packet['rows']
    if len(rows) != 13 or len({r['domain'] for r in rows}) != 13 or set(map(key, rows)) != scores.keys():
        raise ValueError('Unexpected fixed 4B questions')
    for row in rows:
        prior = scores[key(row)]
        if row['docs'] != prior['docs'] or len(row['docs']) != 30:
            raise ValueError('Candidate order differs from the original reference benchmark')
        row['archived_scores'] = prior['scores']
    return rows


def inputs_8b(source, root, archive, tokenizer_path):
    from transformers import AutoTokenizer

    from audit_rejected_swap_evidence import read_documents
    from benchmark_pairwise_replacement_v2 import terms
    from predict_maintained_consensus import archived_dev
    from score_specialist_shortlists import PREFIX, SUFFIX, TEMPORAL_INSTRUCT, evidence

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True)
    encode = lambda value: tokenizer.encode(value, add_special_tokens=False)
    leading, trailing = encode(PREFIX), encode(SUFFIX)
    queries = {key(r): r['query'] for r in read(source)['queries']}
    grouped = defaultdict(list)
    for row in archived_dev(archive):
        grouped[row['domain']].append(row)
    selected = read(archive/'yuanbao_recovery_sample_20261211.json')
    if selected['reference_sha256'] != sha(archive/'reasoner_candidate_official_scores_20261126.tar.gz'):
        raise ValueError('The wide candidate save does not match the frozen pair sample')
    ledger = {key(r): r['tokens_by_stage']['pointwise_8b'] for r in read(archive/'official_llm_path_cost_20261203.json')['per_query']}
    result = []
    for specification in selected['pairs']:
        d, i = specification['domain'], specification['source_topic_offset']
        rows = grouped[d][i:i+2]
        if i % 2 or [r['qid'] for r in rows] != specification['qid']:
            raise ValueError(f'Wide sample identity differs for {d}')
        source_text = read_documents(root/d/'documents.jsonl', {doc for r in rows for doc in r['docs']})
        for row in rows:
            topic = queries[key(row)]
            vocab = terms(topic)
            prefix = f'<Instruct>: {TEMPORAL_INSTRUCT}\n<Query>: {topic}\n<Document>: '
            docs = row['docs']
            encoded = [leading+encode(prefix+evidence(source_text[doc], vocab, 'dispersed'))+trailing for doc in docs]
            count = sum(map(len, encoded))
            if count != ledger[key(row)] or any(len(seq)>4096 for seq in encoded) or list(row['pointwise_8b']) != docs:
                raise ValueError(f'Archived 8B input workload or order differs for {key(row)}')
            result.append(dict(domain=d, qid=row['qid'], docs=docs, inputs={'dispersed':encoded},
                               archived_scores={'dispersed': [row['pointwise_8b'][doc] for doc in docs]}))
    if len(result) != 26 or len({r['domain'] for r in result}) != 13:
        raise ValueError('Expected two frozen wide queries per domain')
    return result


def prepare(args):
    lock = read(args.checkpoint_lock)['models'][args.variant]
    if args.variant=='4b':
        rows = inputs_4b(args.source, args.archive_dir)
        if read(args.source)['tokenizer_sha256'] != lock['files']['tokenizer.json']['sha256']:
            raise ValueError('4B packet uses a different tokenizer')
    else:
        for name in ('tokenizer.json','tokenizer_config.json'):
            if sha(args.tokenizer/name) != lock['files'][name]['sha256']:
                raise ValueError(f'8B tokenizer file differs: {name}')
        rows = inputs_8b(args.source, args.data_root, args.archive_dir, args.tokenizer)
    write(args.output, dict(variant=args.variant, checkpoint_lock_sha256=sha(args.checkpoint_lock), rows=rows))
    measures = {view: dict(prompts=sum(len(r['inputs'][view]) for r in rows),
                           tokens=sum(sum(map(len,r['inputs'][view])) for r in rows)) for view in rows[0]['inputs']}
    write(args.input_lock, dict(variant=args.variant, queries=len(rows), views=measures,
                               packet_sha256=sha(args.output), source_sha256=sha(args.source),
                               checkpoint_lock_sha256=sha(args.checkpoint_lock)))
    print(args.variant, len(rows), measures, flush=True)


def infer(args):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    packet, inputs = read(args.source), read(args.input_lock)
    if (sha(args.source) != inputs['packet_sha256'] or sha(args.checkpoint_lock) != inputs['checkpoint_lock_sha256']
            or packet['checkpoint_lock_sha256'] != inputs['checkpoint_lock_sha256']
            or packet['variant'] != args.variant or inputs['variant'] != args.variant):
        raise ValueError('Pointwise sample or checkpoint lock differs')
    release = read(args.checkpoint_lock)['models'][args.variant]
    for name, expected in release['files'].items():
        path = args.model/name
        if path.stat().st_size != expected['bytes'] or sha(path) != expected['sha256']:
            raise ValueError(f'Pointwise checkpoint differs: {name}')
    batch_size = 8 if args.variant=='4b' else 6
    t0 = perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(args.model, padding_side='left', local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16, local_files_only=True).to('cuda').eval()
    yes, no = [tokenizer.encode(choice, add_special_tokens=False) for choice in ('yes','no')]
    if len(yes) != 1 or len(no) != 1 or yes == no:
        raise ValueError('Pointwise yes/no tokens differ')
    torch.cuda.synchronize()
    cold = perf_counter()-t0
    costs, groups = {}, defaultdict(list)
    results = [dict(domain=r['domain'],qid=r['qid'],docs=r['docs'],scores={}) for r in packet['rows']]
    for i,row in enumerate(packet['rows']):
        groups[row['domain']].append((i,row))
    for view in packet['rows'][0]['inputs']:
        torch.cuda.reset_peak_memory_stats()
        started = perf_counter()
        cost = dict(prompts=0,tokens=0,padded_tokens=0,batches=0)
        with torch.inference_mode():
            for group in groups.values():
                flat = [seq for _,r in group for seq in r['inputs'][view]]
                scores = []
                for first in range(0,len(flat),batch_size):
                    seq = flat[first:first+batch_size]
                    inputs_b = tokenizer.pad({'input_ids':seq},padding=True,return_tensors='pt').to('cuda')
                    logits = model(**inputs_b,use_cache=False,logits_to_keep=1).logits[:,-1].float()
                    scores.extend((logits[:,yes[0]]-logits[:,no[0]]).cpu().tolist())
                    cost['prompts'] += len(seq)
                    cost['tokens'] += sum(map(len,seq))
                    cost['padded_tokens'] += inputs_b.input_ids.numel()
                    cost['batches'] += 1
                offset = 0
                for i,row in group:
                    end = offset+len(row['docs'])
                    results[i]['scores'][view] = scores[offset:end]
                    offset = end
        torch.cuda.synchronize()
        cost.update(seconds=perf_counter()-started,peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                    peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
        if {k: cost[k] for k in ('prompts', 'tokens')} != inputs['views'][view]:
            raise ValueError(f'Actual prompt workload differs from the lock for {view}')
        costs[view] = cost
        print(args.variant,view,cost,flush=True)
    summary = []
    for row, prior in zip(results,packet['rows'],strict=True):
        observed = {}
        for view,scores in row['scores'].items():
            earlier = prior['archived_scores'][view]
            errors = [abs(a-b) for a,b in zip(scores,earlier,strict=True)]
            order = lambda ls: sorted(range(len(ls)),key=lambda i: -ls[i])
            observed[view] = dict(changed_logits=sum(e>0 for e in errors),max_logit_delta=max(errors),
                                  exact_top10=order(scores)[:10]==order(earlier)[:10])
        summary.append(dict(domain=row['domain'],qid=row['qid'],views=observed))
    write(args.output,dict(variant=args.variant,model_revision=release['revision'],view_costs=costs,rows=results,
                           agreement=summary,gpu=torch.cuda.get_device_name(),load_seconds=cold,batch=batch_size,
                           packet_sha256=sha(args.source),input_lock_sha256=sha(args.input_lock)))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('prepare','infer'))
    cli.add_argument('--variant',choices=('4b','8b'),required=True)
    for name in ('source','output','checkpoint-lock','input-lock'):
        cli.add_argument(f'--{name}',type=Path,required=True)
    for name in ('archive-dir','data-root','tokenizer','model'):
        cli.add_argument(f'--{name}',type=Path)
    args = cli.parse_args()
    if args.stage=='prepare':
        if not args.archive_dir or args.variant=='8b' and not (args.data_root and args.tokenizer):
            cli.error('Preparation requires official archive paths and the pinned tokenizer for 8B')
        prepare(args)
    else:
        if not args.model:
            cli.error('Inference requires the verified checkpoint directory')
        infer(args)


if __name__=='__main__':
    main()
