"""Check the original 8B anchor on frozen input IDs without reading relevance judgments."""

import argparse
from math import log
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from transformers import AutoModelForCausalLM, __version__

from study_same_year_localization import digest, read_json, sha, write_json


def rank(pool, baseline, scores):
    columns = [np.array([source[d] for d in pool]) for source in (baseline, scores)]
    base, anchor = [(x-x.mean()) / max(float(x.std()), 1e-8) for x in columns]
    return [pool[i] for i in np.argsort(-(.7*base+.3*anchor), kind='stable')]


def score_row(model, sequences, choice, pad, batch_size):
    parts, padded = [], 0
    for offset in range(0, len(sequences), batch_size):
        items = sequences[offset:offset+batch_size]
        width = max(map(len, items))
        inputs = torch.tensor([[pad]*(width-len(item))+item for item in items], device=model.device)
        mask = torch.tensor([[0]*(width-len(item))+[1]*len(item) for item in items], device=model.device)
        logits = model(input_ids=inputs, attention_mask=mask, use_cache=False, logits_to_keep=1).logits
        parts.extend(logits[:, -1, choice].float().softmax(-1).cpu().tolist())
        padded += len(items)*width
    return parts, padded


def verify_inputs(args):
    packet, locked = read_json(args.sample), read_json(args.lock)
    if (sha(args.sample)!=locked['sample_file_sha256'] or
            digest(packet['rows'])!=packet['sha256'] or packet['sha256']!=locked['sample_sha256']):
        raise ValueError('The input packet differs from the frozen sample')
    if [[r['domain'],r['qid']] for r in packet['rows']]!=locked['sample_ids']:
        raise ValueError('Question IDs differ from the frozen sample')
    if any(len(r['ids'])!=198 or len(r['pool'])!=100 for r in packet['rows']):
        raise ValueError('Every locked question must have 198 prompts and one reference in 100 documents')
    for name, expected in locked['checkpoint']['files_sha256'].items():
        if sha(args.model/name)!=expected:
            raise ValueError(f'Pinned model file differs: {name}')
    return packet, locked


def infer(args):
    packet, locked = verify_inputs(args)
    start = perf_counter()
    model = AutoModelForCausalLM.from_pretrained(args.model, local_files_only=True,
                                                torch_dtype=torch.bfloat16).to('cuda').eval()
    torch.cuda.synchronize()
    loading = perf_counter()-start
    rows = []
    with torch.inference_mode():
        for row in packet['rows']:
            started = perf_counter()
            probabilities, padded = None, None
            for size in (12,6,3):
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                try:
                    probabilities, padded = score_row(model,row['ids'],packet['choice_ids'],packet['pad'],size)
                except torch.cuda.OutOfMemoryError:
                    print(row['domain'], row['qid'], 'retrying after CUDA OOM at batch', size, flush=True)
                else:
                    break
            if probabilities is None:
                raise RuntimeError(f'All batch sizes failed for {row["domain"]}/{row["qid"]}')
            seconds = perf_counter()-started
            margins = [((log(max(fwd[1],1e-6))-log(max(fwd[0],1e-6)))+
                        (log(max(rev[0],1e-6))-log(max(rev[1],1e-6))))/2
                       for fwd, rev in zip(probabilities[::2],probabilities[1::2],strict=True)]
            scores = dict(zip(row['docs'],margins,strict=True)) | {row['anchor']:0.}
            ranks = rank(row['pool'],row['baseline'],scores)
            rows.append(dict(domain=row['domain'],qid=row['qid'],scores=scores,ranks=ranks,probabilities=probabilities,
                             seconds=seconds,batch_size=size,forwards=(len(row['ids'])+size-1)//size,
                             prompts=len(row['ids']),tokens=sum(map(len,row['ids'])),padded_slots=padded,
                             peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                             peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20))
            print(row['domain'],row['qid'],round(seconds,2),size,flush=True)
    temporary = args.output.with_name(args.output.stem+'.partial'+args.output.suffix)
    write_json(temporary,dict(rows=rows,lock_sha256=sha(args.lock),sample_sha256=packet['sha256'],
                              checkpoint=locked['checkpoint'],model_load_seconds=loading,
                              hardware=torch.cuda.get_device_name(),torch=str(torch.__version__),
                              transformers=__version__,attention=model.config._attn_implementation))
    temporary.replace(args.output)


def evaluate(args):
    report, lock, sample = (read_json(path) for path in (args.predictions,args.lock,args.sample))
    historical = read_json(args.archive)
    if (sha(args.archive)!=lock['archive_sha256'] or sha(args.lock)!=report['lock_sha256']
            or sha(args.sample)!=lock['sample_file_sha256'] or report['sample_sha256']!=sample['sha256']):
        raise ValueError('Cannot compare results from different inputs or a different archive')
    archive = {(r['domain'],r['qid']):r for r in historical['per_query']}
    results = []
    for row, ref_input in zip(report['rows'],sample['rows'],strict=True):
        key = row['domain'],row['qid']
        if key!=(ref_input['domain'],ref_input['qid']):
            raise ValueError(f'Unexpected replay identity {key}')
        old = archive[key]
        baseline = rank(ref_input['pool'],ref_input['baseline'],old['scores'])
        if baseline[:10]!=old['arms']['base_plus_anchor30']['ranking']:
            raise ValueError(f'The original scores do not reproduce the reference for {key}')
        observed = rank(ref_input['pool'],ref_input['baseline'],row['scores'])
        if observed!=row['ranks']:
            raise ValueError(f'The live scores do not reproduce the server result for {key}')
        changes = dict(domain=key[0],qid=key[1],same_order={k:observed[:k]==baseline[:k] for k in (10,30,60,100)},
                       same_members={k:set(observed[:k])==set(baseline[:k]) for k in (10,30,60)},
                       max_score_difference=max(abs(row['scores'][d]-old['scores'][d]) for d in baseline),
                       new_top10=observed[:10],old_top10=baseline[:10])
        results.append(changes)
    summary = dict(questions=len(results),rows=results,predictions_sha256=sha(args.predictions))
    for k in ('same_order','same_members'):
        summary[k] = {depth:sum(r[k][depth] for r in results) for depth in results[0][k]}
    write_json(args.output,summary)
    print(summary['questions'],summary['same_order'],summary['same_members'],flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest='stage',required=True)
    for fn, names in ((infer,('sample','lock','model','output')),
                      (evaluate,('sample','lock','archive','predictions','output'))):
        parser = commands.add_parser(fn.__name__)
        for name in names:
            parser.add_argument(f'--{name}',required=True,type=Path)
        parser.set_defaults(command=fn)
    args = cli.parse_args()
    if args.output.exists():
        cli.error('Use a fresh output path')
    args.command(args)


if __name__ == '__main__':
    main()
