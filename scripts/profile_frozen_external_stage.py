"""Profile the unmodified dense encoder or chunk-reranker entry point in one process."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
from time import perf_counter

import torch
from transformers import AutoModel, AutoModelForSequenceClassification


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('dense','ce'),required=True)
    parser.add_argument('--profile',type=Path,required=True)
    args, extra = parser.parse_known_args()
    if not extra or extra[0]!='--' or args.profile.exists():
        parser.error('Use a new profile path followed by -- and the canonical CLI flags')
    peak = defaultdict(float)
    masks = defaultdict(list)
    token_slots = defaultdict(int)
    prompts = defaultdict(int)
    latencies = defaultdict(float)
    current = 'rerank'
    factory = AutoModel if args.stage=='dense' else AutoModelForSequenceClassification
    original = factory.from_pretrained

    def record_inputs(_model, _positional, kwargs):
        mask = kwargs['attention_mask']
        masks[current].append(mask.sum())
        token_slots[current] += mask.numel()
        prompts[current] += mask.shape[0]

    def attach(*params, **kwargs):
        model = original(*params, **kwargs)
        model.register_forward_pre_hook(record_inputs,with_kwargs=True)
        return model

    factory.from_pretrained = attach
    if args.stage=='dense':
        import run_dense_generic as entry

        encoder = entry.encode
        def timed_encode(texts, model, tok, device, batch_size, max_length, pooling, desc):
            nonlocal current
            current = desc
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            started = perf_counter()
            values = encoder(texts,model,tok,device,batch_size,max_length,pooling,desc)
            torch.cuda.synchronize()
            latencies[desc] = perf_counter()-started
            peak[desc] = torch.cuda.max_memory_allocated()/2**20
            return values
        entry.encode = timed_encode
    else:
        import run_chunk_rerank_qvar as entry

    torch.cuda.reset_peak_memory_stats()
    started = perf_counter()
    sys.argv = [entry.__file__,*extra[1:]]
    entry.main()
    torch.cuda.synchronize()
    elapsed = perf_counter()-started
    if args.stage=='ce':
        peak[current] = torch.cuda.max_memory_allocated()/2**20
    profile = {}
    for group,items in masks.items():
        profile[group] = {'model_inputs':prompts[group],'forward_batches':len(items),
                          'input_tokens':int(torch.stack(items).sum().item()),
                          'padded_tokens':token_slots[group],
                          'peak_allocated_mib':peak[group]}
        if group in latencies:
            profile[group]['seconds'] = latencies[group]
    with args.profile.open('x',encoding='utf-8') as output:
        json.dump({'stage':args.stage,'total_seconds':elapsed,'gpu':torch.cuda.get_device_name(),
                   'by_stage':profile},output,indent=2)


if __name__ == '__main__':
    main()
