"""Compare paired losses with a loss applied after reversal-equivariant projection."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
from time import perf_counter

import numpy as np

from replay_independent_evidence_tail import digest, file_digest, qrels, read, write
from train_text_swap import DISCOUNT, HELD_GROUPS, SEED, model_and_tokenizer, native_rows, objective_loss, tokenized_row


REVERSE = (0, 2, 1, 3)


def fit(args):
    import torch

    start = perf_counter()
    torch.set_num_threads(3)
    held = HELD_GROUPS[int(args.fold)] if args.fold != 'transfer' else ()
    rows = [r for r in native_rows(args.archive) if r['size'] == 450 and r['domain'] not in held]
    labels = qrels(args.data, rows)
    domains = Counter(r['domain'] for r in rows)
    model, tokenizer = model_and_tokenizer(args.model)
    initial = digest({k: hashlib.sha256(v.detach().cpu().numpy().tobytes()).hexdigest()
                      for k, v in model.classifier.state_dict().items()})
    pairs, targets, weights = [], [], []
    target_counts = Counter()
    for row in rows:
        gold = labels[row['domain'], row['qid']]
        relevant = [int(d in gold) for d in row['current']]
        encoded, _ = tokenized_row(row, tokenizer)
        ideal = DISCOUNT[:min(10, len(gold))].sum()
        for j in range(1, 10):
            pairs.append(encoded[2*(j-1):2*j])
            target = 2*relevant[0]+relevant[j]
            targets.append(target)
            target_counts[str(target)] += 1
            weights.append((DISCOUNT[0]-DISCOUNT[j])/domains[row['domain']]/ideal if ideal else 0.)
    weights = np.asarray(weights)
    weights /= weights.mean()
    order = list(range(len(pairs)))
    random.Random(SEED).shuffle(order)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=.01)
    model.train()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    trained = perf_counter()
    tokens, padded, forwards, updates = 0, 0, 0, 0
    for first in range(0, len(order), 32):
        group = order[first:first+32]
        optimizer.zero_grad(set_to_none=True)
        for begin in range(0, len(group), 8):
            indices = group[begin:begin+8]
            batch = tokenizer.pad([item for i in indices for item in pairs[i]],
                                  padding=True, return_tensors='pt').to('cuda')
            truth = torch.tensor([targets[i] for i in indices], device='cuda')
            weight = torch.tensor(weights[indices], dtype=torch.float32, device='cuda')
            with torch.autocast('cuda', dtype=torch.bfloat16):
                logits = model(**batch).logits.float().reshape(-1, 2, 4)
                if args.variant == 'projected':
                    aligned = (logits[:, 0]+logits[:, 1][:, REVERSE])/2
                    losses = objective_loss(aligned, truth, 'gain')
                else:
                    reverse_truth = truth.remainder(2)*2+truth.div(2, rounding_mode='floor')
                    losses = (objective_loss(logits[:, 0], truth, 'gain')
                              + objective_loss(logits[:, 1], reverse_truth, 'gain'))/2
                loss = (losses*weight).sum()/len(group)
            loss.backward()
            tokens += int(batch.attention_mask.sum())
            padded += batch.input_ids.numel()
            forwards += 1
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.step()
        updates += 1
        if updates % 20 == 0 or first+32 >= len(order):
            print(args.variant, args.fold, updates, '/', (len(order)+31)//32,
                  'seconds', round(perf_counter()-trained, 1), flush=True)
    torch.cuda.synchronize()
    seconds = perf_counter()-trained
    model.save_pretrained(args.output)
    tokenizer.save_pretrained(args.output)
    write(args.output/'training-summary.json', {
        'variant': args.variant, 'seed': SEED, 'held_domains': list(held), 'domains': dict(domains),
        'fit_questions': len(rows), 'fit_sequences': 2*len(pairs), 'fit_pairs': len(pairs),
        'target_state_counts': target_counts, 'training_input_tokens': tokens, 'training_padded_tokens': padded,
        'forward_batches': forwards, 'updates': updates, 'epochs': 1, 'learning_rate': 2e-5,
        'fit_topic_sha256': digest([(r['domain'], r['qid']) for r in rows]),
        'initial_head_sha256': initial, 'fit_seconds': seconds, 'total_seconds': perf_counter()-start,
        'peak_allocated_mib': torch.cuda.max_memory_allocated()/2**20,
        'peak_reserved_mib': torch.cuda.max_memory_reserved()/2**20,
        'gpu': torch.cuda.get_device_name(), 'model_sha256': file_digest(args.output/'model.safetensors')})


def score(args):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    begun = perf_counter()
    torch.set_num_threads(3)
    if args.external:
        groups = {'transfer': read(args.external)['per_query']}
    else:
        rows = native_rows(args.archive)
        groups = {str(i): [r for r in rows if r['domain'] in group] for i, group in enumerate(HELD_GROUPS)}
    output, profiles = [], []
    for fold, rows in groups.items():
        directory = args.models/f'{args.variant}-{fold}'
        fit_meta = json.loads((directory/'training-summary.json').read_text(encoding='utf-8'))
        if fold != 'transfer' and any(r['domain'] in fit_meta['domains'] for r in rows):
            raise ValueError('An assessment domain entered model fitting')
        load_start = perf_counter()
        tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
        model = AutoModelForSequenceClassification.from_pretrained(
            directory, local_files_only=True, attn_implementation='sdpa').to('cuda').eval()
        torch.cuda.synchronize()
        load_seconds = perf_counter()-load_start
        prep_start = perf_counter()
        encoded = [item for row in rows for item in tokenized_row(row, tokenizer)[0]]
        prep_seconds = perf_counter()-prep_start
        values = []
        tokens, padded, forwards = 0, 0, 0
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        inference_start = perf_counter()
        with torch.inference_mode():
            for start in range(0, len(encoded), 32):
                batch = tokenizer.pad(encoded[start:start+32], padding=True, return_tensors='pt').to('cuda')
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    logits = model(**batch).logits.float()
                values.extend(logits.cpu().tolist())
                tokens += int(batch.attention_mask.sum())
                padded += batch.input_ids.numel()
                forwards += 1
        torch.cuda.synchronize()
        seconds = perf_counter()-inference_start
        raw = np.asarray(values).reshape(len(rows), 9, 2, 4)
        exp = np.exp(raw-raw.max(axis=-1, keepdims=True))
        probs = exp/exp.sum(axis=-1, keepdims=True)
        aligned = (raw[:, :, 0]+raw[:, :, 1][:, :, REVERSE])/2
        exp = np.exp(aligned-aligned.max(axis=-1, keepdims=True))
        projected = exp/exp.sum(axis=-1, keepdims=True)
        for i, row in enumerate(rows):
            normal = probs[i, :, :, 1]-probs[i, :, :, 2]
            output.append({k: v for k, v in row.items() if k not in ('query', 'excerpts', 'docs')} | {
                'probability_gain': ((normal[:, 0]-normal[:, 1])/2).tolist(),
                'logit_gain': (projected[i, :, 1]-projected[i, :, 2]).tolist(),
                'pair_logits': raw[i].tolist(), 'forward_reverse': normal.tolist()})
        profiles.append({'fold': fold, 'queries': len(rows), 'model_inputs': len(encoded),
                         'forward_batches': forwards, 'prompt_tokens': tokens, 'padded_tokens': padded,
                         'generated_tokens': 0, 'scoring_seconds': seconds, 'load_seconds': load_seconds,
                         'tokenization_seconds': prep_seconds, 'model_sha256': fit_meta['model_sha256'],
                         'fit_topic_sha256': fit_meta['fit_topic_sha256'],
                         'peak_allocated_mib': torch.cuda.max_memory_allocated()/2**20,
                         'peak_reserved_mib': torch.cuda.max_memory_reserved()/2**20,
                         'gpu': torch.cuda.get_device_name()})
        del model
        torch.cuda.empty_cache()
        print(args.variant, fold, len(rows), 'seconds', round(seconds, 1), flush=True)
    write(args.output, {'variant': args.variant, 'rows': output, 'row_sha256': digest(output),
                        'profiles': profiles, 'driver_seconds': perf_counter()-begun})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    fitting = commands.add_parser('fit')
    fitting.add_argument('--data', required=True, type=Path)
    fitting.add_argument('--model', required=True, type=Path)
    fitting.add_argument('--fold', choices=('0', '1', 'transfer'), required=True)
    scoring = commands.add_parser('score')
    scoring.add_argument('--models', required=True, type=Path)
    scoring.add_argument('--external', type=Path)
    for p in (fitting, scoring):
        p.add_argument('--archive', required=True, type=Path)
        p.add_argument('--variant', choices=('paired', 'projected'), required=True)
        p.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Use a fresh output')
    (fit if args.command == 'fit' else score)(args)


if __name__ == '__main__':
    main()
