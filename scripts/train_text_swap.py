"""Fit matched passage-support and exchange-gain objectives on original excerpts."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
from time import perf_counter

import numpy as np

from replay_independent_evidence_tail import digest, file_digest, qrels, read, write


SEED = 431
DISCOUNT = 1 / np.log2(np.arange(2, 12))
DOMAINS = ('bitcoin', 'cardano', 'economics', 'genealogy', 'history', 'hsm',
           'iota', 'law', 'monero', 'politics', 'quant', 'travel', 'workplace')
HELD_GROUPS = (DOMAINS[::2], DOMAINS[1::2])


def tokenized_row(row, tokenizer):
    query = tokenizer.encode(row['query'], add_special_tokens=False, verbose=False)
    clipped = len(query) > 192
    if clipped:
        query = query[:64] + query[-128:]
    passages = [tokenizer.encode(t, add_special_tokens=False, truncation=True,
                                 max_length=144, verbose=False) for t in row['excerpts'][:10]]
    marker_a = tokenizer.encode('Passage A: ', add_special_tokens=False)
    marker_b = tokenizer.encode('Passage B: ', add_special_tokens=False)
    result = []
    for j in range(1, 10):
        for reverse in (False, True):
            a, b = (j, 0) if reverse else (0, j)
            body = marker_a + passages[a] + [tokenizer.sep_token_id] + marker_b + passages[b]
            ids = [tokenizer.cls_token_id, *query, tokenizer.sep_token_id,
                   *body, tokenizer.sep_token_id]
            item = {'input_ids': ids, 'attention_mask': [1] * len(ids),
                    'token_type_ids': [0] * (len(query)+2) + [1] * (len(body)+1)}
            if len(item['input_ids']) > 512:
                raise ValueError('The registered text budget was exceeded')
            result.append(item)
    return result, clipped


def native_rows(root):
    rows = []
    for size in (450, 242, 191):
        content = read(root / f'fifth-ranker-{size}-inputs-20261127.json.gz')['per_query']
        if len(content) != size:
            raise ValueError('Unexpected native cohort size')
        for row in content:
            if row['current'] != row['docs'][:10] or len(set(row['current'])) != 10:
                raise ValueError('Unexpected candidate layout')
            rows.append({k: row[k] for k in ('domain', 'qid', 'query', 'current')} |
                        {'excerpts': row['excerpts'][:10], 'size': size})
    if len({(r['domain'], r['qid']) for r in rows}) != len(rows):
        raise ValueError('Native panels overlap')
    if sorted({r['domain'] for r in rows}) != list(DOMAINS):
        raise ValueError('The domain partition must cover every actual corpus key')
    return rows


def model_and_tokenizer(path, seed=SEED):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    torch.manual_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    # Both objectives reset the same four-state head over the same pretrained reader.
    model = AutoModelForSequenceClassification.from_pretrained(
        path, num_labels=4, ignore_mismatched_sizes=True,
        local_files_only=True, attn_implementation='sdpa').to('cuda')
    return model, tokenizer


def objective_loss(logits, target, objective):
    import torch

    logp = logits.float().log_softmax(dim=-1)
    if objective == 'gain':
        grouped = torch.stack((logp[:, 2], torch.logsumexp(logp[:, (0, 3)], dim=-1),
                               logp[:, 1]), dim=-1)
        sign = target.remainder(2) - target.div(2, rounding_mode='floor') + 1
        return -grouped.gather(1, sign[:, None]).squeeze(1)
    a = target.div(2, rounding_mode='floor')
    b = target.remainder(2)
    marginal_a = torch.stack((torch.logsumexp(logp[:, (0, 1)], dim=-1),
                              torch.logsumexp(logp[:, (2, 3)], dim=-1)), dim=-1)
    marginal_b = torch.stack((torch.logsumexp(logp[:, (0, 2)], dim=-1),
                              torch.logsumexp(logp[:, (1, 3)], dim=-1)), dim=-1)
    return -(marginal_a.gather(1, a[:, None]) + marginal_b.gather(1, b[:, None])).squeeze(1) / 2


def fitting(args):
    import torch

    torch.set_num_threads(3)
    start = perf_counter()
    held = set(HELD_GROUPS[int(args.fold)]) if args.fold != 'transfer' else set()
    rows = [r for r in native_rows(args.archive) if r['size'] == 450 and r['domain'] not in held]
    labels = qrels(args.data, rows)
    counts = Counter(r['domain'] for r in rows)
    model, tokenizer = model_and_tokenizer(args.model)
    model.train()
    initial = digest({k: hashlib.sha256(v.detach().cpu().numpy().tobytes()).hexdigest()
                      for k, v in model.classifier.state_dict().items()})
    encoded, targets, weights = [], [], []
    clipped = 0
    for row in rows:
        gold = labels[row['domain'], row['qid']]
        relevant = [int(d in gold) for d in row['current']]
        data, trimmed = tokenized_row(row, tokenizer)
        encoded.extend(data)
        clipped += trimmed
        ideal = DISCOUNT[:min(10, len(gold))].sum()
        balance = 1 / counts[row['domain']] / ideal if ideal else 0.
        for j in range(1, 10):
            targets.extend((2 * relevant[0] + relevant[j], 2 * relevant[j] + relevant[0]))
            weights.extend([balance * (DISCOUNT[0] - DISCOUNT[j])] * 2)
    weights = np.asarray(weights)
    weights /= weights.mean()
    order = list(range(len(encoded)))
    random.Random(SEED).shuffle(order)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=.01)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    trained = perf_counter()
    losses, updates, input_tokens, padded_tokens, forward_batches = [], 0, 0, 0, 0
    optimizer.zero_grad(set_to_none=True)
    for first in range(0, len(order), 64):
        group = order[first:first+64]
        for begin in range(0, len(group), 16):
            indices = group[begin:begin+16]
            batch = tokenizer.pad([encoded[i] for i in indices], padding=True, return_tensors='pt').to('cuda')
            target = torch.tensor([targets[i] for i in indices], device='cuda')
            weight = torch.tensor(weights[indices], dtype=torch.float32, device='cuda')
            with torch.autocast('cuda', dtype=torch.bfloat16):
                logits = model(**batch).logits
                loss = (objective_loss(logits, target, args.objective) * weight).sum() / len(group)
            loss.backward()
            losses.append(float(loss.detach()))
            input_tokens += int(batch.attention_mask.sum())
            padded_tokens += batch.input_ids.numel()
            forward_batches += 1
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        updates += 1
        if updates % 20 == 0 or first + 64 >= len(order):
            print(args.objective, args.fold, updates, '/', (len(order)+63)//64,
                  'seconds', round(perf_counter()-trained, 1), flush=True)
    torch.cuda.synchronize()
    seconds = perf_counter() - trained
    model.save_pretrained(args.output)
    tokenizer.save_pretrained(args.output)
    summary = {'objective': args.objective, 'seed': SEED, 'held_domains': sorted(held),
               'fit_questions': len(rows), 'domains': dict(counts), 'fit_sequences': len(encoded),
               'training_input_tokens': input_tokens, 'training_padded_tokens': padded_tokens,
               'forward_batches': forward_batches, 'updates': updates, 'epochs': 1,
               'learning_rate': 2e-5, 'initial_head_sha256': initial,
               'fit_topic_sha256': digest([(r['domain'], r['qid']) for r in rows]),
               'query_clipped': clipped, 'fit_seconds': seconds, 'total_seconds': perf_counter()-start,
               'peak_allocated_mib': torch.cuda.max_memory_allocated()/2**20,
               'peak_reserved_mib': torch.cuda.max_memory_reserved()/2**20,
               'model_sha256': file_digest(args.output/'model.safetensors'),
               'gpu': torch.cuda.get_device_name()}
    write(args.output/'training-summary.json', summary)
    print(json.dumps(summary), flush=True)


def scoring(args):
    driver_started = perf_counter()
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    torch.set_num_threads(3)
    if args.external:
        source = read(args.external)['per_query']
        groups = {'transfer': source}
    else:
        source = native_rows(args.archive)
        groups = {str(f): [r for r in source if r['domain'] in held] for f, held in enumerate(HELD_GROUPS)}
    results, profiles = [], []
    for fold, rows in groups.items():
        path = args.models / f'{args.objective}-{fold}'
        fit = json.loads((path/'training-summary.json').read_text(encoding='utf-8'))
        if any(r['domain'] in fit['domains'] for r in rows) and fold != 'transfer':
            raise ValueError('An evaluated domain was used in fitting')
        load_started = perf_counter()
        tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        model = AutoModelForSequenceClassification.from_pretrained(
            path, local_files_only=True, attn_implementation='sdpa').to('cuda').eval()
        torch.cuda.synchronize()
        load_seconds = perf_counter()-load_started
        prepare_started = perf_counter()
        encoded, targets = [], []
        for row in rows:
            inputs, _ = tokenized_row(row, tokenizer)
            encoded.extend(inputs)
            targets.append(row)
        tokenization_seconds = perf_counter()-prepare_started
        values = []
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        started = perf_counter()
        tokens, padded, forwards = 0, 0, 0
        with torch.inference_mode():
            for first in range(0, len(encoded), 32):
                batch = tokenizer.pad(encoded[first:first+32], padding=True, return_tensors='pt').to('cuda')
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    logits = model(**batch).logits.float()
                prob = logits.softmax(dim=-1)
                values.extend((prob[:, 1]-prob[:, 2]).cpu().tolist())
                tokens += int(batch.attention_mask.sum())
                padded += batch.input_ids.numel()
                forwards += 1
        torch.cuda.synchronize()
        seconds = perf_counter() - started
        for i, row in enumerate(targets):
            both = np.asarray(values[18*i:18*(i+1)]).reshape(9, 2)
            signed = (both[:, 0]-both[:, 1]) / 2
            results.append({k: v for k, v in row.items() if k not in ('excerpts', 'query')} |
                           {'gain': signed.tolist(), 'forward_reverse': both.tolist()})
        profiles.append({'fold': fold, 'queries': len(rows), 'model_inputs': len(encoded),
                         'forward_batches': forwards, 'prompt_tokens': tokens, 'padded_tokens': padded,
                         'generated_tokens': 0, 'scoring_seconds': seconds,
                         'load_seconds': load_seconds, 'tokenization_seconds': tokenization_seconds,
                         'peak_allocated_mib': torch.cuda.max_memory_allocated()/2**20,
                         'peak_reserved_mib': torch.cuda.max_memory_reserved()/2**20,
                         'model_sha256': fit['model_sha256'], 'fit_topic_sha256': fit['fit_topic_sha256'],
                         'gpu': torch.cuda.get_device_name()})
        del model
        torch.cuda.empty_cache()
        print(args.objective, fold, len(rows), 'seconds', round(seconds, 1), flush=True)
    packed = {'objective': args.objective, 'rows': results, 'row_sha256': digest(results),
              'profiles': profiles, 'folds': HELD_GROUPS,
              'driver_seconds': perf_counter()-driver_started}
    write(args.output, packed)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    command = cli.add_subparsers(dest='command', required=True)
    fit = command.add_parser('fit')
    fit.add_argument('--model', required=True, type=Path)
    fit.add_argument('--data', required=True, type=Path)
    fit.add_argument('--fold', required=True, choices=('0', '1', 'transfer'))
    score = command.add_parser('score')
    score.add_argument('--models', required=True, type=Path)
    score.add_argument('--external', type=Path)
    for parser in (fit, score):
        parser.add_argument('--objective', required=True, choices=('support', 'gain'))
        parser.add_argument('--archive', required=True, type=Path)
        parser.add_argument('--output', required=True, type=Path)
    args = cli.parse_args()
    if args.output.exists():
        cli.error('Use a fresh output path')
    if args.command == 'fit':
        fitting(args)
    else:
        scoring(args)


if __name__ == '__main__':
    main()
