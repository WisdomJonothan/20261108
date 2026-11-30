"""Adapt only retrieval queries against original frozen document embeddings."""

import argparse
from collections import Counter
import gzip
import hashlib
import json
import math
from pathlib import Path
import random
import shutil
from time import perf_counter

import numpy as np


SEED = 431
PREFIX = 'Represent this sentence for searching relevant passages: '
DOMAINS = ('bitcoin', 'cardano', 'economics', 'genealogy', 'history', 'hsm',
           'iota', 'law', 'monero', 'politics', 'quant', 'travel', 'workplace')
HELD = (DOMAINS[::2], DOMAINS[1::2])
BASE_OBJECTIVES = ('mean', 'pooled', 'steps')
FUSION_OBJECTIVES = ('dense_ndcg_guard', 'fusion_ndcg_guard')
OBJECTIVES = (*BASE_OBJECTIVES, 'kl_guard', 'positive_guard', 'step_guard', 'embedding_guard', *FUSION_OBJECTIVES)


def digest_file(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def install_adapters(model):
    import torch
    from torch import nn

    class LowRank(nn.Module):
        def __init__(self, original):
            super().__init__()
            self.original = original
            self.down = nn.Linear(original.in_features, 8, bias=False, device=original.weight.device)
            self.up = nn.Linear(8, original.out_features, bias=False, device=original.weight.device)

        def forward(self, hidden):
            return self.original(hidden)+self.up(self.down(hidden))

    model.requires_grad_(False)
    paths = {}
    for index in range(len(model.encoder.layer)-4, len(model.encoder.layer)):
        attention = model.encoder.layer[index].attention.self
        for projection in ('query', 'value'):
            update = LowRank(getattr(attention, projection))
            setattr(attention, projection, update)
            paths[f'{index}.{projection}'] = update
    return paths


def reset_adapters(paths, seed=SEED):
    import torch
    from torch import nn

    torch.manual_seed(seed)
    for module in paths.values():
        nn.init.kaiming_uniform_(module.down.weight, a=math.sqrt(5))
        nn.init.zeros_(module.up.weight)
    payload = {name+suffix: getattr(module, side).weight.detach().float().cpu()
               for name, module in paths.items() for side, suffix in (('down', '.down'), ('up', '.up'))}
    checksum = hashlib.sha256(b''.join(t.numpy().tobytes() for t in payload.values())).hexdigest()
    return checksum


def query_vectors(model, tokenizer, encoded, rows):
    import torch

    model.eval()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    started = perf_counter()
    result, tokens, padded, batches = [], 0, 0, 0
    with torch.inference_mode():
        for begin in range(0, len(rows), 16):
            indices = rows[begin:begin+16]
            inputs = tokenizer.pad([encoded[i] for i in indices], padding=True, return_tensors='pt').to('cuda')
            with torch.autocast('cuda', dtype=torch.bfloat16):
                hidden = model(**inputs).last_hidden_state
            mask = inputs.attention_mask[:, :, None]
            pooled = (hidden.float()*mask).sum(dim=1)/mask.sum(dim=1)
            values = torch.nn.functional.normalize(pooled, dim=-1)
            result.append(values.cpu().numpy())
            tokens += int(inputs.attention_mask.sum())
            padded += inputs.input_ids.numel()
            batches += 1
    torch.cuda.synchronize()
    return np.concatenate(result), {
        'model_inputs': len(rows), 'forward_batches': batches, 'input_tokens': tokens,
        'padded_tokens': padded, 'generated_tokens': 0, 'seconds': perf_counter()-started,
        'peak_allocated_mib': torch.cuda.max_memory_allocated()/2**20,
        'peak_reserved_mib': torch.cuda.max_memory_reserved()/2**20}


def ndcg_swap_loss(scores, positive, cutoff=10):
    """Weighted relevant/negative swaps, including pairs across the cutoff."""
    import torch

    count = scores.numel()
    order = torch.argsort(scores.detach(), descending=True, stable=True)
    ranks = torch.empty(count, dtype=torch.long, device=scores.device)
    ranks[order] = torch.arange(count, device=scores.device)
    discounts = torch.where(ranks < cutoff, 1/torch.log2(ranks.float()+2), 0.)
    weights = (discounts[:, None]-discounts[None, :]).abs()
    weights = weights*(positive[:, None] & ~positive[None, :])
    total = weights.sum()
    losses = torch.nn.functional.softplus(-(scores[:, None]-scores[None, :]))
    return (losses*weights).sum()/total.clamp_min(1e-12)


def per_query_loss(logits, positive, steps, objective, frozen_logits=None,
                   fusion_positions=None, fusion_ce=None):
    import torch

    logp = logits.float().log_softmax(dim=-1)
    reference = frozen_logits.float().log_softmax(dim=-1) if frozen_logits is not None else None
    output = []
    for i in range(len(logp)):
        if objective in FUSION_OBJECTIVES:
            if reference is None or fusion_positions is None or fusion_ce is None:
                raise ValueError('Complete candidate positions, CE targets and frozen logits are required')
            selected = fusion_positions[i]
            dense = logits[i, selected].float()
            standardized = (dense-dense.mean())/dense.std(unbiased=False).clamp_min(1e-6)
            final = standardized+fusion_ce[i] if objective == 'fusion_ndcg_guard' else standardized
            kl = (reference[i].exp()*(reference[i]-logp[i])).sum()
            output.append(ndcg_swap_loss(final, positive[i, selected])+kl)
            continue
        mean = -logp[i, positive[i]].mean()
        if objective == 'mean':
            output.append(mean)
            continue
        usable = steps[i][steps[i].any(dim=-1)]
        if objective.endswith('_guard'):
            if reference is None:
                raise ValueError('The frozen query distribution is required for protection')
            pooled = -torch.logsumexp(logp[i, positive[i]], dim=0)
            if objective == 'kl_guard':
                penalty = (reference[i].exp()*(reference[i]-logp[i])).sum()
            else:
                groups = usable if objective == 'step_guard' and len(usable) else positive[i][None]
                penalty = torch.stack([
                    torch.relu(torch.logsumexp(reference[i, mask], dim=0)
                               -torch.logsumexp(logp[i, mask], dim=0)) for mask in groups]).mean()
            output.append((mean+pooled)/2+penalty)
            continue
        if objective == 'pooled' or not len(usable):
            group = -torch.logsumexp(logp[i, positive[i]], dim=0)
        else:
            group = torch.stack([-torch.logsumexp(logp[i, mask], dim=0) for mask in usable]).mean()
        output.append((mean+group)/2)
    return torch.stack(output)


def adapter_state(paths):
    return {label+'.'+side: getattr(module, side).weight.detach().cpu().clone()
            for label, module in paths.items() for side in ('down', 'up')}


def load_adapter(paths, state):
    import torch

    with torch.no_grad():
        for label, module in paths.items():
            for side in ('down', 'up'):
                parameter = getattr(module, side).weight
                parameter.copy_(state[label+'.'+side].to(parameter.device))


def fit_one(args, model, tokenizer, paths, metadata, arrays, tokens, objective, fold):
    import torch

    held = HELD[int(fold)] if fold != 'transfer' else ()
    indices = [i for i, r in enumerate(metadata['fit_rows']) if r['domain'] not in held]
    domains = Counter(metadata['fit_rows'][i]['domain'] for i in indices)
    weights = {i: len(indices)/len(domains)/domains[metadata['fit_rows'][i]['domain']] for i in indices}
    initial = reset_adapters(paths, args.seed)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=1e-4, weight_decay=.01)
    model.train()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    begun = perf_counter()
    batches, updates, token_count, padded, losses = 0, 0, 0, 0, []
    epoch_seconds = {}
    generator = random.Random(args.seed)
    for epoch in range(args.epochs):
        order = indices.copy()
        generator.shuffle(order)
        for first in range(0, len(order), 16):
            group = order[first:first+16]
            optimizer.zero_grad(set_to_none=True)
            for begin in range(0, len(group), 2):
                batch = group[begin:begin+2]
                inputs = tokenizer.pad([tokens[i] for i in batch], padding=True, return_tensors='pt').to('cuda')
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    hidden = model(**inputs).last_hidden_state
                mask = inputs.attention_mask[:, :, None]
                vector = (hidden.float()*mask).sum(dim=1)/mask.sum(dim=1)
                vector = torch.nn.functional.normalize(vector, dim=-1)
                docs = torch.from_numpy(np.asarray(arrays['vectors'][batch])).to('cuda')
                logits = 20*torch.bmm(docs, vector[:, :, None]).squeeze(-1)
                positive = torch.from_numpy(np.asarray(arrays['positives'][batch])).to('cuda')
                step = torch.from_numpy(np.asarray(arrays['steps'][batch])).to('cuda')
                sample = torch.tensor([weights[i] for i in batch], device='cuda')
                if objective == 'embedding_guard':
                    query_reference = torch.from_numpy(arrays['baseline_queries'][batch]).to('cuda')
                    per_query = (per_query_loss(logits, positive, step, 'pooled')
                                 +20*(1-(vector*query_reference).sum(dim=-1)))
                else:
                    reference = (torch.from_numpy(arrays['baseline_logits'][batch]).to('cuda')
                                 if objective.endswith('_guard') else None)
                    positions = (torch.from_numpy(arrays['fusion_positions'][batch]).to('cuda')
                                 if objective in FUSION_OBJECTIVES else None)
                    ce = (torch.from_numpy(arrays['fusion_ce'][batch]).to('cuda')
                          if objective in FUSION_OBJECTIVES else None)
                    per_query = per_query_loss(logits, positive, step, objective, reference, positions, ce)
                loss = (per_query*sample).sum()/len(group)
                loss.backward()
                losses.append(float(loss.detach()))
                batches += 1
                token_count += int(inputs.attention_mask.sum())
                padded += inputs.input_ids.numel()
            torch.nn.utils.clip_grad_norm_(trainable, 1.)
            optimizer.step()
            updates += 1
        torch.cuda.synchronize()
        epoch_seconds[str(epoch+1)] = perf_counter()-begun
        print('Fit', objective, fold, 'epoch', epoch+1, 'updates', updates,
              'seconds', round(epoch_seconds[str(epoch+1)], 1), flush=True)
        if epoch+1 in args.snapshots and epoch+1 < args.epochs:
            torch.save(adapter_state(paths), args.output/f'{objective}-{fold}-e{epoch+1}.pt')
    torch.cuda.synchronize()
    seconds = perf_counter()-begun
    name = f'{objective}-{fold}'
    state = adapter_state(paths)
    path = args.output/f'{name}.pt'
    torch.save(state, path)
    profile = {'objective': objective, 'fold': fold, 'seed': args.seed, 'fit_questions': len(indices),
               'domains': dict(domains), 'held_domains': list(held), 'updates': updates, 'epochs': args.epochs,
               'model_inputs': args.epochs*len(indices), 'forward_batches': batches, 'input_tokens': token_count,
               'padded_tokens': padded, 'initial_adapter_sha256': initial, 'adapter_sha256': digest_file(path),
               'trainable_parameters': sum(p.numel() for p in trainable), 'seconds': seconds,
               'average_microbatch_loss': sum(losses)/len(losses),
               'epoch_elapsed_seconds': epoch_seconds,
               'peak_allocated_mib': torch.cuda.max_memory_allocated()/2**20,
               'peak_reserved_mib': torch.cuda.max_memory_reserved()/2**20}
    if objective in FUSION_OBJECTIVES:
        profile['fusion_targets_sha256'] = args.fusion_target_sha256
        profile['loss_definition'] = 'weighted_pairwise_ndcg10_plus_full128_reference_KL; coefficients=1,1'
    (args.output/f'{name}.json').write_text(json.dumps(profile, indent=2)+'\n', encoding='utf-8')
    return profile


def reuse_one(args, paths, metadata, objective, fold):
    import torch

    name = f'{objective}-{fold}'
    source = args.reuse_fits/f'{name}.pt'
    profile = json.loads((args.reuse_fits/f'{name}.json').read_text(encoding='utf-8'))
    held = HELD[int(fold)] if fold != 'transfer' else ()
    counts = dict(Counter(r['domain'] for r in metadata['fit_rows'] if r['domain'] not in held))
    if (profile['seed'] != args.seed or profile['epochs'] != args.epochs or
            profile['objective'] != objective or profile['fold'] != fold or
            profile['domains'] != counts or profile['held_domains'] != list(held) or
            profile['adapter_sha256'] != digest_file(source)):
        raise ValueError('The reused checkpoint differs from its registered fit')
    load_adapter(paths, torch.load(source, map_location='cpu', weights_only=True))
    shutil.copyfile(source, args.output/f'{name}.pt')
    profile = profile | {'reused_checkpoint': True, 'training_seconds_this_invocation': 0.,
                          'reused_file_sha256': digest_file(source)}
    (args.output/f'{name}.json').write_text(json.dumps(profile, indent=2)+'\n', encoding='utf-8')
    print('Reused frozen adapter', objective, fold, profile['adapter_sha256'], flush=True)
    return profile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('prepared', 'model', 'output'):
        parser.add_argument('--'+name, required=True, type=Path)
    parser.add_argument('--gpu-fraction', type=float, default=.2)
    parser.add_argument('--epochs', type=int, default=2)
    parser.add_argument('--seed', type=int, default=SEED)
    parser.add_argument('--reuse-fits', type=Path)
    parser.add_argument('--reuse-prepared', type=Path)
    parser.add_argument('--fusion-targets', type=Path)
    parser.add_argument('--objectives', choices=OBJECTIVES, nargs='+', default=BASE_OBJECTIVES)
    parser.add_argument('--snapshots', type=int, nargs='*', default=())
    args = parser.parse_args()
    if args.epochs < 1 or any(e < 1 or e > args.epochs for e in args.snapshots):
        parser.error('Check epoch and snapshot bounds')
    if args.reuse_fits and (not args.reuse_prepared or args.snapshots):
        parser.error('Checkpoint reuse requires its prepared manifest and no intermediate snapshots')
    if any(o in FUSION_OBJECTIVES for o in args.objectives) and not args.fusion_targets:
        parser.error('Fusion objectives require the complete frozen fusion target directory')
    args.output.mkdir(parents=True, exist_ok=False)
    with gzip.open(args.prepared/'prepared.json.gz', 'rt', encoding='utf-8') as stream:
        metadata = json.load(stream)
    if args.reuse_fits:
        with gzip.open(args.reuse_prepared/'prepared.json.gz', 'rt', encoding='utf-8') as stream:
            previous = json.load(stream)
        for field in ('fit_sha256', 'vectors_sha256'):
            if metadata[field] != previous[field]:
                raise ValueError('The reused adapter has different fitting data')
    if digest_file(args.prepared/'fitting-vectors.npz') != metadata['vectors_sha256']:
        raise ValueError('The fitting vectors changed')
    with np.load(args.prepared/'fitting-vectors.npz', allow_pickle=False) as archive:
        arrays = {k: archive[k] for k in ('vectors', 'positives', 'steps')}
    if args.fusion_targets:
        target_path = args.fusion_targets/'fusion-targets.npz'
        target_meta = json.loads((args.fusion_targets/'fusion-targets.json').read_text(encoding='utf-8'))
        args.fusion_target_sha256 = digest_file(target_path)
        if (target_meta['fit_sha256'] != metadata['fit_sha256'] or
                target_meta['query_sha256'] != metadata['query_sha256'] or
                target_meta['target_file_sha256'] != args.fusion_target_sha256):
            raise ValueError('Fusion target manifests or values changed')
        with np.load(target_path, allow_pickle=False) as targets:
            positions, ce = targets['positions'], targets['ce_zscores']
        expected = (len(metadata['fit_rows']), 100)
        if (positions.shape != expected or ce.shape != expected or positions.min() < 0 or
                positions.max() >= 128 or not np.isfinite(ce).all() or
                any(len(set(r)) != 100 for r in positions)):
            raise ValueError('Fusion targets must cover the complete 100-document population')
        arrays.update(fusion_positions=positions, fusion_ce=ce)
    import torch
    from transformers import AutoModel, AutoTokenizer

    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(args.gpu_fraction)
    model = AutoModel.from_pretrained(args.model, local_files_only=True,
                                      torch_dtype=torch.bfloat16, attn_implementation='sdpa').to('cuda')
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    paths = install_adapters(model)
    reset_adapters(paths, args.seed)
    fit_tokens = [tokenizer(PREFIX+r['query'], truncation=True, max_length=512) for r in metadata['fit_rows']]
    evaluation = [tokenizer(PREFIX+r['query'], truncation=True, max_length=512) for r in metadata['queries']]
    baseline, profile = query_vectors(model, tokenizer, evaluation, list(range(len(evaluation))))
    np.save(args.output/'vectors-frozen.npy', baseline)
    native = {(r['domain'], r['qid']): i for i, r in enumerate(metadata['queries']) if r['dataset'] == 'reteco'}
    fit_baseline = np.stack([baseline[native[r['domain'], r['qid']]] for r in metadata['fit_rows']])
    arrays['baseline_queries'] = fit_baseline
    arrays['baseline_logits'] = 20*np.einsum('qnd,qd->qn', arrays['vectors'], fit_baseline)
    results = {'frozen': profile}
    fits = []
    epochs = sorted({*args.snapshots, args.epochs})
    for objective in args.objectives:
        vector_banks = {e: np.zeros_like(baseline) for e in epochs}
        assigned = np.zeros(len(baseline), dtype=bool)
        profiles = {e: [] for e in epochs}
        for fold in ('0', '1', 'transfer'):
            record = (reuse_one(args, paths, metadata, objective, fold) if args.reuse_fits else
                      fit_one(args, model, tokenizer, paths, metadata, arrays, fit_tokens, objective, fold))
            fits.append(record)
            chosen = [i for i, row in enumerate(metadata['queries']) if
                      ((fold == 'transfer' and row['dataset'] != 'reteco') or
                       (fold != 'transfer' and row['dataset'] == 'reteco' and row['domain'] in HELD[int(fold)]))]
            final_state = adapter_state(paths)
            for epoch in epochs:
                if epoch < args.epochs:
                    state = torch.load(args.output/f'{objective}-{fold}-e{epoch}.pt',
                                       map_location='cpu', weights_only=True)
                else:
                    state = final_state
                load_adapter(paths, state)
                values, cost = query_vectors(model, tokenizer, evaluation, chosen)
                vector_banks[epoch][chosen] = values
                checkpoint = (args.output/f'{objective}-{fold}-e{epoch}.pt' if epoch < args.epochs
                              else args.output/f'{objective}-{fold}.pt')
                profiles[epoch].append(cost | {'fold': fold, 'epoch': epoch,
                                                'adapter_sha256': digest_file(checkpoint)})
            assigned[chosen] = True
        if not assigned.all():
            raise ValueError('The adapter query vectors are incomplete or unnormalized')
        for epoch in epochs:
            vector_bank = vector_banks[epoch]
            if not np.allclose(np.linalg.norm(vector_bank, axis=1), 1, atol=1e-5):
                raise ValueError('The adapter query vectors are unnormalized')
            arm = objective if args.epochs == 2 and not args.snapshots else f'{objective}_e{epoch}'
            np.save(args.output/f'vectors-{arm}.npy', vector_bank)
            results[arm] = profiles[epoch]
    summary = {'query_sha256': metadata['query_sha256'], 'fit_sha256': metadata['fit_sha256'],
               'seed': args.seed, 'reused_fits': bool(args.reuse_fits),
               'queries': [{k: v for k, v in r.items() if k != 'query'} for r in metadata['queries']],
               'fits': fits, 'query_profiles': results, 'arms': list(results), 'gpu': torch.cuda.get_device_name(),
               'query_dtype': 'bfloat16', 'document_space': 'original fixed mxbai embeddings'}
    if args.fusion_targets:
        summary['fusion_targets_sha256'] = args.fusion_target_sha256
    (args.output/'summary.json').write_text(json.dumps(summary, indent=2)+'\n', encoding='utf-8')
    print('All query adapters and query embeddings completed', flush=True)


if __name__ == '__main__':
    main()
