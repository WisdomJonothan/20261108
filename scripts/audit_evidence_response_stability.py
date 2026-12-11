"""Separate reader generation from ordinal grading under different batch sizes."""

import argparse
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from statistics import mean
from time import perf_counter

from audit_pinned_pointwise_models import key, read, sha, write
from audit_rejected_swap_evidence import read_documents
from benchmark_pairwise_replacement_v2 import terms
from build_temporal_confirmation import locked_consensus
from eval_evidence_reasoner import INSTRUCTION, verified
from replay_anchor_fallback import index
from score_specialist_shortlists import evidence


REVISION = 'cdbee75f17c01a7cc42f958dc650907174af0554'
COMPARISONS = (
    ('captured_grade8', 'recorded'),
    ('captured_grade4', 'captured_grade8'),
    ('fresh_grade8', 'captured_grade8'),
    ('fresh_grade4', 'captured_grade4'),
    ('fresh_grade4', 'fresh_grade8'),
)


def new_replies(torch, model, tokenizer, prompts):
    replies, counts = [], []
    for start in range(0, len(prompts), 4):
        input_batch = tokenizer(prompts[start:start+4], padding=True, add_special_tokens=False,
                                return_tensors='pt').to(model.device)
        width = input_batch.input_ids.shape[-1]
        if width + 88 > 4096:
            raise ValueError('Evidence assessment exceeds the original token limit')
        output = model.generate(**input_batch, max_new_tokens=80, do_sample=False, top_k=None,
                                top_p=None, temperature=None, pad_token_id=tokenizer.pad_token_id)
        replies.extend(tokenizer.batch_decode(output[:, width:], skip_special_tokens=True))
        counts.extend(input_batch.attention_mask.sum(dim=1).tolist())
    return replies, counts


def rate(torch, model, tokenizer, rating_ids, tiers, prompts, batch_size):
    grades, counts = [], []
    for start in range(0, len(prompts), batch_size):
        batch = tokenizer(prompts[start:start+batch_size], padding=True, add_special_tokens=False,
                          return_tensors='pt').to(model.device)
        raw = model(**batch, use_cache=False, logits_to_keep=1).logits[:, -1, rating_ids].float()
        grades.extend((raw.softmax(-1) @ tiers).cpu().tolist())
        counts.extend(batch.attention_mask.sum(dim=1).tolist())
    return grades, counts


def measure(torch, batch_size, fn, *args):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    began = perf_counter()
    values, counts = fn(*args)
    torch.cuda.synchronize()
    cost = {'logical_calls': len(counts), 'batches': (len(counts)+batch_size-1)//batch_size,
            'prompt_tokens': sum(counts), 'seconds': perf_counter()-began,
            'peak_allocated_mib': torch.cuda.max_memory_allocated()/2**20,
            'peak_reserved_mib': torch.cuda.max_memory_reserved()/2**20}
    return values, counts, cost


def summarize(rows):
    observations = [o for row in rows for o in row['observations'].values()]
    summary = {'topics': len(rows), 'documents': len(observations),
               'changed_replies': sum(not o['same_reply'] for o in observations),
               'changed_quote_flags': sum(o['captured_verified'] != o['fresh_verified'] for o in observations),
               'comparisons': {}}
    for a, b in COMPARISONS:
        errors = [abs(o['grades'][a] - o['grades'][b]) for o in observations]
        summary['comparisons'][f'{a}_vs_{b}'] = {
            'changed_grades': sum(e != 0 for e in errors), 'mae': mean(errors), 'max_error': max(errors),
            'changed_orders': sum(r['rankings'][a] != r['rankings'][b] for r in rows),
            'changed_member_sets': sum(set(r['rankings'][a]) != set(r['rankings'][b]) for r in rows)}
    return summary


def run(args):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    files = {name: args.work / path for name, path in (
        ('manifest', 'live-reasoner14.json'), ('captured', 'evidence-live.json'),
        ('bundle', 'live-pending.json'), ('comparison', 'chain-comparison.json'))}
    hashes = {k: sha(path) for k, path in files.items()}
    comparison = read(files['comparison'])
    captured = read(files['captured'])
    if (comparison['lock_sha256'] != sha(args.lock) or comparison['score_sha256']['grades'] != hashes['captured']
            or captured['instruction'] != INSTRUCTION or captured['evidence_mode'] != 'dispersed'
            or captured['model'] != args.model.name or (captured.get('direct_only') is not False)):
        raise ValueError('Use the original rehearsal and its pinned evidence reader')
    source = read(files['manifest'])['queries']
    saved = index(captured)
    bundles = index({'per_query': read(files['bundle'])['queries']})
    final = index({'per_query': comparison['rows']})
    if (len(source) != 26 or len({r['domain'] for r in source}) != 13
            or not (saved.keys() == bundles.keys() == final.keys() == set(map(key, source)))):
        raise ValueError('Use the full 26-question packet to preserve original batch boundaries')
    provenance = read(args.model/'manifest.private.json')
    if provenance['revision'] != REVISION:
        raise ValueError('Changed model revision')

    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16,
                                                local_files_only=True).to('cuda').eval()
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, padding_side='left')
    encodings = [tokenizer.encode(letter, add_special_tokens=False) for letter in '0123']
    if any(len(x) != 1 for x in encodings) or len({x[0] for x in encodings}) != 4:
        raise ValueError('Expected four distinct rating tokens')
    ids = [x[0] for x in encodings]
    tiers = torch.arange(4, device=model.device, dtype=torch.float32)
    groups = defaultdict(list)
    for row in source:
        groups[row['domain']].append(row)
    rows, costs = [], {}
    with torch.inference_mode():
        for domain, topics in sorted(groups.items()):
            texts = read_documents(args.work/'data'/domain/'documents.jsonl', {d for r in topics for d in r['docs']})
            prompts, excerpts, entries = [], [], []
            for row in topics:
                bank = saved[key(row)]['observations']
                if list(bank) != row['docs'] or bundles[key(row)]['evidence_docs'] != row['docs'] or len(bank) != 14:
                    raise ValueError(f'Changed evidence order on {key(row)}')
                query = row['query']
                vocab = terms(query)
                for doc, item in bank.items():
                    passage = evidence(texts[doc], vocab, 'dispersed')
                    content = f'{INSTRUCTION}\n\nQuestion\n{query}\n\nDocument\n{passage}'
                    prompts.append(tokenizer.apply_chat_template([{'role': 'user', 'content': content}],
                                                                tokenize=False, add_generation_prompt=True,
                                                                enable_thinking=False))
                    excerpts.append(passage)
                    entries.append(item)
            captured_replies = [entry['response'] for entry in entries]
            captured_prompts = [p + t + '\nRating: ' for p, t in zip(prompts, captured_replies, strict=True)]
            captured_lengths = tokenizer(captured_prompts, add_special_tokens=False)['input_ids']
            if [len(v) for v in captured_lengths] != [r['input_tokens'][2] for r in entries]:
                raise ValueError(f'Captured rating prompt lengths changed in {domain}')
            fresh, counts, generation_cost = measure(torch, 4, new_replies, torch, model, tokenizer, prompts)
            if counts != [r['input_tokens'][1] for r in entries]:
                raise ValueError(f'Generation token lengths changed in {domain}')
            fresh_prompts = [p + t + '\nRating: ' for p, t in zip(prompts, fresh, strict=True)]
            domain_costs, values = {'generate4': generation_cost}, {}
            for bank, rated in (('captured', captured_prompts), ('fresh', fresh_prompts)):
                for batch in (8, 4):
                    name = f'{bank}_grade{batch}'
                    values[name], _, domain_costs[name] = measure(torch, batch, rate, torch, model, tokenizer, ids, tiers, rated, batch)
            costs[domain] = domain_costs
            observations = []
            for i, (entry, passage, text) in enumerate(zip(entries, excerpts, fresh, strict=True)):
                if verified(entry['response'], passage) != entry['verified']:
                    raise ValueError(f'Changed captured quotation verification in {domain}')
                observations.append({'grades': {'recorded': entry['reasoned']} | {k: v[i] for k, v in values.items()},
                                     'direct': entry['direct'], 'same_reply': text == entry['response'],
                                     'fresh_verified': verified(text, passage), 'captured_verified': entry['verified'],
                                     'captured_reply_sha256': sha256(entry['response'].encode()).hexdigest(),
                                     'fresh_reply_sha256': sha256(text.encode()).hexdigest()})
            for i, row in enumerate(topics):
                obs = dict(zip(row['docs'], observations[14*i:14*(i+1)], strict=True))
                bundle = bundles[key(row)]
                rankings = {}
                for arm in observations[0]['grades']:
                    used = {d: dict(direct=o['direct'], reasoned=o['grades'][arm],
                                    verified=o['fresh_verified' if arm.startswith('fresh_') else 'captured_verified'])
                            for d, o in obs.items()}
                    rankings[arm] = locked_consensus(bundle['docs'], bundle['pointwise_8b'], bundle['reference'],
                                                     bundle['evidence_docs'], used)[-1]
                if rankings['recorded'] != final[key(row)]['final']:
                    raise ValueError(f'Captured ranking does not replay on {key(row)}')
                rows.append({'domain': domain, 'qid': row['qid'], 'rankings': rankings, 'observations': obs})
            print(domain, len(rows), '/ 26 questions', flush=True)
    return {'summary': summarize(rows), 'rows': rows, 'costs': costs, 'sources': hashes | {'lock': sha(args.lock)},
            'runtime': {'gpu': torch.cuda.get_device_name(), 'torch': str(torch.__version__), 'model_revision': REVISION},
            'paid_api_calls': 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('work', 'model', 'lock', 'output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Use a fresh output path')
    result = run(args)
    write(args.output, result)
    print(result['summary'])


if __name__ == '__main__':
    main()
