"""Measure pair-judge decisions under recorded CE drift and a shorter batch schedule."""

import argparse
import json
from pathlib import Path
from time import perf_counter

from build_maintained_shortlists import read_text
from expand_actions3 import B, judge_inputs, score
from score_anchor_inference import file_sha, load, write_checkpoint


KEYS = ('slot', 'incumbent', 'challenger')
TOKENIZER_SHA = 'aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4'
PINNED_WEIGHTS = dict(zip([f'model-0000{i}-of-00003.safetensors' for i in (1, 2, 3)], (
    '75311d91bb08cf0b882913da464a1e722a31fb44db35208663487efb7a3d8ed6',
    '0b48adbb1f60e901153d91907ba11ce63bd4b8b584482e730f48808d055dfba1',
    '7dd39ccca5e4de123c74c14af44c9bf2eb75df33b4614382af0134528e060d5d'), strict=True))


def action_id(action):
    return [action[k] for k in KEYS]


def row_id(row):
    return row['domain'], row['qid']


def make_fixture(args):
    precision = load(args.precision)
    archive = load(args.archive)['budgets']['18']['per_query']
    if file_sha(args.archive) != precision['actions_archive_sha256']:
        raise ValueError('Archive does not match the fixed cross-device audit')
    ledger = {row_id(r): r['tokens_by_stage']['six_pairs'] for r in load(args.ledger)['per_query']}
    traces = {row_id(r): r for r in precision['rows']}
    sources = {kind: file_sha(getattr(args, kind)) for kind in ('precision', 'archive', 'ledger')}
    rows = []
    for domain in B.DOMAINS:
        folder = args.data_root/domain
        topics = folder/'examples_dev.jsonl'
        corpus = folder/'documents.jsonl'
        hashes = {key: file_sha(path) for key, path in [('topics', topics), ('corpus', corpus)]}
        if any(precision['source_sha256'][domain][key] != value for key, value in hashes.items()):
            raise ValueError(f'Corpus or topics changed for {domain}')
        cases = []
        needed = set()
        for row in archive:
            key = row_id(row)
            if key[0] != domain or key not in traces:
                continue
            comparison = traces[key]['comparisons']['historical_to_bf16']
            old = comparison['reference']
            new = {k: v['proposed'] for k, v in comparison['controls']['full'].items()}
            if [action_id(a) for a in row['actions']] != old['eighteen']:
                raise ValueError(f'Historical action order changed for {key}')
            fp32 = traces[key]['comparisons']['historical_to_fp32']['controls']['full']['six']['proposed']
            missing = [a for a in fp32 if a not in old['eighteen'] and a not in new['eighteen']]
            cases.append((row, old, new, fp32, missing))
            needed.update(doc for action in [*old['eighteen'], *new['eighteen'], *missing] for doc in action[1:])
        if len(cases) != 2:
            raise ValueError(f'Expected two fixed topics in {domain}')
        excerpts = read_text(corpus, needed)
        qids = {case[0]['qid'] for case in cases}
        with topics.open(encoding='utf-8') as stream:
            released = (json.loads(line) for line in stream if line.strip())
            by_id = {r['id']: B.strip_html(r['query']) for r in released if r['id'] in qids}
        for saved, old, new, fp32, missing in cases:
            key = row_id(saved)
            text = by_id[key[1]]
            vocabulary = B.terms(text)
            used = {doc for action in [*old['eighteen'], *new['eighteen'], *missing] for doc in action[1:]}
            passages = {doc: B.passages(excerpts[doc], vocabulary)[0] for doc in used}
            history = [{k: a[k] for k in (*KEYS, 'mp', 'agree')} for a in saved['actions']]
            rows.append(dict(domain=domain, qid=key[1], query=text, passages=passages, archive=history,
                             historical_full=old['eighteen'], historical_six=old['six'], bf16_full=new['eighteen'],
                             bf16_six=new['six'], fp32_six=fp32, fp32_extra=missing, archived_six_tokens=ledger[key]))
    write_checkpoint(args.output, dict(rows=rows, sources_sha256=sources))


def build_rows(rows, arm):
    result = []
    for row in rows:
        actions = []
        for identity in row[arm]:
            slot, incumbent, challenger = identity
            actions.append(dict(slot=slot, incumbent=incumbent, challenger=challenger,
                                inc_text=row['passages'][incumbent], ch_text=row['passages'][challenger]))
        result.append(dict(domain=row['domain'], qid=row['qid'], query=row['query'], actions=actions))
    return result


def winner(actions, selection):
    by_id = {tuple(action_id(a)): a for a in actions}
    selected = [by_id[tuple(a)] for a in selection]
    best = max((a for a in selected if a['agree'] and a['mp'] > .5), key=lambda a: a['mp'], default=None)
    return None if best is None else action_id(best)


def replay_early_stop(args):
    rows = load(args.archive)['budgets']['18']['per_query']
    cases = {}
    for first_score in ('p_fwd', 'p_rev'):
        observations = []
        for row in rows:
            selected = sorted(row['actions'], key=lambda a: (a['slot'], -a['prior']))[:6]
            stop = [a for a in selected if a[first_score] < 1/3]
            keep = [a for a in selected if a[first_score] >= 1/3]
            before = winner(selected, list(map(action_id, selected)))
            after = winner(keep, list(map(action_id, keep)))
            if len(selected) != 6 or any(a['agree'] for a in stop) or before != after:
                raise ValueError(f'Archive violates algebraic stop rule for {row_id(row)}')
            observations.append(dict(domain=row['domain'], qid=row['qid'], skip=len(stop), exact_decision=True))
        skipped = sum(r['skip'] for r in observations)
        cases[first_score] = dict(skipped_prompts=skipped, exact_decisions=len(observations),
                                  queries_with_savings=sum(r['skip'] > 0 for r in observations), rows=observations)
    write_checkpoint(args.output, dict(archive_sha256=file_sha(args.archive), topics=len(rows),
                                       original_prompts=12*len(rows), cases=cases))


def measured_arm(model, tokenizer, rows, options, arm):
    import torch

    batch = 16
    packed = build_rows(rows, arm)
    torch.cuda.reset_peak_memory_stats()
    started = perf_counter()
    cost = dict(batches=0, prompt_tokens=0, padded_tokens=0, prompt_tokens_by_query=[0]*len(rows))
    cost['prompts'] = score(model, tokenizer, packed, batch, options, cost=cost)
    cost['seconds'] = perf_counter()-started
    cost['batch_size'] = batch
    cost['peak_allocated_mib'] = torch.cuda.max_memory_allocated()/2**20
    cost['peak_reserved_mib'] = torch.cuda.max_memory_reserved()/2**20
    for row in packed:
        for action in row['actions']:
            pair = action['p'].values()
            action['mp'] = sum(p['challenger'] for p in pair)/2
            action['agree'] = all(max(p, key=p.get) == 'challenger' for p in pair)
    return [row['actions'] for row in packed], cost


def run(args):
    from transformers import AutoTokenizer

    rows = load(args.fixture)['rows']
    tokenizer_sha = file_sha(args.model/'tokenizer.json')
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, padding_side='left')
    prompts, index = judge_inputs(tokenizer, build_rows(rows, 'historical_six'))
    counts = [0]*len(rows)
    for (row_index, _, _), ids in zip(index, tokenizer(prompts, add_special_tokens=False)['input_ids'], strict=True):
        counts[row_index] += len(ids)
    locked_tokens = [r['archived_six_tokens'] for r in rows]
    if args.pinned and (tokenizer_sha != TOKENIZER_SHA or counts != locked_tokens):
        raise ValueError('Pinned tokenizer or historical six-action token counts disagree')
    report = dict(fixture_sha256=file_sha(args.fixture), tokenizer_sha256=tokenizer_sha,
                  historical_six_prompt_tokens_by_query=counts,
                  exact_historical_token_counts=sum(a == b for a, b in zip(counts, locked_tokens, strict=True)),
                  topics=len(rows), pinned_model=args.pinned and not args.tokens_only)
    if args.tokens_only:
        write_checkpoint(args.output, report)
        return

    import torch
    from transformers import AutoModelForCausalLM, __version__

    weights = {path.name: file_sha(path) for path in sorted(args.model.glob('*.safetensors'))}
    if args.pinned and weights != PINNED_WEIGHTS:
        raise ValueError('Use the pinned Qwen 4B weight shards for the reference audit')
    options = [tokenizer.encode(letter, add_special_tokens=False) for letter in 'ABC']
    if any(len(ids) != 1 for ids in options):
        raise ValueError('Expected three single-token choices')
    start = perf_counter()
    model = AutoModelForCausalLM.from_pretrained(args.model, local_files_only=True, torch_dtype=torch.bfloat16).to('cuda').eval()
    torch.cuda.synchronize()
    load_seconds = perf_counter()-start
    measured = {}
    for arm in ('historical_full', 'bf16_full', 'bf16_six', 'fp32_extra'):
        measured[arm] = measured_arm(model, tokenizer, rows, [ids[0] for ids in options], arm)
        print(arm, measured[arm][1], flush=True)
    results = []
    for i, row in enumerate(rows):
        action_bank = {arm: outcomes[i] for arm, (outcomes, _) in measured.items()}
        patched = {tuple(action_id(a)): a for a in [*action_bank['bf16_full'], *action_bank['fp32_extra'], *row['archive']]}
        decisions = dict(archive=winner(row['archive'], row['historical_six']),
                         historical_full=winner(action_bank['historical_full'], row['historical_six']),
                         bf16_full=winner(action_bank['bf16_full'], row['bf16_six']),
                         bf16_six=winner(action_bank['bf16_six'], row['bf16_six']),
                         bf16_patched=winner(patched.values(), row['bf16_six']),
                         fp32_patched=winner(patched.values(), row['fp32_six']))
        results.append(dict(domain=row['domain'], qid=row['qid'], decisions=decisions,
                            fresh={arm: [{k: a[k] for k in (*KEYS, 'p', 'mp', 'agree')} for a in values]
                                   for arm, values in action_bank.items()}))
    report.update(weights_sha256=weights, model_load_seconds=load_seconds, hardware=torch.cuda.get_device_name(),
                  torch=torch.__version__, transformers=__version__, rows=results,
                  cost={arm: result[1] for arm, result in measured.items()})
    write_checkpoint(args.output, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest='mode', required=True)
    prepare = modes.add_parser('prepare')
    for name in ('data-root', 'precision', 'archive', 'ledger', 'output'):
        prepare.add_argument(f'--{name}', type=Path, required=True)
    execution = modes.add_parser('run')
    for name in ('fixture', 'model', 'output'):
        execution.add_argument(f'--{name}', type=Path, required=True)
    execution.add_argument('--tokens-only', action='store_true')
    execution.add_argument('--pinned', action='store_true')
    replay = modes.add_parser('replay-early-stop')
    for name in ('archive', 'output'):
        replay.add_argument(f'--{name}', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Use a fresh output file')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    {'prepare': make_fixture, 'run': run, 'replay-early-stop': replay_early_stop}[args.mode](args)


if __name__ == '__main__':
    main()
