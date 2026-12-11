"""Run the same four-layout judge on native and independent inputs with a compact model."""

import argparse
from collections import defaultdict
from pathlib import Path
from time import perf_counter

from audit_rank8_factorial_layout import MAPPINGS, preflight, render
from audit_retained_evidence_pair import descriptor
from score_anchor_inference import file_sha, load, write_checkpoint


PANELS = {'reserve-109': 109, 'reserve-242': 242, 'musique': 192, 'multihop_news': 42}


def input_groups(args):
    files = ((args.native, args.native_lock), (args.external, args.external_lock))
    groups, source_hashes = defaultdict(list), {}
    for fixture, lock_file in files:
        locked, source = load(lock_file), load(fixture)['rows']
        lock_sha, fixture_sha = file_sha(lock_file), file_sha(fixture)
        if locked['fixture_sha256'] != fixture_sha or locked['rows'] != [descriptor(r) for r in source]:
            raise ValueError('Use the previously frozen candidate and excerpt inputs')
        for row in source:
            actions = row['actions']
            if [a['challenger'] for a in actions] != row['offers'] or any(a['incumbent'] != row['current'][7] for a in actions):
                raise ValueError('A candidate comparison is not at the registered rank-eight boundary')
            groups[row['panel']].append(row)
        source_hashes[f'{len(source)}_topics'] = dict(lock_sha256=lock_sha, fixture_sha256=fixture_sha)
    if {k: len(v) for k, v in groups.items()} != PANELS or any(len({(r['domain'], r['qid']) for r in g}) != len(g)
                                                             for g in groups.values()):
        raise ValueError('Unexpected native or independent cohort coverage')
    return groups, source_hashes


def verify_model(model_path):
    config = load(model_path/'config.json')
    weights = sorted(model_path.glob('*.safetensors'))
    if config.get('model_type') != 'qwen2' or config.get('hidden_size') != 1536 or len(weights) != 1:
        raise ValueError('The exploratory run uses the compact Qwen2.5 checkpoint')
    return {p.name: file_sha(p) for p in weights}


def prepare(args):
    from transformers import AutoTokenizer

    groups, sources = input_groups(args)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, padding_side='left')
    layouts = {panel: preflight(tokenizer, rows) for panel, rows in groups.items()}
    lock = dict(panels=layouts, queries=PANELS, token_file_sha256=file_sha(args.model/'tokenizer.json'),
                weights=verify_model(args.model), sources=sources,
                factorial_builder_sha256=file_sha(Path(__file__).with_name('audit_rank8_factorial_layout.py')))
    write_checkpoint(args.output, lock)
    print('Frozen panels', {p: sum(c['prompts'] for c in v.values()) for p,v in layouts.items()}, flush=True)


def infer(args):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, __version__

    from expand_actions3 import score

    groups, sources = input_groups(args)
    lock = load(args.lock)
    if (lock['sources'] != sources or lock['weights'] != verify_model(args.model)
            or lock['token_file_sha256'] != file_sha(args.model/'tokenizer.json')
            or lock['factorial_builder_sha256'] != file_sha(Path(__file__).with_name('audit_rank8_factorial_layout.py'))):
        raise ValueError('Use the archived tokenizer, checkpoint and frozen prompts')
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, padding_side='left')
    choices = [tokenizer.encode(letter, add_special_tokens=False) for letter in 'ABC']
    if any(len(c) != 1 for c in choices) or len({c[0] for c in choices}) != 3:
        raise ValueError('Expected three distinct single-token choices')
    option_ids = {'normal': [c[0] for c in choices], 'swapped': [choices[i][0] for i in (1, 0, 2)]}
    identity = dict(lock_sha256=file_sha(args.lock), device=torch.cuda.get_device_name(),
                    transformers=__version__, torch=torch.__version__, batch_size=args.batch)
    started = perf_counter()
    model = AutoModelForCausalLM.from_pretrained(args.model, local_files_only=True, torch_dtype=torch.bfloat16).to('cuda').eval()
    torch.cuda.synchronize()
    setup = perf_counter()-started
    args.checkpoint.mkdir(parents=True, exist_ok=True)
    results = {}
    for panel, rows in groups.items():
        result_rows = [descriptor(row) for row in rows]
        costs = {}
        for mapping in MAPPINGS:
            path = args.checkpoint/f'{panel}-{mapping}.json'
            if path.is_file():
                record = load(path)
                if record['identity'] != identity:
                    raise ValueError(f'Checkpoint identity changed for {panel}/{mapping}')
            else:
                torch.cuda.reset_peak_memory_stats()
                start = perf_counter()
                cost = dict(batches=0, prompt_tokens=0, padded_tokens=0, prompt_tokens_by_query=[0]*len(rows))
                cost['prompts'] = score(model, tokenizer, rows, args.batch, option_ids[mapping],
                                        cost=cost, prompt_builder=render(mapping))
                torch.cuda.synchronize()
                cost.update(seconds=perf_counter()-start, peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                            peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
                record = dict(cost=cost, identity=identity,
                              rows=[[action.pop('p') for action in row['actions']] for row in rows])
                write_checkpoint(path, record)
            costs[mapping] = record['cost']
            expected = lock['panels'][panel][mapping]
            if costs[mapping]['prompts'] != expected['prompts'] or costs[mapping]['prompt_tokens'] != expected['input_tokens']:
                raise ValueError(f'Token or call count changed on {panel}/{mapping}')
            for row, scores in zip(result_rows, record['rows'], strict=True):
                row[mapping] = scores
            print(panel, mapping, costs[mapping]['prompts'], round(costs[mapping]['seconds'], 2), 'seconds', flush=True)
        results[panel] = dict(rows=result_rows, costs=costs)
    write_checkpoint(args.output, dict(panels=results, identity=identity, setup_seconds=setup, paid_api_calls=0))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    stages = cli.add_subparsers(dest='stage', required=True)
    for stage in ('prepare','infer'):
        sub = stages.add_parser(stage)
        for name in ('native', 'native-lock', 'external', 'external-lock', 'model', 'output'):
            sub.add_argument(f'--{name}', type=Path, required=True)
        if stage == 'infer':
            sub.add_argument('--lock', type=Path, required=True)
            sub.add_argument('--checkpoint', type=Path, required=True)
            sub.add_argument('--batch', type=int, default=8)
    args = cli.parse_args()
    if args.output.exists():
        cli.error('Use a new output path')
    (prepare if args.stage == 'prepare' else infer)(args)


if __name__ == '__main__':
    main()
