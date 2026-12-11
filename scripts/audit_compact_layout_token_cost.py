"""Measure exact token budgets of full and selectively repeated layout judgments."""

import argparse
from hashlib import sha256
from pathlib import Path
from statistics import mean

from audit_rank8_factorial_layout import MAPPINGS, render
from audit_retained_evidence_pair import key
from conditional_residual_retrieval import file_sha, load as load_gzip, save
from run_compact_rank8_layout import input_groups
from score_anchor_inference import load
from score_rank8_factorial_layout import LAYOUTS


def freeze(args):
    from transformers import AutoTokenizer

    from expand_actions3 import judge_inputs

    groups, sources = input_groups(args)
    lock = load(args.lock)
    if lock['sources']!=sources or lock['token_file_sha256']!=file_sha(args.model/'tokenizer.json'):
        raise ValueError('Use the compact pilot tokenizer and frozen fixtures')
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, padding_side='left')
    panels = {}
    for panel, rows in groups.items():
        lengths = [dict(domain=r['domain'], qid=r['qid'], offers=r['offers'], tokens={}) for r in rows]
        for mapping in MAPPINGS:
            prompts, index = judge_inputs(tokenizer, rows, prompt_builder=render(mapping))
            expected = lock['panels'][panel][mapping]
            actual = sha256('\0'.join(prompts).encode()).hexdigest()
            if actual != expected['prompts_sha256']:
                raise ValueError(f'Rendered prompts changed in {panel}/{mapping}')
            ids = tokenizer(prompts, add_special_tokens=False, truncation=False)['input_ids']
            if len(ids) != expected['prompts'] or sum(map(len, ids)) != expected['input_tokens']:
                raise ValueError(f'Unpadded token budget differs in {panel}/{mapping}')
            for (topic, offer, reversed_order), encoded in zip(index, ids, strict=True):
                store = lengths[topic]['tokens'].setdefault(rows[topic]['offers'][offer], {})
                store[f'{mapping}_{"rev" if reversed_order else "fwd"}'] = len(encoded)
        panels[panel] = lengths
    save(args.output, dict(panels=panels, lock_sha256=file_sha(args.lock)))


def count_policy(tokens, reading):
    return sum(v[f'{mapping}_{direction}'] for v in tokens.values() for mapping,direction in reading)


def summarize(rows, frozen, panel):
    by_key = {key(r):r for r in rows}
    if len(by_key)!=len(frozen['rows']) or by_key.keys()!={key(r) for r in frozen['rows']}:
        raise ValueError(f'Token costs and frozen predictions use different questions on {panel}')
    totals, actual_padded, observed = [], {m:0 for m in MAPPINGS}, {m:0 for m in MAPPINGS}
    for after in frozen['rows']:
        row = by_key[key(after)]
        tokens = row['tokens']
        if row['offers'] != after['offers']:
            raise ValueError(f'Mismatched document order on {key(row)}')
        core = {arm:count_policy(tokens, views) for arm,views in LAYOUTS.items()}
        for arm, doc in after['extra_pair'].items():
            core[arm] = core['diagonal'] + tokens[doc]['swapped_fwd'] + tokens[doc]['swapped_rev']
        totals.append(dict(domain=row['domain'], qid=row['qid'], totals=core))
        for m in MAPPINGS:
            lengths = [values[f'{m}_{d}'] for values in tokens.values() for d in ('fwd','rev')]
            observed[m] += sum(lengths)
            actual_padded[m] += max(lengths)*len(lengths)
    for m in MAPPINGS:
        costs = frozen['costs'][m]
        if observed[m]!=costs['prompt_tokens'] or actual_padded[m]!=costs['padded_tokens']:
            raise ValueError(f'Executed workload does not match the measured prompts on {panel}/{m}')
    return dict(queries=len(totals), measured_batch8_padded_tokens=actual_padded,
                measured_unpadded_tokens=observed, simulated_unpadded_tokens_per_question={
                    arm:mean(r['totals'][arm] for r in totals) for arm in totals[0]['totals']}, rows=totals)


def score(args):
    source = load_gzip(args.tokens)
    frozen = load_gzip(args.predictions)
    if source['lock_sha256'] != frozen['lock_sha256'] or frozen['batch_size'] != 8:
        raise ValueError('Token and prediction locks differ')
    panels = {p:summarize(source['panels'][p],panel,p) for p,panel in frozen['panels'].items()}
    save(args.output, dict(panels=panels, tokens_sha256=file_sha(args.tokens),
                           predictions_sha256=file_sha(args.predictions), added_model_calls=0,
                           added_gpu_seconds=0, paid_api_calls=0))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    modes = cli.add_subparsers(dest='stage', required=True)
    for name, required in (('freeze', ('native','native-lock','external','external-lock','model','lock')),
                           ('score', ('tokens','predictions'))):
        mode = modes.add_parser(name)
        for option in (*required, 'output'):
            mode.add_argument('--'+option, type=Path, required=True)
    args = cli.parse_args()
    if args.output.exists():
        cli.error('Use a new output path')
    (freeze if args.stage=='freeze' else score)(args)


if __name__ == '__main__':
    main()
