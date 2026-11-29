"""Rerun only overlong whole-question views with room for the source excerpt."""

import argparse
from collections import Counter
import json
from pathlib import Path

from replay_independent_evidence_tail import FOCAL, digest, infer, key, prepare, read, write


QUERY_CAP = 384
PROMPT_CAP = 640


def prompt_counts(rows, tokenizer, focused=False):
    from run_qwen3_rerank import INSTRUCT, PREFIX, SUFFIX

    overhead = sum(len(tokenizer.encode(s, add_special_tokens=False)) for s in (PREFIX, SUFFIX))
    max_body = PROMPT_CAP-overhead
    totals = Counter()
    for row in rows:
        queries = row['views'][1:] if focused else row['views'][:1]
        instruction = FOCAL if focused else INSTRUCT
        for request in queries:
            prefix = f'<Instruct>: {instruction}\n<Query>: {request}\n<Document>: '
            offsets = tokenizer([prefix+text for text in row['excerpts']], add_special_tokens=False,
                                return_attention_mask=False, return_offsets_mapping=True,
                                verbose=False)['offset_mapping']
            for body in offsets:
                document_size = sum(end > len(prefix) for _, end in body)
                visible_size = sum(end > len(prefix) for _, end in body[:max_body])
                totals.update(model_inputs=1, prompt_tokens=min(len(body), max_body)+overhead,
                              truncated_inputs=int(len(body)>max_body),
                              no_excerpt_visible=int(document_size>0 and visible_size==0),
                              document_tokens=document_size, document_tokens_kept=visible_size)
    return totals


def main():
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('archive-dir', 'reserve-offers', 'checkpoint', 'scores', 'output'):
        parser.add_argument('--'+name, required=True, type=Path)
    args = parser.parse_args()
    frozen = read(args.scores)
    rows, _ = prepare(args.archive_dir, args.reserve_offers)
    if (digest(rows) != frozen['input_sha256'] or args.checkpoint.name != frozen['checkpoint']
            or frozen['cost']['input_cap'] != PROMPT_CAP):
        raise ValueError('The sensitivity check requires the original 640-token score bank')
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True)
    original = []
    capped = []
    for row in rows:
        if len(row['docs']) <= 10:
            continue
        tokens = tokenizer.encode(row['query'], add_special_tokens=False, verbose=False)
        if len(tokens) <= QUERY_CAP:
            continue
        cut = QUERY_CAP//2
        start = tokenizer.decode(tokens[:cut])
        finish = tokenizer.decode(tokens[-cut:])
        view = start.rstrip() + '\n[Middle omitted]\n' + finish.lstrip()
        original.append(row)
        capped.append(row | {'views': [view]})
    before = prompt_counts(original, tokenizer)
    after = prompt_counts(capped, tokenizer)
    print(f'{len(capped)} questions require a head-and-tail query crop.', flush=True)
    scores, delta_cost = infer(capped, args.checkpoint, frozen['cost']['batch_size'], PROMPT_CAP)
    alternatives = {key(row): (row['docs'], margins[0])
                    for row, margins in zip(capped, scores, strict=True)}
    for row in frozen['rows']:
        if key(row) in alternatives:
            docs, margins = alternatives[key(row)]
            if docs != row['docs']:
                raise ValueError(f'Misaligned alternative rows for {key(row)}')
            row['margins'][0] = margins
    if (before['model_inputs'] != after['model_inputs'] or
            any(after[k] != delta_cost[k] for k in ('model_inputs', 'prompt_tokens', 'truncated_inputs'))):
        raise ValueError('Prompt counts disagree with the score bank')
    active = [r for r in rows if len(r['docs']) > 10]
    whole = prompt_counts(active, tokenizer)
    focus = prompt_counts(active, tokenizer, focused=True)
    if any(whole[k]+focus[k] != frozen['cost'][k]
           for k in ('model_inputs', 'prompt_tokens', 'truncated_inputs')):
        raise ValueError('Visibility audit does not reproduce the retained prompt budget')
    summary = {'affected_questions': len(capped), 'question_token_cap_before_marker': QUERY_CAP,
               'same_bank_prompt_tokens': frozen['cost']['prompt_tokens']-before['prompt_tokens']+
                                          delta_cost['prompt_tokens'],
               'before': before, 'after': after, 'whole_input_visibility': whole,
               'focused_input_visibility': focus,
               'changed_inputs_sha256': digest(capped), 'rescore_cost': delta_cost}
    write(args.output, frozen | {'prompt_budget_sensitivity': summary})
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
