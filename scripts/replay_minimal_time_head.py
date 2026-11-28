"""Replay minimal time edits on unchanged natural-query candidate lists."""

import argparse
from collections import Counter
import hashlib
import json
from math import isfinite
from pathlib import Path
import re

import numpy as np

from eval_event_date_windows import write_gz
from replay_anchor_cap import z
from replay_conditional_rank_fusion import key, labels, measure, rank_feature
from replay_contrastive_evidence_admission import read
from replay_incumbent_evidence import effect, macro
from replay_question_contrast_head import HEAD, digest, input_sets, swap


SELECTABLE = re.compile(r'\b(before|after|prior to|subsequent to|earlier than|later than|following)\b', re.I)
EDITS = {'before': ('after', 'prior to'),
         'after': ('before', 'subsequent to'),
         'prior to': ('after', 'before')}
VIEWS = ('full', 'focus', 'reverse', 'paraphrase', 'focus_note', 'reverse_note')
ARMS = ('current', 'full', 'focus', 'reverse', 'paraphrase', 'focus_note', 'reverse_note', 'stable',
        'scale_control', 'paraphrase_adjusted')
NOTE_YEARS = (1885, 1957, 1999, 2024)


def focus_options(text):
    return [s.strip() for s in re.split(r'(?<=[.?!])\s+', text)
            if s.strip().endswith('?') and SELECTABLE.search(s)]


def question_variants(focus):
    matches = list(SELECTABLE.finditer(focus))
    if len(matches) != 1 or matches[0][0].lower() not in EDITS:
        raise ValueError('Expected one approved ordering relation')
    match = matches[0]
    raw = match[0]
    words = EDITS[raw.lower()]
    if raw.isupper():
        words = tuple(word.upper() for word in words)
    elif raw[0].isupper():
        words = tuple(word.capitalize() for word in words)
    return tuple(focus[:match.start()] + word + focus[match.end():] for word in words)


def note(doc):
    index = hashlib.sha256(doc.encode()).digest()[0] % len(NOTE_YEARS)
    return f'\nUnrelated archive maintenance note: a cataloging trial took place in {NOTE_YEARS[index]}.'


def recoded_query(tokenizer, text):
    ids = tokenizer.encode(text, add_special_tokens=False, truncation=True, max_length=192)
    return tokenizer.decode(ids, skip_special_tokens=True)


def passage_prefix(tokenizer, text, budget, suffix):
    tokens = tokenizer.encode(text, add_special_tokens=False, verbose=False)
    if len(tokenizer.encode(text + suffix, add_special_tokens=False, verbose=False)) <= budget:
        return text, False
    limit = budget - len(tokenizer.encode(suffix, add_special_tokens=False))
    while limit > 0:
        prefix = tokenizer.decode(tokens[:limit], skip_special_tokens=True)
        if len(tokenizer.encode(prefix + suffix, add_special_tokens=False, verbose=False)) <= budget:
            return prefix, True
        limit -= 1
    raise ValueError('Could not preserve a matched source prefix')


def prepare(args):
    from transformers import AutoTokenizer

    manifest = json.loads(args.selection.read_text(encoding='utf-8'))
    selection = {(r['domain'], r['qid']): r for r in manifest['queries']}
    rows = input_sets(args.bank)
    if len(rows) != 883 or len(selection) != len(manifest['queries']):
        raise ValueError('Expected the archived panels and distinct selected topics')
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    specials = tokenizer.num_special_tokens_to_add(pair=True)
    fixed, prompts = [], []
    for source in rows:
        current = source['current']
        head = current[:HEAD]
        row = {k: source[k] for k in ('domain', 'qid', 'panel', 'current', 'prior_score')}
        chosen = selection.get(key(row))
        fixed.append(row | {'selected': chosen is not None})
        if chosen is None:
            continue
        focus = focus_options(source['query'])[chosen['index']]
        if hashlib.sha256(focus.encode()).hexdigest() != chosen['focus_sha256']:
            raise ValueError(f'Reviewed focus differs for {key(row)}')
        foil, para = question_variants(focus)
        texts = dict(zip(VIEWS, (source['query'], focus, foil, para, focus, foil), strict=True))
        encoded = {v: tokenizer.encode(recoded_query(tokenizer, q), add_special_tokens=False)
                   for v, q in texts.items()}
        if any(len(tokenizer.encode(texts[v], add_special_tokens=False)) > 192 for v in VIEWS if v != 'full'):
            raise ValueError(f'Truncated control relation for {key(row)}')
        budget = 512 - specials - max(map(len, encoded.values()))
        cache = dict(zip(source['docs'], source['excerpts'], strict=True))
        excerpts, trimmed = zip(*(passage_prefix(tokenizer, cache[d], budget, note(d)) for d in head), strict=True)
        fixed[-1].update(clipped=sum(trimmed), relation=SELECTABLE.search(focus)[0].lower(),
                         excerpt_hash=digest(excerpts))
        for view in VIEWS:
            snippets = [text + note(doc) if view.endswith('_note') else text for text, doc in zip(excerpts, head)]
            for text in snippets:
                length = len(encoded[view]) + len(tokenizer.encode(text, add_special_tokens=False)) + specials
                if length > 512:
                    raise ValueError(f'Pair exceeds matched budget for {key(row)}/{view}')
            prompts.append(row | {'view': view, 'docs': head, 'sources': [],
                                  'query': texts[view], 'excerpts': snippets})
    if len(prompts) != len(selection)*len(VIEWS):
        raise ValueError('The selection contains topics outside the archived panels')
    fingerprint = digest(prompts)
    print(len(prompts)*HEAD, 'pairs;', len(selection), 'topics;', fingerprint, flush=True)
    write_gz(args.score_inputs, {'queries': len(prompts), 'per_query': prompts})
    return {'input_hash': fingerprint, 'model': args.model.name, 'per_query': fixed}


def anchored_response(current, focus, reverse, paraphrase):
    prior = z(rank_feature(current[:HEAD], current[:HEAD]))
    residual = focus - reverse
    placebo = focus - paraphrase
    # Preserve the scale of the focal likelihood as a floor, even for a tiny residual.
    scale = max(focus.std(), residual.std(), 1e-8)
    differential = (residual - residual[0]) / scale
    word_sensitivity = np.abs(placebo - placebo[0]) / scale
    orders = []
    for score in (prior + differential, prior + differential - word_sensitivity):
        winner = int(np.argmax(score))
        order = current.copy()
        order[0], order[winner] = order[winner], order[0]
        orders.append(order)
    return orders


def rank(fixed, raw):
    by_view = {}
    for record in raw:
        identifier = (key(record),record['view'])
        if identifier in by_view:
            raise ValueError('Duplicate score row')
        by_view[identifier] = record
    expected = {(key(row),view) for row in fixed if row['selected'] for view in VIEWS}
    if by_view.keys() != expected:
        raise ValueError('Score cache and selection contain different topics')
    audit, rows = [], []
    for row in fixed:
        current = row['current']
        rankings = dict.fromkeys(ARMS, current)
        if row['selected']:
            values = {}
            for view in VIEWS:
                record = by_view[key(row),view]
                if record['docs'] != current[:HEAD] or record['current'] != current:
                    raise ValueError('Candidate set changed between variants')
                scores = record['new_scores']
                if len(scores) != HEAD or not all(map(isfinite,scores)):
                    raise ValueError('Invalid score vector')
                values[view] = np.array(scores)
            for view in ('full','focus','focus_note'):
                rankings[view] = swap(current, values[view])
            rankings['reverse'] = swap(current, values['focus'] - values['reverse'])
            rankings['paraphrase'] = swap(current, values['focus'] - values['paraphrase'])
            rankings['reverse_note'] = swap(current, values['focus_note'] - values['reverse_note'])
            rankings['scale_control'], rankings['paraphrase_adjusted'] = anchored_response(
                current, values['focus'], values['reverse'], values['paraphrase'])
            if rankings['reverse'] == rankings['reverse_note']:
                rankings['stable'] = rankings['reverse']
            audit.append({'domain': row['domain'], 'qid': row['qid'],
                          'logits': {v: values[v].tolist() for v in VIEWS}})
        rows.append(row | {'rankings': rankings})
    return rows, audit


def summarize(rows, gold):
    comparisons = [('reverse', name) for name in ('current','full','focus','paraphrase','reverse_note')]
    comparisons += [('reverse_note', 'focus_note'), ('stable', 'current'), ('stable', 'reverse'),
                    ('scale_control', 'reverse'), ('paraphrase_adjusted', 'scale_control'),
                    ('paraphrase_adjusted', 'focus'), ('paraphrase_adjusted', 'current')]
    swaps = {}
    for arm in ARMS:
        counts = Counter(swaps=0, gained=0, lost=0)
        for r in rows:
            before = r['current'][0]
            after = r['rankings'][arm][0]
            rel = gold[key(r)]
            counts.update(swaps=before!=after, gained=after in rel and before not in rel,
                          lost=before in rel and after not in rel)
        swaps[arm] = dict(counts)
    return {'queries': len(rows), 'domains': len({r['domain'] for r in rows}),
            'scores': {a: macro(rows,a) for a in ARMS}, 'changes': swaps,
            'contrasts': {f'{a}_vs_{b}':effect(rows,a,b) for a,b in comparisons}}


def qwen_scores(args):
    from transformers import AutoTokenizer

    from eval_temporal_query_contrast import score_qwen_variants
    from run_qwen3_rerank import INSTRUCT

    batch = read(args.score_inputs)['per_query']
    tokenizer = AutoTokenizer.from_pretrained(args.query_tokenizer, local_files_only=True)
    pairs = [(recoded_query(tokenizer, row['query']), excerpt)
             for row in batch for excerpt in row['excerpts']]
    values, seconds = score_qwen_variants(
        args.model, {'shared': pairs}, {'shared': INSTRUCT}, 3,
        device='cuda', precision='bfloat16')['shared']
    if len(values) != len(batch)*HEAD:
        raise ValueError('Incomplete Qwen scores')
    output = [{k: v for k, v in row.items() if k not in ('excerpts', 'query')}
              | {'new_scores': values[i*HEAD:(i+1)*HEAD]} for i, row in enumerate(batch)]
    print(len(values), 'Qwen pairs;', round(seconds, 2), 'seconds', flush=True)
    return {'model': args.model.name, 'query_tokenizer': args.query_tokenizer.name,
            'input_hash': digest(batch), 'truncation': 'first192', 'inference_seconds': seconds,
            'per_query': output}


def evaluate(args):
    fixed, scored = read(args.fixed), read(args.scores)
    source = scored.get('query_tokenizer', scored['model'])
    if (fixed['model'] != source or scored['truncation'] != 'first192'
            or scored.get('input_hash', fixed['input_hash']) != fixed['input_hash']
            or digest(read(args.score_inputs)['per_query']) != fixed['input_hash']):
        raise ValueError('Expected the frozen matched manifest and scorer')
    rows, raw = rank(fixed['per_query'], scored['per_query'])
    fingerprint = digest(rows)
    gold = labels(rows, args.data_root)
    rows = measure(rows, gold)
    selected = [r for r in rows if r['selected']]
    subsets = {'full_panel': rows, 'selected': selected}
    subsets.update({f'p{n}_selected': [r for r in selected if r['panel'] in ps] for n,ps in (
        (450, {'initial-186','confirm-155','reserve-109'}),
        (242, {'reserve-242'}), (191, {'reserve-191'}))})
    summary = {name: summarize(part,gold) for name,part in subsets.items()}
    control_arms = ('current','focus','paraphrase')
    eligible = all(
        min(sub['contrasts'][f'reverse_vs_{control}']['point'],
            sub['contrasts'][f'reverse_vs_{control}']['minimum_leave_one_domain_out']) > 0
        for sub in summary.values() for control in control_arms)
    changed = sum(r['rankings']['reverse'][0] != r['rankings']['reverse_note'][0] for r in selected)
    print(json.dumps({k:{n:v for n,v in s.items() if n != 'contrasts'} for k,s in summary.items()}, indent=2))
    print('note_changed_winner', changed, 'eligible', eligible, flush=True)
    return {'eligible': eligible, 'model': scored['model'], 'inference_seconds': scored['inference_seconds'],
            'rank_hash': fingerprint,'input_hash': fixed['input_hash'], 'summary': summary,
            'note_changed_winner': changed, 'per_query': rows, 'raw_scores': raw}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest='stage',required=True)
    prep = stages.add_parser('prepare')
    prep.add_argument('--selection',type=Path,required=True)
    prep.add_argument('--bank',type=Path,nargs=3,required=True)
    prep.add_argument('--model',type=Path,required=True)
    ev = stages.add_parser('evaluate')
    for name in ('scores','fixed','data-root'):
        ev.add_argument(f'--{name}',type=Path,required=True)
    qwen = stages.add_parser('score-qwen')
    qwen.add_argument('--query-tokenizer',type=Path,required=True)
    qwen.add_argument('--model',type=Path,required=True)
    for stage in (prep,ev,qwen):
        stage.add_argument('--score-inputs',type=Path,required=True)
        stage.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    if args.output.exists() or args.stage == 'prepare' and args.score_inputs.exists():
        parser.error('Use fresh output paths.')
    actions = {'prepare': prepare, 'evaluate': evaluate, 'score-qwen': qwen_scores}
    write_gz(args.output, actions[args.stage](args))


if __name__ == '__main__':
    main()
