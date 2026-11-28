"""Test whether temporal and topical ranking signals agree on a source passage."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

from eval_event_date_windows import write_gz
from replay_anchor_cap import z
from replay_conditional_rank_fusion import key, labels, measure
from replay_contrastive_evidence_admission import read
from replay_incumbent_evidence import effect, macro
from replay_minimal_time_head import recoded_query
from replay_question_contrast_head import HEAD, digest, swap


VIEWS = ('full', 'focus', 'reverse', 'paraphrase')
ARMS = ('current', 'direct_window', 'separate', 'same', 'shuffled', 'paraphrase')
WINDOW_WORDS = 72
STRIDE_WORDS = 48


def windows(passage):
    result = []
    for piece, section in enumerate(passage.split('[Additional excerpt]')):
        words = section.split()
        if not words:
            continue
        last = max(0, len(words) - WINDOW_WORDS)
        for start in sorted({*range(0, last+1, STRIDE_WORDS), last}):
            text = ' '.join(words[start:start+WINDOW_WORDS])
            result.append(({'piece': piece, 'word_offset': start, 'words': len(text.split()),
                            'sha256': hashlib.sha256(text.encode()).hexdigest()}, text))
    return result or [({'piece': 0, 'word_offset': 0, 'words': 0,
                        'sha256': hashlib.sha256(b'').hexdigest()}, '')]


def prepare(args):
    from transformers import AutoTokenizer

    base, inputs = read(args.base), read(args.prior_inputs)['per_query']
    if base['input_hash'] != digest(inputs):
        raise ValueError('Expected the original matched natural-query prompt cache')
    indexed = {(key(r), r['view']): r for r in inputs}
    if len(indexed) != len(inputs):
        raise ValueError('Duplicate source input')
    token = AutoTokenizer.from_pretrained(args.query_tokenizer, local_files_only=True)
    specials = token.num_special_tokens_to_add(pair=True)
    rows, prompts = [], []
    for frozen in base['per_query']:
        row = {name: frozen[name] for name in ('domain','qid','panel','current','prior_score','selected')}
        rows.append(row)
        if not row['selected']:
            continue
        before = indexed[key(row),'focus']
        if before['docs'] != row['current'][:HEAD]:
            raise ValueError('The head candidates changed')
        identities, passages, layout = [], [], {}
        for d, excerpt in zip(before['docs'], before['excerpts'], strict=True):
            pieces = windows(excerpt)
            layout[d] = [span for span, _ in pieces]
            identities.extend(f'{d}#{i}' for i in range(len(pieces)))
            passages.extend(text for _, text in pieces)
        row['layout'] = layout
        max_passage = max(map(len, token(passages, add_special_tokens=False, verbose=False)['input_ids']))
        for view in VIEWS:
            start = indexed[key(row),view]
            if start['docs'] != before['docs'] or start['excerpts'] != before['excerpts']:
                raise ValueError('The source text is not matched between views')
            query = start['query']
            query_len = len(token.encode(recoded_query(token, query), add_special_tokens=False))
            if query_len + max_passage + specials > 512:
                raise ValueError(f'Window would be truncated on {key(row)}/{view}')
            prompts.append({k: row[k] for k in ('domain','qid','panel','current','prior_score')} |
                           {'view': view, 'docs': identities, 'sources': [], 'query': query,
                            'excerpts': passages})
    signature = digest(prompts)
    print(sum(len(r['docs']) for r in prompts), 'pairs;', len(prompts)//len(VIEWS), 'queries;', signature,
          flush=True)
    write_gz(args.score_inputs, {'queries': len(prompts), 'per_query': prompts})
    return {'input_hash': signature, 'query_tokenizer': args.query_tokenizer.name, 'per_query': rows}


def score_qwen(args):
    from transformers import AutoTokenizer

    from eval_temporal_query_contrast import score_qwen_variants
    from run_qwen3_rerank import INSTRUCT

    inputs = read(args.score_inputs)['per_query']
    token = AutoTokenizer.from_pretrained(args.query_tokenizer, local_files_only=True)
    pairs = [(recoded_query(token, row['query']), text) for row in inputs for text in row['excerpts']]
    vals, seconds = score_qwen_variants(args.model, {'windows': pairs}, {'windows': INSTRUCT}, 3,
                                      device='cuda', precision='bfloat16')['windows']
    iterator = iter(vals)
    raw = [{k: v for k,v in row.items() if k not in ('excerpts','query')}
           | {'new_scores': [next(iterator) for _ in row['docs']]} for row in inputs]
    if next(iterator, None) is not None:
        raise ValueError('Extra window logits')
    print(len(vals), 'Qwen pairs;', round(seconds,2), 'seconds', flush=True)
    return {'model': args.model.name, 'query_tokenizer': args.query_tokenizer.name,
            'input_hash': digest(inputs), 'inference_seconds': seconds, 'per_query': raw}


def signals(raw, sizes):
    full = z(raw['full'])
    reversal = raw['focus'] - raw['reverse']
    synonym = raw['focus'] - raw['paraphrase']
    scale = max(raw['full'].std(), reversal.std(), 1e-8)
    time = (reversal - reversal.mean()) / scale
    words = (synonym - synonym.mean()) / scale
    bounds = np.cumsum(sizes)[:-1]
    values = {arm: [] for arm in ARMS if arm != 'current'}
    locations = []
    for a,b,p in zip(np.split(full,bounds),np.split(time,bounds),np.split(words,bounds),strict=True):
        values['direct_window'].append(float(a.max()))
        values['separate'].append(float(a.max() + b.max()))
        values['same'].append(float((a+b).max()))
        values['shuffled'].append(float((a+np.roll(b,1)).max()))
        values['paraphrase'].append(float((a+p).max()))
        locations.append({'full': int(a.argmax()), 'contrast': int(b.argmax()),
                          'joined': int((a+b).argmax()),
                          'different_window_penalty': float(a.max()+b.max()-(a+b).max()),
                          'has_shared_maximizer': bool(np.any((a==a.max()) & (b==b.max())))})
    return values, locations


def freeze(fixed, scored):
    index = {(key(r),r['view']):r for r in scored}
    expected = {(key(r),view) for r in fixed if r['selected'] for view in VIEWS}
    if index.keys() != expected or len(index) != len(scored):
        raise ValueError('Missing or duplicate source-window scores')
    ranked, raw_scores = [], []
    for row in fixed:
        current = row['current']
        rankings = dict.fromkeys(ARMS,current)
        if row['selected']:
            sizes = [len(row['layout'][d]) for d in current[:HEAD]]
            expected_docs = [f'{d}#{i}' for d, n in zip(current[:HEAD],sizes,strict=True) for i in range(n)]
            raw = {}
            for view in VIEWS:
                r = index[key(row),view]
                array = np.array(r['new_scores'])
                if (r['docs'] != expected_docs or r['current'] != current
                        or array.shape != (len(expected_docs),) or not np.isfinite(array).all()):
                    raise ValueError(f'Invalid source scores on {key(row)}')
                raw[view] = array
            values, locations = signals(raw,sizes)
            rankings.update({arm: swap(current,v) for arm,v in values.items()})
            raw_scores.append({**dict(zip(('domain','qid'),key(row),strict=True)),
                               'logits': {v: a.tolist() for v,a in raw.items()}, 'locations': locations,
                               'signals': values})
        ranked.append(row | {'rankings': rankings})
    return ranked, raw_scores


def summarize(rows, gold):
    swaps = {}
    for arm in ARMS:
        counts = Counter(changed=0, gained=0, lost=0)
        for row in rows:
            old, new = row['current'][0], row['rankings'][arm][0]
            rel = gold[key(row)]
            counts.update(changed=new!=old, gained=new in rel and old not in rel,
                          lost=old in rel and new not in rel)
        swaps[arm] = dict(counts)
    return {'queries':len(rows), 'domains':len({r['domain'] for r in rows}),
            'scores': {a:macro(rows,a) for a in ARMS}, 'swaps': swaps,
            'contrasts': {a: effect(rows,'same',a) for a in ARMS if a!='same'}}


def mechanism(rows, raw, gold):
    index = {key(row):row for row in rows if row['selected']}
    counts = Counter(multiwindow=0, disjoint=0, source_windows=0, changed_winner=0,
                     preserved_head=0, helped=0, harmed=0, misaligned_positive=0,
                     misaligned_benchmark_zero=0, multiwindow_positive=0, multiwindow_benchmark_zero=0)
    for r in raw:
        row = index[key(r)]
        for d, state in zip(row['current'][:HEAD],r['locations'],strict=True):
            n = len(row['layout'][d])
            counts['source_windows'] += n
            if n > 1:
                counts['multiwindow'] += 1
                label = 'positive' if d in gold[key(row)] else 'benchmark_zero'
                counts[f'multiwindow_{label}'] += 1
                if not state['has_shared_maximizer']:
                    counts['disjoint'] += 1
                    counts[f'misaligned_{label}'] += 1
        independent, same = (row['rankings'][a][0] for a in ('separate','same'))
        counts.update(changed_winner=same!=independent,
                      preserved_head=same==row['current'][0] and same!=independent,
                      helped=row['scores']['same']>row['scores']['separate']+1e-12,
                      harmed=row['scores']['same']<row['scores']['separate']-1e-12)
    return counts


def evaluate(args):
    fixed, scores = read(args.fixed),read(args.scores)
    inputs = read(args.score_inputs)['per_query']
    if (digest(inputs)!=fixed['input_hash']
        or scores.get('input_hash',fixed['input_hash'])!=fixed['input_hash']
        or scores.get('query_tokenizer',scores['model'])!=fixed['query_tokenizer']):
        raise ValueError('Expected fixed window inputs and matched tokenizer')
    rows, raw = freeze(fixed['per_query'],scores['per_query'])
    frozen_hash = digest(rows)
    gold = labels(rows,args.data_root)
    rows = measure(rows,gold)
    summary = {name:summarize(part,gold) for name,part in (
        ('all',rows),('selected',[r for r in rows if r['selected']]))}
    stats = mechanism(rows,raw,gold)
    refs = ('current','separate','direct_window','shuffled','paraphrase')
    eligible = all(min(s['contrasts'][a]['point'],s['contrasts'][a]['minimum_leave_one_domain_out']) > 0
                   for a in refs for s in summary.values())
    print(json.dumps({'model':scores['model'],
                      'summary':{k:{n:v for n,v in s.items() if n!='contrasts'} for k,s in summary.items()},
                      'mechanism':stats,'eligible':eligible},indent=2),flush=True)
    return {'model':scores['model'],'eligible':eligible,'summary':summary,'mechanism':stats,
            'input_hash':fixed['input_hash'],'rank_hash':frozen_hash,
            'per_query':rows,'raw_scores':raw,'inference_seconds':scores['inference_seconds']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest='stage',required=True)
    prep = stages.add_parser('prepare')
    for field in ('base','prior-inputs','query-tokenizer'):
        prep.add_argument(f'--{field}',type=Path,required=True)
    qwen = stages.add_parser('score-qwen')
    for field in ('model','query-tokenizer'):
        qwen.add_argument(f'--{field}',type=Path,required=True)
    evaluate_stage = stages.add_parser('evaluate')
    for field in ('fixed','scores','data-root'):
        evaluate_stage.add_argument(f'--{field}',type=Path,required=True)
    for stage in (prep,qwen,evaluate_stage):
        stage.add_argument('--score-inputs',type=Path,required=True)
        stage.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    if args.output.exists() or args.stage=='prepare' and args.score_inputs.exists():
        parser.error('Use fresh output paths.')
    action = {'prepare':prepare,'score-qwen':score_qwen,'evaluate':evaluate}[args.stage]
    write_gz(args.output,action(args))


if __name__=='__main__':
    main()
