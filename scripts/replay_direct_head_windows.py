"""Confirm the direct passage control on the rest of the archived discovery topics."""

import argparse
import json
from math import isfinite
from pathlib import Path

from eval_event_date_windows import write_gz
from replay_conditional_rank_fusion import key, labels, measure
from replay_contrastive_evidence_admission import read
from replay_incumbent_evidence import effect, macro
from replay_minimal_time_head import passage_prefix, recoded_query
from replay_passage_alignment_head import windows
from replay_question_contrast_head import HEAD, digest, swap


ARMS = ('current','whole','window','agreement')


def build(args):
    from transformers import AutoTokenizer

    excluded = {(r['domain'],r['qid']) for r in json.loads(args.exclude.read_text(encoding='utf-8'))['queries']}
    source = read(args.inputs)['per_query']
    if len(source)!=450 or len({key(r) for r in source})!=450:
        raise ValueError('Expected the archived 450-query population')
    token = AutoTokenizer.from_pretrained(args.model,local_files_only=True)
    specials = token.num_special_tokens_to_add(pair=True)
    rows, prompts = [], []
    for r in source:
        if key(r) in excluded:
            continue
        row = {k:r[k] for k in ('domain','qid','panel','current','prior_score')}
        query = r['query']
        limit = 512 - specials - len(token.encode(recoded_query(token,query),add_special_tokens=False))
        excerpts = dict(zip(r['docs'],r['excerpts'],strict=True))
        docs, texts, sizes = [], [], []
        clipped = 0
        for doc in r['current'][:HEAD]:
            spans = [passage_prefix(token, text, limit, '') for _, text in windows(excerpts[doc])]
            sizes.append(len(spans))
            docs.extend(f'{doc}#{i}' for i in range(len(spans)))
            texts.extend(text for text, _ in spans)
            clipped += sum(shortened for _, shortened in spans)
        rows.append(row | {'sizes':sizes,'clipped':clipped})
        prompts.append(row | {'docs':docs,'sources':[],'query':query,'excerpts':texts})
    if len(rows)!=428:
        raise ValueError('Expected all 428 topics outside the selected time study')
    signature = digest(prompts)
    print(len(rows),'topics;',sum(len(p['docs']) for p in prompts),'pairs;',signature,flush=True)
    write_gz(args.score_inputs,{'queries':len(prompts),'per_query':prompts})
    return {'input_hash':signature,'per_query':rows,'model':args.model.name}


def choose(rows, originals, segmented):
    all_words = {key(r):r for r in originals}
    local = {key(r):r for r in segmented}
    if len(rows)!=len(local) or local.keys()!={key(r) for r in rows}:
        raise ValueError('Fixed evaluation population changed')
    for row in rows:
        original, window = all_words[key(row)], local[key(row)]
        c = row['current']
        if c!=original['current'] or c!=window['current']:
            raise ValueError('Stored rank changed')
        values = dict(zip(original['docs'],original['new_scores'],strict=True))
        whole = swap(c,[values[d] for d in c[:HEAD]])
        expected = [f'{d}#{i}' for d,n in zip(c[:HEAD],row['sizes'],strict=True) for i in range(n)]
        if window['docs']!=expected or not all(map(isfinite,window['new_scores'])):
            raise ValueError('Unexpected windows or non-finite scores')
        scores, offset = [],0
        for count in row['sizes']:
            scores.append(max(window['new_scores'][offset:offset+count]))
            offset += count
        if offset!=len(window['new_scores']):
            raise ValueError('Expected all window scores')
        outcome = swap(c,scores)
        yield row | {'rankings':dict(zip(ARMS,(c,whole,outcome,whole if outcome==whole else c),strict=True))}


def evaluate(args):
    fixed, whole, window = (read(p) for p in (args.fixed,args.whole,args.scores))
    if (fixed['model']!=whole['model'] or fixed['model']!=window['model']
            or fixed['input_hash']!=digest(read(args.score_inputs)['per_query'])
            or any(x.get('truncation','first192')!='first192' for x in (whole,window))):
        raise ValueError('Score cache or matched prompts changed')
    rows = list(choose(fixed['per_query'],whole['per_query'],window['per_query']))
    rank_hash = digest(rows)
    rows = measure(rows,labels(rows,args.data_root))
    parts = {'pooled':rows} | {p:[r for r in rows if r['panel']==p] for p in sorted({r['panel'] for r in rows})}
    summary = {p:{'queries':len(rs),'ndcg':{a:macro(rs,a) for a in ARMS},
                  'contrasts':{a:effect(rs,'window',a) for a in ARMS if a!='window'}}
               for p,rs in parts.items()}
    eligible = all(min(g['contrasts'][a]['point'],g['contrasts'][a]['minimum_leave_one_domain_out'])>0
                   for a in ('whole','current') for g in summary.values())
    print(json.dumps({p:s['ndcg'] for p,s in summary.items()},indent=2),'eligible',eligible,flush=True)
    return {'summary':summary,'eligible':eligible,'model':window['model'],'rank_hash':rank_hash,
            'input_hash':fixed['input_hash'],'raw_scores':window['per_query'],
            'per_query':rows,'inference_seconds':window['inference_seconds']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest='stage',required=True)
    prep = stages.add_parser('prepare')
    ev = stages.add_parser('evaluate')
    for stage,fields in ((prep,('inputs','exclude','model')),(ev,('fixed','whole','scores','data-root'))):
        for name in (*fields,'score-inputs','output'):
            stage.add_argument(f'--{name}',type=Path,required=True)
    args = parser.parse_args()
    if args.output.exists() or args.stage=='prepare' and args.score_inputs.exists():
        parser.error('Use fresh output paths.')
    write_gz(args.output,build(args) if args.stage=='prepare' else evaluate(args))


if __name__=='__main__':
    main()
