"""Test masking a copied interrogative against a neighboring word-budget control."""

import argparse
from collections import defaultdict
from difflib import SequenceMatcher
from pathlib import Path
import re
from statistics import mean
from time import perf_counter

import numpy as np

from coverage_cf_bound import ndcg10, read_qrels
from replay_temporal_binding import Scorer, decision, digest, envelope, paired, read, sentences, standardized, write


WORD = re.compile(r'\w+')
HEAD = 4
POLICIES = ('current', 'direct', 'mask_echo', 'mask_placebo')
PLACEHOLDER = '[text omitted]'


def echo(document, query):
    query_words = WORD.findall(query.lower())
    options = []
    for lo, hi in sentences(document):
        unit = document[lo:hi]
        if not unit.endswith('?'):
            continue
        tokens = list(WORD.finditer(unit))
        target = [m.group().lower() for m in tokens]
        compatible = SequenceMatcher(None, target, query_words, autojunk=False).find_longest_match()
        i, _, n = compatible
        if n >= 8 and n / len(tokens) >= .60:
            options.append((n, lo + tokens[i].start(), lo + tokens[i+n-1].end()))
    if not options:
        return None
    n, a, b = max(options, key=lambda x: (x[0], -x[1]))
    view = envelope(document, a, b)
    if view is None:
        return None
    left, right = view
    words = list(WORD.finditer(document[left:right]))
    copied = [m.group().lower() for m in words if a-left <= m.start() and m.end() <= b-left]
    if n != len(copied):
        raise ValueError('Copied text offsets or token counts changed')
    q_shingles = {tuple(query_words[i:i+8]) for i in range(len(query_words)-7)}
    candidate = []
    for start in range(len(words)-n+1):
        c, d = words[start].start()+left, words[start+n-1].end()+left
        if c < b and d > a:
            continue
        other = [m.group().lower() for m in words[start:start+n]]
        if any(tuple(other[i:i+8]) in q_shingles for i in range(len(other)-7)):
            continue
        candidate.append((abs(c+d-a-b), c, d))
    if not candidate:
        return None
    _, c, d = min(candidate)
    original = document[left:right]
    masked = document[left:a]+PLACEHOLDER+document[b:right]
    placebo = document[left:c]+PLACEHOLDER+document[d:right]
    return {'variants': [original, masked, placebo], 'span': [a,b], 'placebo': [c,d],
            'common_view': [left,right], 'words_masked': n}


def inference(args):
    read_started = perf_counter()
    rows = [r for path in args.inputs for r in read(path)['per_query']]
    ids = {(r['domain'],r['qid']) for r in rows}
    if len(rows)!=883 or len(ids)!=883 or any(r['docs'][:10]!=r['current'] for r in rows):
        raise ValueError('Unexpected input archives')
    matches = {(r['domain'],r['qid']):{i:hit for i,d in enumerate(r['excerpts'][:HEAD])
                                       if (hit:=echo(d,r['query'])) is not None}
               for r in rows}
    prep_seconds = perf_counter()-read_started
    model = Scorer(args.kind,args.model)
    recorded, skipped = [], 0
    for row in rows:
        metadata = {k:row[k] for k in ('domain','qid','panel','current')}
        active = matches.get((row['domain'],row['qid']))
        if not active:
            recorded.append(metadata)
            continue
        full, docs = model.full_inputs(row['query'],row['excerpts'][:HEAD])
        if args.kind=='qwen':
            budget = 300
            while (size:=max(model.measured_lengths(full,docs)))>512:
                budget -= max(4,size-508)
                if budget < 16:
                    raise ValueError('Full comparison exceeds model capacity')
                docs = [model.cap(d,budget) for d in row['excerpts'][:HEAD]]
        edits = {i:v for i,v in active.items() if max(model.measured_lengths(full,v['variants'])) <= 512}
        skipped += len(active)-len(edits)
        if not edits:
            recorded.append(metadata)
            continue
        for i,v in edits.items():
            docs[i] = v['variants'][0]
        before, cost = model.score(full,docs)
        measures = [cost]
        scored = {}
        for i,v in edits.items():
            values, stage = model.score(full,v['variants'][1:])
            measures.append(stage)
            scored[str(i)] = {k:v1 for k,v1 in v.items() if k!='variants'} | {
                'hashes':[digest(x) for x in v['variants']], 'scores':values}
        recorded.append(metadata | {'direct':before,'altered':scored,'costs':measures})
    print(args.kind,sum('direct' in r for r in recorded),'scored topics,',skipped,'overlong edit(s)',flush=True)
    return {'model':args.model.name,'kind':args.kind,'gpu':model.torch.cuda.get_device_name(),
            'prepared_seconds':prep_seconds,'load_seconds':model.load_seconds,
            'overlong_edits':skipped,'rows':recorded}


def rank(row):
    base = row['current']
    ranks = dict.fromkeys(POLICIES,base)
    if 'direct' not in row:
        return ranks
    values = np.asarray(row['direct'])
    prior = standardized([1/np.log2(i+2) for i in range(HEAD)])
    full = standardized(values) + prior
    spread = max(float(values.std()),1.e-8)
    ranks['direct'] = decision(base,full)
    for j,arm in enumerate(POLICIES[2:]):
        change = np.zeros(HEAD)
        for i,edit in row['altered'].items():
            change[int(i)] = (edit['scores'][j]-values[int(i)])/spread
        ranks[arm] = decision(base,full+change.clip(-1,1))
    return ranks


def evaluate(args):
    cache = read(args.scores)
    rows = [r | {'rankings':rank(r)} for r in cache['rows']]
    rank_hash = digest([r['rankings'] for r in rows])
    print('frozen rank digest',rank_hash,flush=True)
    gold = {d:read_qrels(args.data/d/'qrels_train.txt') for d in {r['domain'] for r in rows}}
    raw_score_changes = defaultdict(list)
    for r in rows:
        expected = gold[r['domain']][r['qid']]
        r['ndcg'] = {k:ndcg10(v,expected) for k,v in r['rankings'].items()}
        for i,v in r.get('altered',{}).items():
            pos = int(i)
            status = 'judged_positive' if r['current'][pos] in expected else 'benchmark_zero'
            raw_score_changes[status].append([s-r['direct'][pos] for s in v['scores']])
    result = {}
    active = [r for r in rows if 'direct' in r]
    for name, group in ('all',rows),('selected',active):
        result[name] = {'n':len(group),'macro':{a:mean(mean(r['ndcg'][a] for r in group if r['domain']==d)
                                                       for d in {r['domain'] for r in group}) for a in POLICIES},
                        'effects':{f'{a}_minus_{b}':paired(group,a,b) for a,b in
                                   (('direct','current'),('mask_echo','current'),('mask_echo','direct'),
                                    ('mask_echo','mask_placebo'))}}
    stages = [cost for r in active for cost in r['costs']]
    costs = {k:sum(c[k] for c in stages) for k in ('prompts','forward_batches','prompt_tokens','seconds')}
    costs['peak_allocated_mib'] = max(c['peak_allocated_mib'] for c in stages)
    print(cache['kind'],result['all']['macro'], 'selected',len(active),flush=True)
    return {k:v for k,v in cache.items() if k!='rows'} | result | {'rank_hash':rank_hash,'cost':costs,
            'score_changes':dict(raw_score_changes),'per_query':rows}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    modes = cli.add_subparsers(dest='stage',required=True)
    s = modes.add_parser('score')
    s.add_argument('--inputs',type=Path,nargs=3,required=True)
    s.add_argument('--kind',choices=('mixedbread','qwen'),required=True)
    s.add_argument('--model',type=Path,required=True)
    e = modes.add_parser('evaluate')
    e.add_argument('--scores',type=Path,required=True)
    e.add_argument('--data',type=Path,required=True)
    for p in (s,e):
        p.add_argument('--output',type=Path,required=True)
    args = cli.parse_args()
    if args.output.exists():
        cli.error('Use a fresh output path')
    write(args.output,(inference if args.stage=='score' else evaluate)(args))


if __name__=='__main__':
    main()
