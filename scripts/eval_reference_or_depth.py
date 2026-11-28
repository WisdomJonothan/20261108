"""Compare deeper independent reading with context-dependent second-place scoring."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np

from eval_balanced_evidence_pairs import (
    BM25, EXCERPT_WORDS, HEAD, QwenScorer, external, metric, pair_passages, qrels, sample,
)
from benchmark_pairwise_replacement_v2 import passages, terms
from eval_event_date_windows import write_gz
from lib_reteco import read_trec_run
from replay_anchor_cap import z
from replay_contrastive_evidence_admission import read
from replay_question_contrast_head import digest, input_sets


SETS = ('multihop_news', 'musique', 'reteco_train')
ARMS = ('base', 'point4', 'anchor_pair', 'fixed_reference', 'wide_second', 'wide10',
        'routed_pair', 'routed_reference', 'routed_wide', 'random_wide')
COST_STAGES = {
    'point4': ('single',), 'anchor_pair': ('single', 'anchor'),
    'fixed_reference': ('single', 'anchor', 'background'),
    'wide_second': ('single', 'wide'), 'wide10': ('single', 'wide'),
    'routed_pair': ('single', 'anchor'), 'routed_reference': ('single', 'anchor', 'background'),
    'routed_wide': ('single', 'wide'), 'random_wide': ('single', 'wide'),
}
MARGIN = 1.0
NATIVE_SAMPLE_PER_DOMAIN = 8


def archive_ids(repo, name):
    path = repo / f'balanced_evidence_{name}_20261129.json.gz'
    return {(r['group'], r['qid']) for r in read(path)['per_query']}


def excerpt(text, vocabulary):
    return passages(text, vocabulary, win=EXCERPT_WORDS, stride=64)[0]


def prepare(args):
    output = {}
    for name in SETS[:2]:
        start = perf_counter()
        corpus, candidates = external(args.external, name, 96)
        old = archive_ids(args.previous, name)
        records = [row for row in candidates if (row['group'],row['qid']) not in old]
        if len(records) != 144 or not old <= {(r['group'],r['qid']) for r in candidates}:
            raise ValueError(f'Sampling changed for {name}')
        ids = sorted(corpus)
        index = BM25([corpus[d] for d in ids])
        setup = perf_counter()-start
        prepared = []
        for row in records:
            start = perf_counter()
            ranking = [ids[i] for i in index.top(row['query'])]
            vocabulary = terms(row['query'])
            texts = [excerpt(corpus[d],vocabulary) for d in ranking]
            prepared.append(row | {'ranking': ranking, 'texts': texts, 'seconds_cpu':perf_counter()-start})
        output[name] = {'queries':prepared, 'corpus_documents':len(corpus), 'setup_seconds':setup}
    old = archive_ids(args.previous, 'reteco_train')
    start = perf_counter()
    native = sample([r | {'group':r['domain']} for r in input_sets(args.reteco_inputs)
                     if (r['domain'],r['qid']) not in old], NATIVE_SAMPLE_PER_DOMAIN)
    if len(native) != 96 or len({r['group'] for r in native}) != 12:
        raise ValueError('Expected eight new questions in each of twelve eligible domains')
    setup = perf_counter()-start
    prepared = []
    for r in native:
        start = perf_counter()
        lookup = dict(zip(r['docs'],r['excerpts'],strict=True))
        vocabulary = terms(r['query'])
        texts = [excerpt(lookup[d],vocabulary) for d in r['current']]
        prepared.append({k:r[k] for k in ('qid','group','query')} |
                        {'ranking':r['current'],'texts':texts,'seconds_cpu':perf_counter()-start})
    output['reteco_train'] = {'queries':prepared,'setup_seconds':setup}
    for name,s in output.items():
        print(name,len(s['queries']),flush=True)
    return {'datasets':output, 'input_hash':digest(output)}


def select_second(start, index):
    order = start.copy()
    pos = start.index(index)
    order[1], order[pos] = order[pos], order[1]
    return order


def prepare_transfer(args):
    plan = json.loads((args.runs/'transfer-plan.json').read_text(encoding='utf-8'))
    datasets = {}
    for name in SETS[:2]:
        corpus, candidates = external(args.external, name, 112)
        queries = {r['qid']:r for r in candidates}
        ranking = read_trec_run(args.runs/f'{name}-tuned_fusion.trec')
        if ranking.keys() != {r['qid'] for r in plan[name]['topic_manifest']}:
            raise ValueError(f'Transfer run differs from the locked topic manifest for {name}')
        records = []
        for meta in plan[name]['topic_manifest']:
            start = perf_counter()
            row = queries[meta['qid']]
            if row['group'] != meta['group']:
                raise ValueError(f'Transfer stratum changed for {row["qid"]}')
            ids = [doc for _, _, doc in ranking[row['qid']][:10]]
            if len(set(ids)) != 10:
                raise ValueError(f'Transfer ranking lacks ten unique documents for {row["qid"]}')
            vocabulary = terms(row['query'])
            texts = [excerpt(corpus[d],vocabulary) for d in ids]
            records.append(row | {'ranking':ids,'texts':texts,'seconds_cpu':perf_counter()-start})
        datasets[name] = {'queries':records,'corpus_documents':len(corpus),'preserve_anchor':True}
    return {'datasets':datasets,'input_hash':digest(datasets)}


def score_query(row, scorer, native):
    query,texts = scorer.recode(row['query'],row['texts'])
    singles,c0 = scorer.score(query,[f'[Passage 1]\n{text}' for text in texts[:HEAD]])
    first = 0 if native else max(range(HEAD),key=lambda i:(singles[i],-i))
    remaining = sorted((i for i in range(HEAD) if i!=first),key=lambda i:(-singles[i],i))
    start = [first,*remaining,*range(HEAD,len(texts))]
    # The last document is the same reference in every comparison and cannot be promoted by either pair arm.
    last = len(texts)-1
    pairs, anchor_raw,c1 = pair_passages(scorer,query,texts,[(first,i) for i in remaining])
    refs, background_raw,c2 = pair_passages(scorer,query,texts,[(last,i) for i in remaining])
    tail,c3 = scorer.score(query,[f'[Passage 1]\n{text}' for text in texts[HEAD:]])
    direct = np.array([pairs[tuple(sorted((first,i)))] for i in remaining])
    background = np.array([refs[tuple(sorted((last,i)))] for i in remaining])
    point = z([singles[i] for i in remaining])
    anchor_winner = remaining[int(np.argmax(np.round(point+z(direct),12)))]
    ref_winner = remaining[int(np.argmax(np.round(point+z(direct-background),12)))]
    all_scores = singles+tail
    ranks = sorted(start[1:],key=lambda i:(-all_scores[i],start.index(i)))
    indices = {'point4':start, 'anchor_pair':select_second(start,anchor_winner),
               'fixed_reference':select_second(start,ref_winner), 'wide_second':select_second(start,ranks[0]),
               'wide10':[first,*ranks]}
    margin = singles[remaining[0]]-singles[remaining[1]]
    for name in ('anchor_pair','fixed_reference','wide10'):
        alias = {'anchor_pair':'routed_pair','fixed_reference':'routed_reference','wide10':'routed_wide'}[name]
        indices[alias] = indices[name] if margin <= MARGIN else start
    ids = row['ranking']
    rankings = {'base':ids} | {name:[ids[i] for i in order] for name,order in indices.items()}
    return {k:row[k] for k in ('qid','group','seconds_cpu')} | {
        'anchor':ids[first], 'background':ids[last], 'margin':margin, 'scores':all_scores,
        'pair_order':remaining,'anchor_logits':anchor_raw,'background_logits':background_raw,
        'rankings':rankings, 'cost':{'single':c0,'anchor':c1,'background':c2,'wide':c3}}


def freeze_random(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row['group']].append(row)
    for chunk in groups.values():
        count = sum(r['margin']<=MARGIN for r in chunk)
        routed = {r['qid'] for r in sorted(chunk,key=lambda x:digest(['fixed-budget-20261129',x['qid']]))[:count]}
        for r in chunk:
            r['random_route'] = r['qid'] in routed
            r['rankings']['random_wide'] = r['rankings']['wide10' if r['random_route'] else 'point4']


def positions(rows):
    return [(r['qid'], r['rankings']) for r in rows]


def infer(args):
    bundle = read(args.inputs)
    if digest(bundle['datasets']) != bundle['input_hash']:
        raise ValueError('The fixed prompt data changed')
    scorer = QwenScorer(args.model)
    scorer.score('Which passage reports the event?', ['An archive was opened.']*6)
    part = bundle['datasets'][args.dataset]
    preserve_anchor = args.dataset=='reteco_train' or part.get('preserve_anchor',False)
    rows = []
    for row in part['queries']:
        rows.append(score_query(row,scorer,preserve_anchor))
        if len(rows)%32==0:
            print(args.dataset,len(rows),'/',len(part['queries']),flush=True)
    freeze_random(rows)
    signature = digest(positions(rows))
    print(args.dataset,len(rows),'rank hash',signature,flush=True)
    return {'dataset':args.dataset,'input_hash':bundle['input_hash'],'rank_hash':signature,
            'model':args.model.name,'gpu':scorer.torch.cuda.get_device_name(),
            'load_seconds':scorer.load_seconds,'population':{k:v for k,v in part.items() if k!='queries'},
            'per_query':rows}


def contrast(groups, after, before, measure):
    rng = np.random.default_rng(20261129)
    values = {group:np.array([r['metrics'][after][measure]-r['metrics'][before][measure] for r in rows])
              for group,rows in sorted(groups.items())}
    boot = [x[rng.integers(len(x),size=(5000,len(x)))].mean(axis=1) for x in values.values()]
    means = {g:float(x.mean()) for g,x in values.items()}
    return {'point': mean(means.values()), 'ci95':np.quantile(np.mean(boot,axis=0),[.025,.975]).tolist(),
            'groups':means}


def costs(rows, arm):
    selected = []
    for row in rows:
        included = (row['random_route'] if arm=='random_wide' else row['margin']<=MARGIN)
        stages = COST_STAGES[arm]
        if (arm.startswith('routed_') or arm=='random_wide') and not included:
            stages = ('single',)
        selected.extend(row['cost'][stage] for stage in stages)
    n = len(rows)
    totals = {k:sum(r[k] for r in selected) for k in ('prompts','forward_batches','prompt_tokens','seconds')}
    seconds = totals['seconds']
    return {'prompts_per_query':totals['prompts']/n,'forward_batches_per_query':totals['forward_batches']/n,
            'prompt_tokens_per_query':totals['prompt_tokens']/n,'seconds_per_query':seconds/n,
            'gpu_hours_per_1000':seconds/n*1000/3600,'query_throughput':n/seconds,
            'input_token_throughput':totals['prompt_tokens']/seconds,
            'peak_allocated_mib':max(r['peak_allocated_mib'] for r in selected),
            'peak_reserved_mib':max(r['peak_reserved_mib'] for r in selected),
            'totals':totals}


def grade(args):
    packet, raw = read(args.inputs),read(args.raw)
    name,rows = raw['dataset'],raw['per_query']
    base = packet['datasets'][name]['queries']
    if raw['input_hash']!=packet['input_hash'] or raw['rank_hash']!=digest(positions(rows)):
        raise ValueError('The frozen rankings changed')
    for row,source in zip(rows,base,strict=True):
        expected = source['ranking']
        if row['qid']!=source['qid'] or row['rankings']['base']!=expected:
            raise ValueError('The starting ranking changed')
        if raw['population'].get('preserve_anchor') and row['anchor']!=expected[0]:
            raise ValueError('The transferred system must retain the original first result')
        for arm,rank in row['rankings'].items():
            if set(rank)!=set(expected) or len(rank)!=len(expected):
                raise ValueError('An arm changed the retrieved document IDs')
            if arm!='base' and rank[0]!=row['anchor']:
                raise ValueError('An arm changed the anchor')
    refs = qrels(args.external,args.reteco,name,rows)
    groups = defaultdict(list)
    for row in rows:
        relevant = refs[row['qid']]
        row['metrics'] = {a:metric(rank,relevant) for a,rank in row['rankings'].items()}
        head = row['rankings']['point4'][:4]
        row['tail_positive_with_weak_head'] = (len(set(head)&relevant)<2
                                             and bool(set(row['rankings']['base'][4:])&relevant))
        groups[row['group']].append(row)
    summary = {g:{a:{m:mean(r['metrics'][a][m] for r in rs)
                     for m in ('ndcg10','recall2','recall3','complete2')} for a in ARMS} for g,rs in groups.items()}
    macro = {a:{m:mean(summary[g][a][m] for g in summary) for m in summary[next(iter(summary))][a]}
             for a in ARMS}
    comparisons = (('fixed_reference','anchor_pair'),('wide_second','anchor_pair'),('wide10','point4'),
                   ('wide10','anchor_pair'),('routed_pair','anchor_pair'),('routed_reference','fixed_reference'),
                   ('routed_wide','wide10'),('routed_wide','point4'),('routed_wide','random_wide'),('wide10','base'))
    effects = {f'{a}_minus_{b}':{m:contrast(groups,a,b,m) for m in ('ndcg10','recall2','recall3')}
               for a,b in comparisons}
    profile = {a:costs(rows,a) for a in ARMS if a!='base'}
    result = raw | {'macro':macro,'groups':summary,'effects':effects,'cost_profile':profile,
                    'routed':sum(r['margin']<=MARGIN for r in rows),
                    'tail_positive_with_weak_head':sum(r['tail_positive_with_weak_head'] for r in rows)}
    print(name,json.dumps({'n':len(rows),'ndcg':{k:v['ndcg10'] for k,v in macro.items()},
                           'routed':result['routed']},indent=2),flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest='stage',required=True)
    prep = stages.add_parser('prepare')
    prep.add_argument('--external',type=Path,required=True)
    prep.add_argument('--previous',type=Path,required=True)
    prep.add_argument('--reteco-inputs',type=Path,nargs=3,required=True)
    transfer = stages.add_parser('prepare-transfer')
    transfer.add_argument('--external',type=Path,required=True)
    transfer.add_argument('--runs',type=Path,required=True)
    run = stages.add_parser('infer')
    run.add_argument('--dataset',choices=SETS,required=True)
    run.add_argument('--model',type=Path,required=True)
    evaluate = stages.add_parser('evaluate')
    for name in ('raw','external','reteco'):
        evaluate.add_argument(f'--{name}',type=Path,required=True)
    for stage in (run,evaluate):
        stage.add_argument('--inputs',type=Path,required=True)
    for stage in (prep,transfer,run,evaluate):
        stage.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Use a fresh output path.')
    action = {'prepare':prepare,'prepare-transfer':prepare_transfer,'infer':infer,'evaluate':grade}[args.stage]
    write_gz(args.output,action(args))


if __name__=='__main__':
    main()
