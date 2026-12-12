"""Test four-candidate nomination with directional rank disagreement."""

import argparse
from collections import defaultdict
from math import log2
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np

from analyze_bright_boundary_transfer import paired_intervals
from conditional_residual_retrieval import file_sha, load, save
from cross_source_rank_roles import bright, bright_labels, full_ranks, key, native
from eval_source_rank_fusion import RRF_K
from ir_metrics import ndcg_at_k
from official.scorer import load_qrels
from score_query_fusion_ce import digest


ARMS = ('fusion','ce','retrieval','alternating','directional')
WIDTH = 4


def distinct_take(lists):
    picked=[]
    for order in lists:
        picked.append(next(d for d in order if d not in picked))
    return picked


def nominate(r,m,source_ranks):
    ranks=full_ranks(r,m,source_ranks)
    kept=set(r['ranks']['slot_rrf'])
    fused=ranks['all_source_rrf']
    base=[d for d in fused if d in kept]
    pool=set(r['candidates'])
    outside=pool-kept
    ce={d:i for i,d in enumerate(ranks['ce'],1)}
    original={d:i for i,d in enumerate(r['original'],1)}
    retrieval={d:min(original.get(d,201),source_ranks.get(d,201)) for d in pool}
    if max(retrieval.values())>200:
        raise ValueError('Every candidate must have an actual search source rank')
    gap={d:1/(RRF_K+ce[d])-1/(RRF_K+retrieval[d]) for d in outside}
    selected=[d for d in fused if d in outside]
    by_ce=[d for d in ranks['ce'] if d in outside]
    by_retrieval=sorted(outside,key=lambda d:(retrieval[d],ce[d],d))
    ce_side=sorted(outside,key=lambda d:(-gap[d],ce[d],d))
    retr_side=sorted(outside,key=lambda d:(gap[d],retrieval[d],d))
    slates={'fusion':selected[:WIDTH],'ce':by_ce[:WIDTH],'retrieval':by_retrieval[:WIDTH],
            'alternating':distinct_take([by_ce,by_retrieval]*2),
            'directional':distinct_take((selected,selected,ce_side,retr_side))}
    picked={}
    for arm,slate in slates.items():
        if len(set(slate))!=WIDTH or not set(slate)<=outside:
            raise ValueError('Four unique nominations are required in every arm')
        winner=min(slate,key=ce.__getitem__)
        picked[arm]=winner if ce[winner]<ce[base[-1]] else base[-1]
    return dict(domain=r['domain'],qid=str(r['qid']),base=base,outside=sorted(outside),
                slates=slates,ce_selection=picked)


def freeze(args):
    started=perf_counter()
    source=load(args.source)
    rows=(native if args.dataset=='reteco' else bright)(args,source,nominate)
    expected={'reteco':1022,'bright':1384}[args.dataset]
    if len(rows)!=expected or len({key(r) for r in rows})!=expected:
        raise ValueError('Require the complete fixed source-rank population')
    save(args.output,dict(dataset=args.dataset,rows=rows,rows_sha256=digest(rows),
                          source_sha256=file_sha(args.source),freeze_seconds=perf_counter()-started))


def summarize(rows,is_native):
    by=defaultdict(list)
    for i,r in enumerate(rows):
        by[r['domain']].append(i)
    groups=[np.asarray(v) for v in by.values()]
    cols = [('directional', arm) for arm in ARMS if arm != 'directional']
    names=[f'{a}_vs_{b}' for a,b in cols]
    values=np.asarray([[r['arms'][a]['oracle']-r['arms'][b]['oracle'] for a,b in cols] for r in rows])
    infer=paired_intervals(rows,groups,values,list(by),names,[r['component'] for r in rows] if is_native else None)
    macro=lambda field:mean(mean(field(rows[i]) for i in g) for g in groups)
    counts={a:{k:sum(r['arms'][a][k] for r in rows) for k in (
        'positive_nominees','useful_queries','helped','hurt','selected_swaps')} for a in ARMS}
    return dict(n=len(rows),base=macro(lambda r:r['base']),full_pool_oracle=macro(lambda r:r['full_pool_oracle']),
                oracle={a:macro(lambda r:r['arms'][a]['oracle']) for a in ARMS},
                decision_effect={a:macro(lambda r:r['arms'][a]['effect']) for a in ARMS},
                counts=counts,intervals=infer)


def score(args):
    started=perf_counter()
    packet=load(args.predictions)
    if packet['rows_sha256']!=digest(packet['rows']):
        raise ValueError('The frozen nominations changed')
    is_native=packet['dataset']=='reteco'
    domains={r['domain'] for r in packet['rows']}
    if is_native:
        paths={d:args.data_root/d/'qrels_train.txt' for d in domains}
        labels={d:load_qrels(p) for d,p in paths.items()}
        exclusions, flags = {}, set()
    else:
        labels, exclusions, flags = bright_labels(args.data_root,args.archive,domains)
    rows=[]
    for r in packet['rows']:
        d,q=key(r)
        gold=labels[d][q]
        base=r['base']
        if not is_native and exclusions[d][q] & set(base + r['outside']):
            raise ValueError('Excluded BRIGHT document in the fixed candidate pool')
        score=ndcg_at_k(base,gold)
        ideal=sum(1/log2(i+2) for i in range(min(10,len(gold)))) or 1.
        available=int(base[-1] not in gold)/(log2(11)*ideal)
        maximum=available*bool(set(r['outside'])&gold)
        arms={}
        for arm,slate in r['slates'].items():
            number=len(set(slate)&gold)
            entry=r['ce_selection'][arm]
            effect=ndcg_at_k([*base[:9],entry],gold)-score
            arms[arm]=dict(oracle=available*bool(number),effect=effect,positive_nominees=number,
                           useful_queries=int(bool(number) and available>0),
                           helped=int(effect>1e-12),hurt=int(effect < -1e-12),
                           selected_swaps=int(entry!=base[-1]))
            if arms[arm]['oracle']>maximum or effect>maximum+1e-12:
                raise ValueError('A slate cannot exceed the full outside-pool oracle')
        clusters={'component':r['component']} if is_native else {
            'corpus_sha256':r['corpus_sha256'],'positive_ids':sorted(gold)}
        rows.append(dict(domain=d,qid=q,base=score,full_pool_oracle=maximum,arms=arms,overlap=(d,q) in flags)|clusters)
    full=summarize(rows,is_native)
    clean=None if is_native else summarize([r for r in rows if not r['overlap']],False)
    if clean is not None and clean['n']!=1377:
        raise ValueError('The established independent sensitivity roster changed')
    save(args.output,dict(dataset=packet['dataset'],full=full,overlap_removed=clean,
                          rows=[{k:v for k,v in r.items() if k!='positive_ids'} for r in rows],
                          prediction_sha256=file_sha(args.predictions),cost=dict(
                              freeze_seconds=packet['freeze_seconds'],score_seconds=perf_counter()-started,
                              model_calls=0,prompt_tokens=0,gpu_seconds=0,paid_api_calls=0)))
    print(packet['dataset'],full['oracle'],full['counts'],flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    sub=cli.add_subparsers(dest='mode',required=True)
    for name,fn,flags in (('freeze',freeze,('source','work')),('score',score,('predictions','archive','data-root'))):
        p=sub.add_parser(name)
        for flag in (*flags,'output'):
            p.add_argument('--'+flag,type=Path,required=True)
        if name=='freeze':
            p.add_argument('--dataset',choices=('reteco','bright'),required=True)
        p.set_defaults(run=fn)
    args=cli.parse_args()
    if args.output.exists():
        cli.error('Use a fresh output path')
    args.run(args)
