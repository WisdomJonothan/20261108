"""Replay a single first-place swap against a full fixed-membership reorder."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean
from time import perf_counter, process_time

import numpy as np

from analyze_bright_boundary_transfer import paired_intervals
from conditional_residual_retrieval import file_sha, load, save
from cross_source_rank_roles import bright_labels, key
from ir_metrics import ndcg_at_k
from official.scorer import load_qrels
from score_query_fusion_ce import digest


ARMS = ('baseline','swap_first','insert_first','hold_first','full_order')


def head_policies(before, after):
    if len(before) != len(after) or len(set(before)) != 10 or set(before) != set(after):
        raise ValueError('First-place policy requires one fixed set of ten documents')
    winner = after[0]
    vacated = before.index(winner)
    swap = before.copy()
    swap[0],swap[vacated] = swap[vacated],swap[0]
    moved = [winner,*before[:vacated],*before[vacated+1:]]
    protected = [before[0],*(d for d in after if d!=before[0])]
    return dict(baseline=before,swap_first=swap,insert_first=moved,hold_first=protected,full_order=after)


def freeze(args):
    start, cpu = perf_counter(), process_time()
    base = load(args.source)
    rows = []
    for r in base['rows']:
        ranks = head_policies(r['baseline'], r['crossing']['all_source_rrf']['order_only'])
        rows.append({k:v for k,v in r.items() if k in ('domain','qid','component','corpus_sha256')}|{'ranks':ranks})
    save(args.output,dict(dataset=base['dataset'],rows=rows,rows_sha256=digest(rows),
                          source_sha256=file_sha(args.source),cost=dict(wall_seconds=perf_counter()-start,
                              cpu_seconds=process_time()-cpu,model_calls=0,input_tokens=0,gpu_seconds=0,paid_api_calls=0)))


def summarize(rows, native):
    groups = defaultdict(list)
    for i,r in enumerate(rows):
        groups[r['domain']].append(i)
    effects = [(a,'baseline') for a in ARMS[1:]]+[('swap_first','full_order')]
    names = [f'{a}_vs_{b}' for a,b in effects]
    values = np.asarray([[r['ndcg'][a]-r['ndcg'][b] for a,b in effects] for r in rows])
    clusters = [r['component'] for r in rows] if native else None
    intervals = paired_intervals(rows,[np.asarray(v) for v in groups.values()],values,list(groups),names,clusters)
    return dict(queries=len(rows),intervals=intervals,
                macro={a:mean(mean(rows[i]['ndcg'][a] for i in g) for g in groups.values()) for a in ARMS},
                top_changes=sum(r['changed_first'] for r in rows),top_corrected=sum(r['first_delta']>0 for r in rows),
                top_displaced=sum(r['first_delta']<0 for r in rows))


def score(args):
    p = load(args.predictions)
    if p['rows_sha256'] != digest(p['rows']):
        raise ValueError('The first-place predictions changed')
    native = p['dataset']=='reteco'
    domains = {r['domain'] for r in p['rows']}
    if native:
        labels = {d:load_qrels(args.data_root/d/'qrels_train.txt') for d in domains}
        flags = set()
    else:
        labels,_,flags = bright_labels(args.data_root,args.archive,domains)
    rows = []
    for r in p['rows']:
        d,q = key(r)
        relevant = labels[d][q]
        rank = r['ranks']
        a,b = rank['baseline'][0],rank['full_order'][0]
        cluster = {'component':r['component']} if native else {
            'corpus_sha256':r['corpus_sha256'],'positive_ids':sorted(relevant)}
        rows.append(dict(domain=d,qid=q,changed_first=a!=b,first_delta=int(b in relevant)-int(a in relevant),
                         overlap=(d,q) in flags,ndcg={m:ndcg_at_k(rank[m],relevant) for m in ARMS})|cluster)
    full = summarize(rows,native)
    clean = None if native else summarize([r for r in rows if not r['overlap']],False)
    if clean is not None and clean['queries'] != 1377:
        raise ValueError('The independent overlap-removed roster changed')
    save(args.output,dict(dataset=p['dataset'],full=full,overlap_removed=clean,
                          prediction_sha256=file_sha(args.predictions),cost=p['cost'],
                          rows=[{k:v for k,v in r.items() if k!='positive_ids'} for r in rows]))
    print(p['dataset'],full,flush=True)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest='mode',required=True)
    for mode,func,flags in (('freeze',freeze,('source',)),('score',score,('predictions','archive','data-root'))):
        cmd = sub.add_parser(mode)
        for flag in (*flags,'output'):
            cmd.add_argument('--'+flag,type=Path,required=True)
        cmd.set_defaults(run=func)
    args = cli.parse_args()
    if args.output.exists():
        cli.error('Use a fresh output path')
    args.run(args)
