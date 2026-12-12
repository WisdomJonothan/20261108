"""Replay CE vetoes of fixed best-source admissions at matched edit counts."""

import argparse
from collections import defaultdict
from math import log2
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np

from analyze_bright_boundary_transfer import paired_intervals
from audit_evidence_reading_width import movements
from conditional_residual_retrieval import file_sha, load, save
from cross_source_rank_roles import bright_labels, key
from ir_metrics import ndcg_at_k
from official.scorer import load_qrels
from score_query_fusion_ce import digest


ARMS = ('order_only', 'all_swaps', 'guarded', 'count_matched', 'full_best_source')


def decisions(current, challenger, ce):
    if any(len(rank) != 10 or len(set(rank)) != 10 for rank in (current,challenger,ce)):
        raise ValueError('Expected unique top-ten rankings in all three views')
    members = set(challenger)
    present = set(current)
    entrants = [doc for doc in challenger if doc not in present]
    slots = [i for i,d in enumerate(current) if d not in members]
    swaps = list(zip(slots,entrants,strict=True))
    ce_rank = {d:i for i,d in enumerate(ce)}
    passed = [(i,d) for i,d in swaps
              if current[i] not in ce_rank or ce_rank.get(d,10) < ce_rank[current[i]]]

    def apply(pairs):
        rank = current.copy()
        for i,doc in pairs:
            rank[i] = doc
        return rank

    return {'order_only':current,'all_swaps':apply(swaps),'guarded':apply(passed),
            'count_matched':apply(swaps[:len(passed)]),'full_best_source':challenger}


def freeze(args):
    started = perf_counter()
    s,c = load(args.source),load(args.cross)
    if c['source_sha256']!=file_sha(args.source):
        raise ValueError('The role-crossing archive must have used the original source rankings')
    if c['dataset']=='bright':
        source_rows=s['rows']
        expected=1384
        if digest(source_rows)!=s['sha256']:
            raise ValueError('The archived BRIGHT source rows changed')
    else:
        source_rows=[]
        for bank in s['runs'].values():
            if digest(bank['rows'])!=bank['rows_sha256']:
                raise ValueError('An archived TRAIN fold changed')
            source_rows.extend(bank['rows'])
        expected=1022
    rows=[]
    for base,row in zip(source_rows,c['rows'],strict=True):
        if key(base)!=key(row) or row['baseline']!=base['ranks']['slot_rrf']:
            raise ValueError('The archived source-rank and crossover views do not align')
        cell=row['crossing']['all_source_rrf']
        if cell['full']!=base['ranks']['all_source_rrf']:
            raise ValueError('The full best-source replay changed')
        ranks=decisions(cell['order_only'],cell['full'],base['ranks']['ce'])
        if any(not set(rank)<=set(base['candidates']) for rank in ranks.values()):
            raise ValueError('All policies must use the same scored hundred')
        rows.append({k:v for k,v in row.items() if k in ('domain','qid','component','corpus_sha256')}|
                    {'ranks':ranks})
    if len(rows)!=expected or len({key(r) for r in rows})!=expected:
        raise ValueError('Require the complete frozen roster')
    save(args.output,dict(dataset=c['dataset'],rows=rows,rows_sha256=digest(rows),
                          source_sha256=file_sha(args.source),cross_sha256=file_sha(args.cross),
                          freeze_wall_seconds=perf_counter()-started,gpu_seconds=0,model_calls=0,input_tokens=0))


def pair_opportunity(current,proposed,guarded,gold):
    # Vacated-slot proposals have disjoint endpoints, so gains add exactly.
    ideal=sum(1/log2(i+2) for i in range(min(10,len(gold)))) or 1.
    counts=dict(useful=0,harmful=0,neutral=0,useful_vetoed=0,harmful_vetoed=0,oracle_gain=0.)
    for i,(old,new) in enumerate(zip(current,proposed,strict=True)):
        if old==new:
            continue
        label=int(new in gold)-int(old in gold)
        verdict='useful' if label>0 else 'harmful' if label<0 else 'neutral'
        counts[verdict]+=1
        if label>0:
            counts['oracle_gain']+=1/(log2(i+2)*ideal)
        if label and guarded[i]==old:
            counts[verdict+'_vetoed']+=1
    return counts


def summarize(rows,native):
    by=defaultdict(list)
    for i,r in enumerate(rows):
        by[r['domain']].append(i)
    contrasts=[(a,'order_only') for a in ARMS[1:]]+[('guarded','count_matched'),('guarded','all_swaps')]
    delta=np.asarray([[r['scores'][a]-r['scores'][b] for a,b in contrasts] for r in rows])
    names=[f'{a}_vs_{b}' for a,b in contrasts]
    groups=[np.asarray(v) for v in by.values()]
    paired=paired_intervals(rows,groups,delta,list(by),names,[x['component'] for x in rows] if native else None)
    return dict(n=len(rows),
                scores={a:mean(mean(rows[i]['scores'][a] for i in g) for g in groups) for a in ARMS},
                activity={a:{name:sum(r['activity'][a][name] for r in rows)
                             for name in ('swaps','changed_questions','entrants','departures')} for a in ARMS[1:]},
                opportunity={name:sum(r['opportunity'][name] for r in rows) for name in (
                    'useful','harmful','neutral','useful_vetoed','harmful_vetoed')},
                oracle_gain=mean(mean(rows[i]['opportunity']['oracle_gain'] for i in g) for g in groups),
                intervals=paired)


def score(args):
    started=perf_counter()
    frozen=load(args.predictions)
    if frozen['rows_sha256']!=digest(frozen['rows']):
        raise ValueError('The frozen rankings changed')
    native=frozen['dataset']=='reteco'
    domains={r['domain'] for r in frozen['rows']}
    if native:
        labs={d:load_qrels(args.data_root/d/'qrels_train.txt') for d in domains}
        flags=set()
    else:
        labs,_,flags=bright_labels(args.data_root,args.archive,domains)
    rows=[]
    for r in frozen['rows']:
        d,q=key(r)
        gold=labs[d][q]; ranks=r['ranks']; current=ranks['order_only']
        out={a:dict(swaps=len(set(ranks[a])-set(current)),
                    changed_questions=int(set(ranks[a])!=set(current)),
                    **movements(current,ranks[a],gold)) for a in ARMS[1:]}
        if out['guarded']['swaps']!=out['count_matched']['swaps']:
            raise ValueError('The two policies must make the same number of edits on each question')
        clusters={'component':r['component']} if native else {
            'corpus_sha256':r['corpus_sha256'],'positive_ids':sorted(gold)}
        oracle=pair_opportunity(current,ranks['all_swaps'],ranks['guarded'],gold)
        if (oracle['useful']+oracle['harmful']+oracle['neutral'])!=out['all_swaps']['swaps']:
            raise ValueError('Independent swap counts differ from the opportunity accounting')
        rows.append(dict(domain=d,qid=q,overlap=(d,q) in flags,activity=out,opportunity=oracle,
                         scores={a:ndcg_at_k(ranks[a],gold) for a in ARMS})|clusters)
    full=summarize(rows,native)
    clean=None if native else summarize([r for r in rows if not r['overlap']],False)
    if clean is not None and clean['n']!=1377:
        raise ValueError('The BRIGHT overlap-removed query set changed')
    save(args.output,dict(dataset=frozen['dataset'],full=full,overlap_removed=clean,
                          rows=[{k:v for k,v in r.items() if k!='positive_ids'} for r in rows],
                          prediction_sha256=file_sha(args.predictions),cost=dict(
                              freeze_seconds=frozen['freeze_wall_seconds'],score_seconds=perf_counter()-started,
                              model_calls=0,input_tokens=0,gpu_seconds=0,paid_api_calls=0)))
    print(frozen['dataset'],full['scores'],full['activity'],flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    sub=cli.add_subparsers(dest='mode',required=True)
    for label,run,flags in (('freeze',freeze,('source','cross')),('score',score,('predictions','archive','data-root'))):
        p=sub.add_parser(label)
        for flag in (*flags,'output'):
            p.add_argument('--'+flag,type=Path,required=True)
        p.set_defaults(run=run)
    args=cli.parse_args()
    if args.output.exists():
        cli.error('Use a fresh output path')
    args.run(args)
