"""Cross final membership and retained ranks between direct and explanation scores."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np

from analyze_bright_boundary_transfer import paired_intervals
from audit_evidence_reading_width import indexed, movements
from audit_explanation_admission_budget import SIZES
from audit_support_disjoint_width import PANEL
from audit_vacated_rank_placement import place_in_vacated_ranks
from conditional_residual_retrieval import file_sha, load, save
from ir_metrics import ndcg_at_k
from official.scorer import load_qrels
from replay_incumbent_evidence import key


MATCH = {'direct_retained':('direct60','full60'), 'explained_retained':('full60','direct60')}
CONTRASTS = (('full60','direct60'),('direct_retained','direct60'),('direct_retained','full60'),
             ('explained_retained','direct60'),('explained_retained','full60'))


def freeze(args):
    start = perf_counter()
    source = load(args.source)
    panel = source['panel']
    if len(indexed(source['rows'])) != SIZES[panel]:
        raise ValueError('Expected the frozen complete explanation comparison')
    rows = []
    for r in source['rows']:
        original = {a:r['rankings'][a] for a in ('direct60','full60')}
        crossed = {a:place_in_vacated_ranks(original[b],original[c]) for a,(b,c) in MATCH.items()}
        for a,(b,c) in MATCH.items():
            order = crossed[a]
            kept = set(original[b])&set(original[c])
            if set(order)!=set(original[c]) or any(old!=order[i] for i,old in enumerate(original[b]) if old in kept):
                raise ValueError('The membership and retained positions must match the assigned input lists')
        rows.append(dict(domain=r['domain'],qid=r['qid'],rankings=original | crossed))
    save(args.output,dict(panel=panel,rows=rows,freeze_cpu_seconds=perf_counter()-start,source_sha256=file_sha(args.source)))


def evaluate(args):
    start = perf_counter()
    frozen = load(args.predictions)
    topics = frozen['rows']
    if len(indexed(topics)) != SIZES[frozen['panel']]:
        raise ValueError('Expected the full matched ranking cross')
    groups, cluster, rows = defaultdict(list), [], []
    paths = {d:args.data_root/d/'qrels_train.txt' for d in sorted({r['domain'] for r in topics})}
    labels = {d:load_qrels(p) for d,p in paths.items()}
    comparisons = [f'{a}_vs_{b}' for a,b in CONTRASTS]
    for row in topics:
        d,q = key(row)
        gold = labels[d][q]
        ranks = row['rankings']
        scores = {a:ndcg_at_k(order,gold) for a,order in ranks.items()}
        moves = {name:movements(ranks[b],ranks[a],gold) for name,(a,b) in zip(comparisons,CONTRASTS,strict=True)}
        for name,(a,b) in zip(comparisons,CONTRASTS,strict=True):
            observed = sum(moves[name][p+'_ndcg'] for p in ('admission','departure','retained'))
            if abs(observed-(scores[a]-scores[b]))>1e-12:
                raise ValueError('Discounted change failed to reproduce')
        cluster.append(dict(corpus_sha256=d,positive_ids=['family:'+q.rsplit('_',1)[0],*('doc:'+x for x in sorted(gold))]))
        groups[d].append(len(rows))
        rows.append(dict(domain=d,qid=q,scores=scores,moves=moves))
    indices = [np.asarray(group) for group in groups.values()]
    values = np.array([[r['scores'][a]-r['scores'][b] for a,b in CONTRASTS] for r in rows])
    paired = paired_intervals(cluster,indices,values,list(groups),comparisons)

    def macro(field,*names):
        series = []
        for row in rows:
            value = row[field]
            for name in names:
                value = value[name]
            series.append(value)
        return mean(mean(series[i] for i in g) for g in indices)

    scores = {arm:macro('scores',arm) for arm in topics[0]['rankings']}
    changes = {name:{k:macro('moves',name,k) if k.endswith('_ndcg') else sum(r['moves'][name][k] for r in rows)
                     for k in rows[0]['moves'][name]} for name in comparisons}
    tested = [paired['estimates'][f'direct_retained_vs_{a}'] for a in ('direct60','full60')]
    promote = (frozen['panel']==PANEL and all(e['shared_support_ci95'][0]>0 for e in tested)
               and min(e['point'] for e in tested)>=.005)
    save(args.output,dict(panel=frozen['panel'],scores=scores,changes=changes,paired=paired,advance=promote,
                          rows=rows,score_cpu_seconds=perf_counter()-start,prediction_sha256=file_sha(args.predictions),
                          label_sha256={d:file_sha(path) for d,path in paths.items()},new_model_calls=0,new_gpu_seconds=0))
    print(frozen['panel'],scores,flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    modes = cli.add_subparsers(dest='mode',required=True)
    for mode,flags in (('freeze',('source',)),('score',('predictions','data-root'))):
        cmd = modes.add_parser(mode)
        for name in (*flags,'output'):
            cmd.add_argument('--'+name,type=Path,required=True)
    args = cli.parse_args()
    if args.output.exists():
        cli.error('Use a fresh output path')
    (freeze if args.mode=='freeze' else evaluate)(args)


if __name__=='__main__':
    main()
