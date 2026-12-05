"""Run the frozen and crossed native retrieval checkpoints within every QASPER test paper."""
import argparse
from collections import defaultdict
import json
from time import perf_counter, process_time

import numpy as np
from threadpoolctl import threadpool_limits

from conditional_residual_retrieval import DOMAINS,file_sha,load,save
from prepare_qasper_paragraph_transfer import PUBLIC, WORK
from score_query_fusion_ce import digest
from search_dense_residual_switches import score_views
from search_two_sided_dense import CORPUS_RANKINGS,transform,unit
from search_corpus_competition_lodo import BOUNDARY_ARMS,BOUNDARY_RANKS,RANKS as UNIFORM_RANKS


RANKS=PUBLIC/'qasper_paragraph_transfer_ranks_20261203.json.gz'
SAMPLED_RANKS=PUBLIC/'qasper_corpus_competition_ranks_20261203.json.gz'
MARGIN_RANKS=PUBLIC/'qasper_competitive_boundary_ranks_20261205.json.gz'
MARGIN_ARMS=('00','query_weighted',*BOUNDARY_ARMS)


def search(work,trained,competition=False,boundary=False):
    actual=load(work/'legal-inputs.private.json.gz')
    lock=json.loads((PUBLIC/'qasper_paragraph_input_lock_20261203.json').read_text(encoding='utf8'))
    assert digest(actual['topics'])==lock['queries_sha256'] and digest(actual['corpus'])==lock['corpus_rows_sha256']
    cost=json.loads((work/'encoding-cost.json').read_text(encoding='utf8'))
    for tag in ('documents','queries'):
        assert file_sha(work/(tag+'.npy'))==cost[tag]['sha256']
    docs=unit(np.load(work/'documents.npy'));queries=unit(np.load(work/'queries.npy'))
    group_d,group_q=defaultdict(list),defaultdict(list)
    for i,r in enumerate(actual['topics']):group_q[r['paper']].append(i)
    for i,r in enumerate(actual['corpus']):group_d[r['paper']].append(i)
    models=json.loads((PUBLIC/'two_sided_dense_windows_lock_20261203.json').read_text(encoding='utf8'))['models']
    folds=range(3)
    variants=('both_taught',)
    source_dir={}
    if boundary:
        folds=DOMAINS
        models={}
        for ranks_path,folder,names in [(BOUNDARY_RANKS,'trained-boundary',BOUNDARY_ARMS),
                                        (UNIFORM_RANKS,'trained-lodo',('query_weighted',))]:
            native=load(ranks_path)
            assert digest(native['rows'])==native['sha256']
            models.update({k:v['model_sha256'] for k,v in native['training'].items() if k.endswith(names)})
            source_dir.update({arm:trained.parent/folder for arm in names})
        assert len(models)==39
        variants=MARGIN_ARMS[1:]
    elif competition:
        native=load(CORPUS_RANKINGS)
        assert digest(native['rows'])==native['sha256']
        models={k:v['model_sha256'] for k,v in native['training_cost'].items()}
        trained=trained.parent/'trained-competition'
        variants=('query_unweighted','query_weighted')
    rows=[];clocks={}
    for fold in folds:
        start,cpu=perf_counter(),process_time()
        fitted={}
        for arm in variants:
            name=f'fold{fold}-{arm}';path=source_dir.get(arm,trained)/(name+'.npz')
            assert file_sha(path)==models[name]
            with np.load(path) as f:weights={k:f[k] for k in f.files}
            fitted[arm]=transform(queries,weights,'query')
            if not (competition or boundary):dfit=transform(docs,weights,'document')
        project=perf_counter()-start
        for paper,qidx in group_q.items():
            didx=group_d[paper]
            if competition or boundary:
                vectors={arm:q[qidx]@docs[didx].T for arm,q in {'00':queries,**fitted}.items()}
            else:
                vectors=score_views(queries[qidx],fitted['both_taught'][qidx],docs[didx],dfit[didx])
            for j,ix in enumerate(qidx):
                ranks={}
                for cell,v in vectors.items():
                    order=np.argsort(-v[j],kind='stable')[:10]
                    ranks[cell]=[actual['corpus'][didx[i]]['doc'] for i in order]
                rows.append(dict(paper=paper,qid=actual['topics'][ix]['qid'],fold=fold,ranks=ranks))
        clocks[f'fold{fold}']=dict(projection_seconds=project,wall_seconds=perf_counter()-start,cpu_seconds=process_time()-cpu)
    assert len(rows)==len({(r['qid'],r['fold']) for r in rows})==1451*len(folds)
    destination=MARGIN_RANKS if boundary else SAMPLED_RANKS if competition else RANKS
    save(destination,dict(rows=rows,sha256=digest(rows),models={k:v for k,v in models.items() if k.endswith(variants)},
                    corpus_sha256=lock['corpus_rows_sha256'],query_sha256=lock['queries_sha256'],cost=cost,search_cost=clocks))
    print('Independent QASPER predictions locked',len(rows),'checkpoint-question records',flush=True)


if __name__=='__main__':
    from pathlib import Path
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--work',type=Path,default=WORK)
    cli.add_argument('--trained',type=Path,default=Path('D:/RETECO/experiments/two-sided-dense-20261203/trained'))
    mode=cli.add_mutually_exclusive_group()
    mode.add_argument('--corpus-competition',action='store_true')
    mode.add_argument('--boundary',action='store_true')
    args=cli.parse_args()
    with threadpool_limits(limits=4):
        search(args.work,args.trained,args.corpus_competition,args.boundary)
