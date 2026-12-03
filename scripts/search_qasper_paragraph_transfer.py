"""Run the frozen and crossed native retrieval checkpoints within every QASPER test paper."""
import argparse
from collections import defaultdict
import json
from time import perf_counter, process_time

import numpy as np
from threadpoolctl import threadpool_limits

from conditional_residual_retrieval import file_sha, load, save
from prepare_qasper_paragraph_transfer import PUBLIC, WORK
from score_query_fusion_ce import digest
from search_dense_residual_switches import score_views
from search_two_sided_dense import transform, unit


RANKS=PUBLIC/'qasper_paragraph_transfer_ranks_20261203.json.gz'


def search(work,trained):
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
    rows=[];clocks={}
    for fold in range(3):
        name=f'fold{fold}-both_taught';path=trained/(name+'.npz')
        assert file_sha(path)==models[name]
        with np.load(path) as f:weights={k:f[k] for k in f.files}
        start,cpu=perf_counter(),process_time()
        qfit=transform(queries,weights,'query');dfit=transform(docs,weights,'document')
        project=perf_counter()-start
        for paper,qidx in group_q.items():
            didx=group_d[paper]
            vectors=score_views(queries[qidx],qfit[qidx],docs[didx],dfit[didx])
            for j,ix in enumerate(qidx):
                ranks={}
                for cell,v in vectors.items():
                    order=np.argsort(-v[j],kind='stable')[:10]
                    ranks[cell]=[actual['corpus'][didx[i]]['doc'] for i in order]
                rows.append(dict(paper=paper,qid=actual['topics'][ix]['qid'],fold=fold,ranks=ranks))
        clocks[name]=dict(projection_seconds=project,wall_seconds=perf_counter()-start,cpu_seconds=process_time()-cpu)
    assert len(rows)==len({(r['qid'],r['fold']) for r in rows})==4353
    save(RANKS,dict(rows=rows,sha256=digest(rows),models={k:v for k,v in models.items() if k.endswith('both_taught')},
                    corpus_sha256=lock['corpus_rows_sha256'],query_sha256=lock['queries_sha256'],cost=cost,search_cost=clocks))
    print('Independent QASPER predictions locked',len(rows),'checkpoint-question records',flush=True)


if __name__=='__main__':
    from pathlib import Path
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--work',type=Path,default=WORK)
    cli.add_argument('--trained',type=Path,default=Path('D:/RETECO/experiments/two-sided-dense-20261203/trained'))
    args=cli.parse_args()
    with threadpool_limits(limits=4):
        search(args.work,args.trained)
