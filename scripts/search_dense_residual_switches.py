"""Switch the two residuals of each fixed checkpoint independently during exact retrieval."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from threadpoolctl import threadpool_limits

from conditional_residual_retrieval import DOMAINS as NATIVE, file_sha, load, save
from prepare_bright_full_pipeline import DOMAINS as BRIGHT
from score_query_fusion_ce import digest
from search_bright_two_sided import RANKINGS as BRIGHT_RANKINGS
from search_two_sided_dense import PUBLIC, merge, transform, unit


CELLS=('00','10','01','11')
INTERACTION_CELLS=(*CELLS,'additive_full','joint_half','additive_half')


def output(dataset,interaction=False):
    stage='score_interaction' if interaction else 'residual_switches'
    return PUBLIC/f'{dataset}_dense_{stage}_20261203.json.gz'


def score_views(q, fitted_q, raw, adjusted):
    original=q@raw.T
    query=fitted_q@raw.T
    document=q@adjusted.T
    joint=fitted_q@adjusted.T
    combined=query.astype(np.float64)+document
    return {'00':original,'10':query,'01':document,'11':joint,
            'additive_full':combined-original,'joint_half':(combined+original+joint)*.25,
            'additive_half':combined*.5}


def run(dataset, root, interaction=False):
    native = dataset=='native'
    work = root/'experiments/two-sided-dense-20261203'
    external = root/'experiments/bright-full-pipeline-20261202'
    lock=json.loads((PUBLIC/'two_sided_dense_windows_lock_20261203.json').read_text(encoding='utf8'))
    weights={}
    for fold in range(3):
        tag=f'fold{fold}-both_taught'
        path=work/'trained'/(tag+'.npz')
        assert file_sha(path)==lock['models'][tag]
        with np.load(path) as arr:
            weights[fold]={k:arr[k] for k in arr}
    if native:
        reference=load(work/'windows-predictions.private.json.gz')
        assert reference['sha256']==lock['prediction_sha256']
        manifest=json.loads((work/'manifest.json').read_text(encoding='utf8'))
        groups=load(work/'groups.private.json.gz')
        assert digest(groups['rows'])==groups['sha256']==lock['supervision_sha256']
        queries=[{key:r[key] for key in ('qid','domain','fold','component')} for r in groups['rows']]
        path=work/'query-vectors.npy'
        assert file_sha(path)==lock['inputs_sha256']['query-vectors.npy']
    else:
        reference=load(BRIGHT_RANKINGS)
        groups=load(external/'queries.private.json.gz')
        assert digest(groups['rows'])==groups['input_sha256']
        queries=[{key:r[key] for key in ('qid','domain','excluded_ids')} for r in groups['rows']]
        path=external/'query-encoder/vectors-frozen.npy'
        assert file_sha(path)==reference['query_sha256']
    assert digest(reference['rows'])==reference['sha256']
    saved={(r['domain'],r['qid']):r['ranks'] for r in reference['rows']}
    vectors=unit(np.load(path))
    rows,costs=[],{}
    for domain in (NATIVE if native else BRIGHT):
        tick,cpu=perf_counter(),process_time()
        folder=(root if native else external/domain)
        content=folder/'data/track1_tempo'/domain/'documents.jsonl'
        if not native:
            assert file_sha(content)==reference['costs'][domain]['corpus_sha256']
        with content.open(encoding='utf8') as stream:
            ids=[json.loads(line)['id'] for line in stream]
        path=root/'emb'/f'doc_emb_mxbai_{len(ids)}.npy' if native else folder/'documents.npy'
        expected=manifest['corpus'][domain]['vector_sha256'] if native else reference['costs'][domain]['embedding_sha256']
        assert file_sha(path)==expected
        if native:
            assert digest(ids)==manifest['corpus'][domain]['ids_sha256']
        docs=np.load(path,mmap_mode='r')
        positions={doc:i for i,doc in enumerate(ids)}
        assert len(positions)==len(docs)==len(ids)
        clocks=defaultdict(float)
        control_counts=defaultdict(int)
        for fold in range(3):
            selected=[i for i,r in enumerate(queries) if r['domain']==domain and (not native or r['fold']==fold)]
            if not selected:
                continue
            local=[queries[i] for i in selected]
            q=vectors[selected]
            start=perf_counter()
            fitted_q=transform(q,weights[fold],'query')
            clocks['query_transform']+=perf_counter()-start
            masks=[np.array([positions[d] for d in (r.get('excluded_ids') or []) if d in positions],dtype=int) for r in local]
            cells=INTERACTION_CELLS if interaction else CELLS
            heads={c:[(np.empty(0,np.int32),np.empty(0,np.float32)) for _ in selected] for c in cells}
            for begin in range(0,len(ids),2048):
                end=min(begin+2048,len(ids))
                start=perf_counter()
                raw=unit(np.asarray(docs[begin:end],dtype=np.float32))
                adjusted=transform(raw,weights[fold],'document')
                clocks['index_normalize_and_transform']+=perf_counter()-start
                axis=np.arange(begin,end,dtype=np.int32)
                start=perf_counter()
                scores_by_cell=score_views(q,fitted_q,raw,adjusted) if interaction else {
                    '00':q@raw.T,'10':fitted_q@raw.T,'01':q@adjusted.T,'11':fitted_q@adjusted.T}
                clocks['shared_products_and_algebra']+=perf_counter()-start
                for c,scores in scores_by_cell.items():
                    start=perf_counter()
                    for i,m in enumerate(masks):
                        if m.size:
                            scores[i,m[(m>=begin)&(m<end)]-begin]=-np.inf
                    merge(scores,axis,heads[c])
                    clocks['search_'+c]+=perf_counter()-start
            for j,r in enumerate(local):
                ranks={}
                for c in cells:
                    idx,vals=heads[c][j]
                    assert len(set(idx))==100 and np.isfinite(vals).all() and set(idx).isdisjoint(masks[j])
                    ranks[c]=[ids[k] for k in idx]
                old=saved[domain,r['qid']]
                for c,k in [('00','frozen'),('11','both_taught' if native else f'fold{fold}-both_taught')]:
                    control_counts[c+'/compared']+=1
                    control_counts[c+'/identical100']+=int(ranks[c]==old[k])
                    control_counts[c+'/identical10']+=int(ranks[c][:10]==old[k][:10])
                    control_counts[c+'/same100']+=int(set(ranks[c])==set(old[k]))
                rows.append(dict(domain=domain,qid=r['qid'],fold=fold,ranks=ranks))
        costs[domain]=dict(wall_seconds=perf_counter()-tick,cpu_seconds=process_time()-cpu,
                           stages=dict(clocks),control_reproduction=dict(control_counts))
        print('Crossed full-corpus search',dataset,domain,round(costs[domain]['wall_seconds'],2),flush=True)
    assert len(rows)==len({(r['domain'],r['qid'],r['fold']) for r in rows})==(1211 if native else 4152)
    save(output(dataset,interaction),dict(dataset=dataset,rows=rows,sha256=digest(rows),reference_sha256=reference['sha256'],
                              model_hashes={f:lock['models'][f'fold{f}-both_taught'] for f in range(3)},cost=costs))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('dataset',choices=('native','bright'))
    cli.add_argument('--root',type=Path,default=Path('D:/RETECO'))
    cli.add_argument('--score-interaction',action='store_true')
    args=cli.parse_args()
    with threadpool_limits(limits=4):
        run(args.dataset,args.root,args.score_interaction)
