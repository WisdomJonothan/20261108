"""Run exact full-corpus search for all held-out dense projections in bounded memory."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from time import perf_counter,process_time

import numpy as np
from scipy.special import ndtr
from threadpoolctl import threadpool_limits

from conditional_residual_retrieval import DOMAINS,file_sha,load,save
from score_query_fusion_ce import digest


PUBLIC=Path(__file__).resolve().parents[1]/'results/analysis'
ARMS=('frozen','query_gold','query_taught','both_gold','both_taught')
FROZEN=PUBLIC/'two_sided_dense_rankings_20261203.json.gz'
CORPUS_ARMS=('frozen','query_unweighted','query_weighted','both_unweighted','both_weighted')
CORPUS_RANKINGS=PUBLIC/'corpus_competition_rankings_20261203.json.gz'


def unit(v):
    return v/np.maximum(np.linalg.norm(v,axis=1,keepdims=True),np.float32(1e-12))


def transform(standardized,weights,prefix):
    hidden=(standardized@weights[prefix+'.down.weight'].T)*np.float32(32)
    hidden*=ndtr(hidden)
    return unit(standardized+(hidden@weights[prefix+'.up.weight'].T)/np.float32(32))


def best(scores,indices):
    cutoff=np.partition(scores,-100)[-100]
    above=np.flatnonzero(scores>cutoff)
    tied=np.flatnonzero(scores==cutoff)
    needed=100-len(above)
    if len(tied)>needed:tied=tied[np.argsort(indices[tied],kind='stable')[:needed]]
    choice=np.concatenate((above,tied))
    return choice[np.lexsort((indices[choice],-scores[choice]))]


def merge(scores,block_ids,previous):
    for i,part in enumerate(scores):
        ids,old=previous[i]
        joined=np.concatenate((old,part));where=np.concatenate((ids,block_ids))
        if len(joined)<100:previous[i]=(where,joined);continue
        selected=best(joined,where)
        previous[i]=(where[selected],joined[selected])


def main(root,work,destination=FROZEN,competition=False):
    manifest=json.loads((work/'manifest.json').read_text(encoding='utf8')); groups=load(work/'groups.private.json.gz')['rows']
    assert digest(groups)==manifest['row_sha256'] and checksum_queries(work,manifest)
    query=unit(np.load(work/'query-vectors.npy'))
    arms=CORPUS_ARMS if competition else ARMS
    trained=work/('trained-competition' if competition else 'trained');cases={};cost={}
    for fold in range(3):
        ordering=set();draws=set()
        for arm in arms[1:]:
            tag=f'fold{fold}-{arm}'
            record=json.loads((trained/(tag+'.json')).read_text(encoding='utf8'))
            assert record['inputs']==manifest['row_sha256'] and file_sha(trained/(tag+'.npz'))==record['model_sha256']
            fit=[(r['domain'],r['qid']) for r in groups if r['fold']!=fold and r['n_positive']]
            assert digest(fit)==record['fit_keys_sha256']
            ordering.add(tuple(record['epoch_order_hashes']))
            if competition:
                assert record['sampled_documents_per_query']==256
                draws.add(record['competition_draws_sha256'])
            with np.load(trained/(tag+'.npz')) as arrays:cases[fold,arm]={k:arrays[k] for k in arrays.files}
            cost[tag]=record
        assert len(ordering)==1 and (not competition or len(draws)==1)
    signature=digest([manifest['feature_sha256'],file_sha(Path(__file__)),[(k,v['model_sha256']) for k,v in cost.items()]])
    out=[];profiles={}
    for domain in DOMAINS:
        prefix='corpus-competition' if competition else 'search'
        dst=work/f'{prefix}-{domain}.json.gz'
        if dst.exists():
            packet=load(dst)
            assert packet['signature']==signature and digest(packet['rows'])==packet['sha256']
            out.extend(packet['rows']);profiles[domain]=packet['timing'];continue
        tick=perf_counter();cpu=process_time()
        with (root/'data/track1_tempo'/domain/'documents.jsonl').open(encoding='utf8') as src:
            ids=[json.loads(l)['id'] for l in src]
        identity=manifest['corpus'][domain]
        path=root/'emb'/f'doc_emb_mxbai_{len(ids)}.npy'
        assert digest(ids)==identity['ids_sha256'] and file_sha(path)==identity['vector_sha256']
        vectors=np.load(path,mmap_mode='r')
        rows=[dict(domain=domain,qid=r['qid'],fold=r['fold'],component=r['component'],ranks={}) for r in groups if r['domain']==domain]
        local={r['qid']:r for r in rows}
        matrices={};previous={};members={};clocks=defaultdict(float)
        for fold in range(3):
            ixs=[i for i,r in enumerate(groups) if r['domain']==domain and r['fold']==fold]
            if not ixs:continue
            members[fold]=[groups[i]['qid'] for i in ixs]
            for arm in arms:
                begun=perf_counter();q=query[ixs]
                matrices[fold,arm]=q if arm=='frozen' else transform(q,cases[fold,arm],'query')
                clocks[arm+'/query_projection_seconds']+=perf_counter()-begun
                previous[fold,arm]=[(np.empty(0,np.int32),np.empty(0,np.float32)) for _ in ixs]
        for start in range(0,len(ids),2048):
            end=min(start+2048,len(ids));raw=unit(np.asarray(vectors[start:end],dtype=np.float32))
            block_ids=np.arange(start,end,dtype=np.int32)
            for (fold,arm),projected in matrices.items():
                begun=perf_counter()
                block=transform(raw,cases[fold,arm],'document') if arm.startswith('both') else raw
                clocks[arm+'/document_projection_seconds']+=perf_counter()-begun
                begun=perf_counter();scores=projected@block.T
                merge(scores,block_ids,previous[fold,arm])
                clocks[arm+'/search_and_topk_seconds']+=perf_counter()-begun
        for (fold,arm),ranked in previous.items():
            for qid,(indices,scores) in zip(members[fold],ranked,strict=True):
                assert len(set(indices))==100 and np.all(scores[:-1]>=scores[1:])
                local[qid]['ranks'][arm]=[ids[i] for i in indices]
        timing=dict(stage_seconds=dict(clocks),total_wall_seconds=perf_counter()-tick,total_cpu_seconds=process_time()-cpu,
                    documents=len(ids),queries=len(rows),cpu_threads=4,block_size=2048)
        save(dst,dict(rows=rows,sha256=digest(rows),signature=signature,timing=timing))
        out.extend(rows);profiles[domain]=timing
        print('Complete corpus',domain,len(ids),'documents',len(rows),'queries',round(timing['total_wall_seconds'],2),flush=True)
    assert len(out)==1211 and len({(r['domain'],r['qid']) for r in out})==1211 and all(set(r['ranks'])==set(arms) for r in out)
    save(destination,dict(rows=out,sha256=digest(out),signature=signature,training_cost=cost,search_cost=profiles,
                     supervision_lock_sha256=manifest['row_sha256'],inputs_sha256=manifest['feature_sha256']))


def checksum_queries(work,manifest):
    return file_sha(work/'query-vectors.npy')==manifest['feature_sha256']['query-vectors.npy']


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--root',type=Path,default=Path('D:/RETECO'));cli.add_argument('--work',type=Path,required=True)
    cli.add_argument('--predictions',type=Path)
    cli.add_argument('--competition',action='store_true')
    a=cli.parse_args()
    with threadpool_limits(limits=4):main(a.root,a.work,a.predictions or (CORPUS_RANKINGS if a.competition else FROZEN),a.competition)
