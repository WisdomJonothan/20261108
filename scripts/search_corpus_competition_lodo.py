"""Score each native domain with query projections fitted exclusively on the other twelve."""
import argparse
import json
from pathlib import Path
from time import perf_counter,process_time

import numpy as np
from threadpoolctl import threadpool_limits

from conditional_residual_retrieval import DOMAINS,file_sha,load,save
from score_query_fusion_ce import digest
from search_two_sided_dense import PUBLIC,merge,transform,unit


ARMS=('frozen','query_taught','query_unweighted','query_weighted')
RANKS=PUBLIC/'native_lodo_corpus_competition_ranks_20261203.json.gz'
STRATIFIED_ARMS=('query_strata_unweighted','query_strata_weighted')
STRATIFIED_RANKS=PUBLIC/'native_lodo_stratified_ranks_20261203.json.gz'
EXACT_RANKS=PUBLIC/'native_lodo_exact_ranks_20261203.json.gz'


def search(root,stratified=False,exact=False):
    work=root/'experiments/two-sided-dense-20261203'
    identity=json.loads((work/'manifest.json').read_text(encoding='utf8'))
    groups=load(work/'groups.private.json.gz')
    assert digest(groups['rows'])==groups['sha256']==identity['row_sha256']
    assert file_sha(work/'query-vectors.npy')==identity['feature_sha256']['query-vectors.npy']
    queries=unit(np.load(work/'query-vectors.npy'))
    if stratified or exact:
        source=json.loads((PUBLIC/'native_competition_strata_lock_20261203.json').read_text(encoding='utf8'))
        assert source['group_sha256']==groups['sha256']
        prior=load(STRATIFIED_RANKS if exact else RANKS)
        assert digest(prior['rows'])==prior['sha256'] and prior['inputs_sha256']==identity['feature_sha256']
        fixed={(r['domain'],r['qid']):r for r in prior['rows']}
    rows=[];cost={};training={}
    for domain in DOMAINS:
        tick,cpu=perf_counter(),process_time()
        selected=[i for i,r in enumerate(groups['rows']) if r['domain']==domain]
        fit=[(r['domain'],r['qid']) for r in groups['rows'] if r['domain']!=domain and r['n_positive']]
        q=queries[selected];arms={} if (stratified or exact) else {'frozen':q}
        updates=set();draws=set()
        folder=work/('trained-exact' if exact else 'trained-stratified' if stratified else 'trained-lodo')
        active=('query_exact',) if exact else STRATIFIED_ARMS if stratified else ARMS[1:]
        for arm in active:
            tag=f'fold{domain}-{arm}'
            data=json.loads((folder/(tag+'.json')).read_text(encoding='utf8'))
            weights=folder/(tag+'.npz')
            assert file_sha(weights)==data['model_sha256'] and data['fit_keys_sha256']==digest(fit)
            assert data['fold']==domain and set(data['fit_domain_counts'])==set(DOMAINS)-{domain}
            assert data['inputs']==identity['row_sha256'] and data['held_queries']==len(selected)
            updates.add(tuple(data['epoch_order_hashes']))
            if stratified:
                assert data['strata_sha256']==source['rows_sha256']
                assert data['epoch_order_hashes']==prior['training'][f'fold{domain}-query_weighted']['epoch_order_hashes']
            if exact:
                assert data['epoch_order_hashes']==prior['training'][f'fold{domain}-query_strata_weighted']['epoch_order_hashes']
                assert data['embedding_sha256']=={d:r['vector_sha256'] for d,r in identity['corpus'].items() if d!=domain}
                assert data['exact_query_document_products']==8*sum(identity['corpus'][d]['documents'] for d,_ in fit)
            elif arm!='query_taught':
                draws.add(data['competition_draws_sha256'])
            with np.load(weights) as w:arms[arm]=transform(q,{k:w[k] for k in w.files},'query')
            training[tag]=data
        assert len(updates)==1 and len(draws)==(0 if exact else 1)
        with (root/'data/track1_tempo'/domain/'documents.jsonl').open(encoding='utf8') as stream:
            ids=[json.loads(line)['id'] for line in stream]
        src=root/'emb'/f'doc_emb_mxbai_{len(ids)}.npy'
        assert digest(ids)==identity['corpus'][domain]['ids_sha256'] and file_sha(src)==identity['corpus'][domain]['vector_sha256']
        features=np.load(src,mmap_mode='r')
        prev={a:[(np.empty(0,np.int32),np.empty(0,np.float32)) for _ in selected] for a in arms}
        clocks={a:0. for a in arms}
        for lo in range(0,len(ids),2048):
            hi=min(lo+2048,len(ids))
            block=unit(np.asarray(features[lo:hi],dtype=np.float32))
            axis=np.arange(lo,hi,dtype=np.int32)
            for arm,matrix in arms.items():
                t=perf_counter()
                merge(matrix@block.T,axis,prev[arm])
                clocks[arm]+=perf_counter()-t
        for j,i in enumerate(selected):
            r=groups['rows'][i]
            ranks={a:[ids[k] for k in prev[a][j][0]] for a in arms}
            if stratified or exact:
                historical=fixed[domain,r['qid']]
                assert historical['component']==r['component']
                ranks.update(historical['ranks'])
            assert all(len(set(rank))==len(rank)==100 for rank in ranks.values())
            rows.append(dict(domain=domain,qid=r['qid'],component=r['component'],ranks=ranks))
        cost[domain]=dict(documents=len(ids),questions=len(selected),wall_seconds=perf_counter()-tick,cpu_seconds=process_time()-cpu,
                          search_seconds=clocks)
        print('Held entire domain',domain,len(selected),round(cost[domain]['wall_seconds'],2),flush=True)
    assert len(rows)==1211 and len(training)==(13 if exact else 26 if stratified else 39)
    result=dict(rows=rows,sha256=digest(rows),training=training,cost=cost,inputs_sha256=identity['feature_sha256'])
    if stratified or exact:
        result.update(prior_sha256=prior['sha256'],strata_sha256=source['rows_sha256'])
    save(EXACT_RANKS if exact else STRATIFIED_RANKS if stratified else RANKS,result)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--root',type=Path,default=Path('D:/RETECO'))
    modes=cli.add_mutually_exclusive_group()
    modes.add_argument('--stratified',action='store_true')
    modes.add_argument('--exact',action='store_true')
    a=cli.parse_args()
    with threadpool_limits(limits=4):search(a.root,a.stratified,a.exact)
