"""Measure the exact finite-population error of the two training samplers."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from conditional_residual_retrieval import DOMAINS,file_sha,load,save
from prepare_corpus_competition_strata import LOCK
from score_query_fusion_ce import digest
from search_corpus_competition_lodo import RANKS
from search_two_sided_dense import PUBLIC,transform,unit


def variance(n,s1,s2,k):
    sample_variance=np.maximum(0.,s2-s1*s1/n)/(n-1)
    return n*n*(1-k/n)*sample_variance/k


def score(root):
    work=root/'experiments/two-sided-dense-20261203'
    manifest=json.loads((work/'manifest.json').read_text(encoding='utf8'))
    lock=json.loads(LOCK.read_text(encoding='utf8'))
    near=load(work/'strata.private.json.gz')['rows']
    groups=load(work/'groups.private.json.gz')['rows']
    assert digest(near)==lock['rows_sha256'] and digest(groups)==lock['group_sha256']==manifest['row_sha256']
    assert file_sha(work/'query-vectors.npy')==manifest['feature_sha256']['query-vectors.npy']
    queries=unit(np.load(work/'query-vectors.npy'))
    trained=load(RANKS)
    assert digest(trained['rows'])==trained['sha256']
    rows=[];clocks={}
    for d in DOMAINS:
        start=perf_counter()
        selected=[i for i,r in enumerate(groups) if r['domain']==d]
        with (root/'data/track1_tempo'/d/'documents.jsonl').open(encoding='utf8') as stream:
            ids=[json.loads(line)['id'] for line in stream]
        path=root/'emb'/f'doc_emb_mxbai_{len(ids)}.npy'
        assert digest(ids)==manifest['corpus'][d]['ids_sha256'] and file_sha(path)==manifest['corpus'][d]['vector_sha256']
        index={doc:i for i,doc in enumerate(ids)}
        doc=np.load(path,mmap_mode='r')
        tag=f'fold{d}-query_weighted'
        model=work/'trained-lodo'/(tag+'.npz')
        assert file_sha(model)==trained['training'][tag]['model_sha256']
        with np.load(model) as w:weights={k:w[k] for k in w.files}
        original=queries[selected]
        for name,q in [('frozen',original),('uniform_taught',transform(original,weights,'query'))]:
            total=np.zeros((len(q),2))
            for lo in range(0,len(ids),2048):
                scores=q@unit(np.asarray(doc[lo:lo+2048],dtype=np.float32)).T
                mass=np.exp(20*scores.astype(np.float64))
                total[:,0]+=mass.sum(1);total[:,1]+=(mass*mass).sum(1)
            for j,i in enumerate(selected):
                group=groups[i]
                head=group['group'][:100]
                boundary=near[i]
                assert len(head)==100 and len(boundary)==900 and set(head).isdisjoint(boundary)
                head_vec=unit(doc[[index[s] for s in head]])
                boundary_vec=unit(doc[[index[s] for s in boundary]])
                head_mass=np.exp(20*(head_vec@q[j]).astype(np.float64))
                boundary_mass=np.exp(20*(boundary_vec@q[j]).astype(np.float64))
                head_totals=np.array([head_mass.sum(),head_mass@head_mass])
                boundary_totals=np.array([boundary_mass.sum(),boundary_mass@boundary_mass])
                outside=total[j]-head_totals
                far=outside-boundary_totals
                assert np.all(far>0)
                u=variance(len(ids)-100,*outside,256)
                s=variance(900,*boundary_totals,128)+variance(len(ids)-1000,*far,128)
                rows.append(dict(domain=d,qid=group['qid'],arm=name,
                    boundary_mass_share=float(boundary_totals[0]/total[j,0]),
                    uniform_relative_se=float(np.sqrt(u)/total[j,0]),
                    stratified_relative_se=float(np.sqrt(s)/total[j,0])))
        clocks[d]=perf_counter()-start
        print('Exact sampling uncertainty',d,len(selected),round(clocks[d],2),flush=True)
    assert len(rows)==2422
    fields=('boundary_mass_share','uniform_relative_se','stratified_relative_se')
    per={}
    for arm in ('frozen','uniform_taught'):
        per[arm]={d:np.mean([[r[k] for k in fields] for r in rows if r['arm']==arm and r['domain']==d],axis=0).tolist()
                  for d in DOMAINS}
    macro={a:dict(zip(fields,np.mean(list(v.values()),axis=0).tolist())) for a,v in per.items()}
    save(PUBLIC/'native_competition_sampling_variance_20261203.json.gz',dict(rows=rows,macro=macro,fields=fields,per_domain=per,
         clock_seconds=clocks,group_sha256=lock['group_sha256'],strata_sha256=lock['rows_sha256'],prior_rank_sha256=trained['sha256']))
    print(macro,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--root',type=Path,default=Path('D:/RETECO'))
    args=cli.parse_args()
    with threadpool_limits(limits=4):score(args.root)
