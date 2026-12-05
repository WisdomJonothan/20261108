"""Prepare frozen candidate unions and crossed dense values for the held BGE comparison."""
import argparse
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from conditional_residual_retrieval import DOMAINS,file_sha,load,save
from score_query_fusion_ce import digest
from search_corpus_competition_lodo import BOUNDARY_RANKS
from search_two_sided_dense import PUBLIC,transform,unit


LOCK=PUBLIC/'native_boundary_fusion_lock_20261205.json'


def prepare(root,work):
    p=load(BOUNDARY_RANKS)
    assert digest(p['rows'])==p['sha256']
    features=root/'experiments/two-sided-dense-20261203'
    doc_index=json.loads((features/'manifest.json').read_text(encoding='utf8'))
    assignments=json.loads((PUBLIC/'native_crossfit_assignment_20261203.json').read_text(encoding='utf8'))
    assert digest(assignments['rows'])==assignments['sha256']
    positions={(r['domain'],r['qid']):i for i,r in enumerate(assignments['rows'])}
    bank=load(features/'groups.private.json.gz')
    assert digest(bank['rows'])==doc_index['row_sha256']
    assert [(r['domain'],r['qid']) for r in bank['rows']]==list(positions)
    q_file=features/'query-vectors.npy'
    assert file_sha(q_file)==doc_index['feature_sha256']['query-vectors.npy']==p['inputs_sha256']['query-vectors.npy']
    query=unit(np.load(q_file))
    selected={(r['domain'],r['qid']):r for r in p['rows']}
    crossed={}
    for domain in DOMAINS:
        tag=f'fold{domain}-query_dynamic_boundary'
        path=features/'trained-boundary'/(tag+'.npz')
        assert file_sha(path)==p['training'][tag]['model_sha256']
        with np.load(path) as f:model={k:f[k] for k in f.files}
        corpus=root/'data/track1_tempo'/domain/'documents.jsonl'
        with corpus.open(encoding='utf8') as stream:
            ids=[json.loads(line)['id'] for line in stream]
        index={d:i for i,d in enumerate(ids)}
        path=root/'emb'/f'doc_emb_mxbai_{len(ids)}.npy'
        expected=doc_index['corpus'][domain]
        assert digest(ids)==expected['ids_sha256'] and file_sha(path)==expected['vector_sha256']
        vectors=np.load(path,mmap_mode='r')
        for key,r in selected.items():
            if key[0]!=domain:continue
            a,b=r['ranks']['frozen'],r['ranks']['query_dynamic_boundary']
            assert len(set(a))==len(set(b))==100
            docs=list(dict.fromkeys([*a,*b]))
            q=query[positions[key]:positions[key]+1]
            q_fit=transform(q,model,'query')
            d=unit(vectors[[index[x] for x in docs]])
            raw=(q@d.T)[0]
            fit=(q_fit@d.T)[0]
            for rank,score in [(a,raw),(b,fit)]:
                local=dict(zip(docs,score,strict=True))
                values=np.array([local[x] for x in rank])
                assert np.min(values[:-1]-values[1:])>=-1e-6
            crossed[key]=dict(docs=docs,pools=dict(frozen=a,dynamic=b),scores=dict(frozen=raw.tolist(),dynamic=fit.tolist()))
        print('Prepared matched dense candidates',domain,flush=True)
    summary={}
    for fold in range(3):
        old=root/'experiments/native-crossfit-20261203'/f'fold{fold}'
        inputs=load(old/'held-inputs.private.json.gz')
        cache=load(old/'tuned-scores.json.gz')
        assert digest(inputs['rows'])==inputs['input_sha256'] and digest(cache['rows'])==cache['row_sha256']
        assert cache['query_sha256']==inputs['query_sha256']
        rows=[];metadata=[];new=0
        for r,c in zip(inputs['rows'],cache['rows'],strict=True):
            key=r['domain'],r['qid']
            a=crossed[key]
            assert (c['domain'],c['qid'],c['docs'])==(r['domain'],r['qid'],r['docs'])
            rows.append(dict(r,docs=a['docs']))
            metadata.append(dict(domain=key[0],qid=key[1],component=selected[key]['component'],**a))
            new+=len(set(a['docs'])-set(c['docs']))
        folder=work/f'fold{fold}'
        folder.mkdir(parents=True,exist_ok=True)
        save(folder/'inputs.private.json.gz',dict(rows=rows,input_sha256=digest(rows),query_sha256=inputs['query_sha256']))
        save(folder/'crossed.json.gz',dict(rows=metadata,sha256=digest(metadata),input_sha256=digest(rows)))
        summary[str(fold)]=dict(queries=len(rows),new_pairs=new,union_pairs=sum(len(r['docs']) for r in rows),
            input_sha256=digest(rows),metadata_sha256=digest(metadata),cache_sha256=cache['row_sha256'],model_sha256=cache['model_sha256'])
    LOCK.write_text(json.dumps(dict(native_rank_sha256=p['sha256'],assignment_sha256=assignments['sha256'],folds=summary),indent=2)+'\n',
                    encoding='utf8')
    print(summary,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--root',type=Path,default=Path('D:/RETECO'))
    cli.add_argument('--work',type=Path,default=Path('D:/RETECO/experiments/boundary-fusion-20261205'))
    a=cli.parse_args()
    with threadpool_limits(limits=4):prepare(a.root,a.work)
