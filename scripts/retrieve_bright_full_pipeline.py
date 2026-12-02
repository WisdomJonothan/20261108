"""Exact full-corpus BRIGHT retrieval for frozen and fixed adapted query encoders."""
import argparse
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from threadpoolctl import threadpool_limits

from conditional_residual_retrieval import load,save,file_sha,top_stable
from prepare_bright_full_pipeline import DOMAINS
from score_query_fusion_ce import digest


def retrieve(work,domains):
    packet=load(work/'queries.private.json.gz')
    assert digest(packet['rows'])==packet['input_sha256']
    public=Path(__file__).resolve().parents[1]/'results/analysis'
    lock=json.loads((public/'bright_full_pipeline_query_lock_20261202.json').read_text(encoding='utf8'))
    summary=json.loads((work/'query-encoder/summary.json').read_text(encoding='utf8'))
    assert summary['checkpoint_sha256']['adapted']==lock['query_adapter_sha256']
    assert summary['query_sha256']==lock['query_sha256']==packet['query_sha256']
    queries={arm:np.load(work/f'query-encoder/vectors-{arm}.npy') for arm in ('frozen','adapted')}
    assert all(len(v)==len(packet['rows']) for v in queries.values())
    for domain in domains:
        start=perf_counter()
        folder=work/domain
        destination=folder/'retrieval.json.gz'
        if destination.exists():
            old=load(destination)
            assert old['query_sha256']==packet['query_sha256'] and digest(old['rows'])==old['sha256']
            print('Retain frozen retrieval',domain,flush=True)
            continue
        corpus=folder/'data/track1_tempo'/domain/'documents.jsonl'
        profile=json.loads((folder/'document-profile.json').read_text(encoding='utf8'))
        assert file_sha(corpus)==profile['signature']['corpus_sha256']
        assert file_sha(folder/'documents.npy')==profile['embedding_sha256']
        ids=[]
        with corpus.open(encoding='utf8') as stream:
            for line in stream:
                ids.append(json.loads(line)['id'])
        assert len(ids)==len(set(ids))
        index={doc:i for i,doc in enumerate(ids)}
        matrix=np.load(folder/'documents.npy',mmap_mode='r')
        assert len(matrix)==len(ids)
        positions=[i for i,r in enumerate(packet['rows']) if r['domain']==domain]
        tick=perf_counter()
        scores={arm:queries[arm][positions]@matrix.T for arm in queries}
        rows,inputs=[],[]
        for j,i in enumerate(positions):
            q=packet['rows'][i]
            exclusions=[index[d] for d in q.get('excluded_ids') or [] if d in index]
            pools={}
            for arm in queries:
                scores[arm][j,exclusions]=-np.inf
                chosen=top_stable(scores[arm][j],100)
                assert np.isfinite(scores[arm][j,chosen]).all()
                pools[arm]=[ids[k] for k in chosen]
            union=list(dict.fromkeys([*pools['frozen'],*pools['adapted']]))
            dense={arm:[float(scores[arm][j,index[d]]) for d in union] for arm in queries}
            rows.append(dict(domain=domain,qid=q['qid'],cohort='BRIGHT',docs=union,pools=pools,dense=dense,
                             native_exact_overlap=q['native_exact_overlap'],excluded_ids_sha256=digest(q.get('excluded_ids') or [])))
            inputs.append(dict(dataset=domain,domain=domain,qid=q['qid'],query=q['query'],docs=union))
        search=perf_counter()-tick
        save(destination,dict(rows=rows,sha256=digest(rows),query_sha256=packet['query_sha256'],
                              corpus_sha256=profile['signature']['corpus_sha256'],embedding_sha256=profile['embedding_sha256'],
                              search_seconds=search,preparation_seconds=perf_counter()-start,
                              query_vector_sha256={a:file_sha(work/f'query-encoder/vectors-{a}.npy') for a in queries},
                              source='Full official short-document corpus; legal excluded_ids masked before both exact top100 searches'))
        save(folder/'ce-inputs.private.json.gz',dict(rows=inputs,input_sha256=digest(inputs),
              query_sha256=digest([{k:r[k] for k in ('dataset','domain','qid','query')} for r in inputs])))
        print('Full BRIGHT candidate union frozen',domain,len(rows),'search_seconds',round(search,3),flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--work',type=Path,default=Path('D:/RETECO/experiments/bright-full-pipeline-20261202'))
    cli.add_argument('--domain',action='append',choices=DOMAINS)
    a=cli.parse_args()
    with threadpool_limits(limits=2):
        retrieve(a.work,a.domain or DOMAINS)
