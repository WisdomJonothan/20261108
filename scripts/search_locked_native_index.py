"""Search frozen native vectors using corpus file order for exact-score ties."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits


def file_sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def digest(obj):
    return hashlib.sha256(json.dumps(obj,separators=(',',':'),sort_keys=True).encode()).hexdigest()


def exact(scores, k=100):
    indices=np.argpartition(-scores,k-1)[:k]
    boundary=scores[indices].min()
    higher=np.flatnonzero(scores>boundary)
    selected=np.concatenate((higher,np.flatnonzero(scores==boundary)[:k-len(higher)]))
    return selected[np.lexsort((selected,-scores[selected]))]


def search(work, store, corpus_root, depth=100):
    with gzip.open(work/'queries.private.json.gz','rt',encoding='utf8') as f:
        locked=json.load(f)
    profile=json.loads((work/'query-profile-2048.json').read_text(encoding='utf8'))
    path=work/'queries-2048.npy'
    assert digest(locked['rows'])==locked['sha256']==profile['query_sha256'] and file_sha(path)==profile['vector_sha256']
    queries=np.load(path)
    predictions,clocks,identities=[],{},{}
    for d in sorted(locked['source_corpora']):
        folder=store/d
        provenance=json.loads((folder/'document-profile.json').read_text(encoding='utf8'))
        vectors=folder/'documents.fp16.npy'
        corpus=corpus_root/d/'documents.jsonl'
        assert file_sha(vectors)==provenance['vector_sha256']
        assert file_sha(corpus)==provenance['signature']['corpus_sha256']==locked['source_corpora'][d]['corpus_sha256']
        with corpus.open(encoding='utf8') as stream:
            ids=[json.loads(line)['id'] for line in stream if line.strip()]
        assert digest(ids)==provenance['ordered_ids_sha256']
        ix=[i for i,r in enumerate(locked['rows']) if r['domain']==d]
        matrix=np.load(vectors,mmap_mode='r')
        assert matrix.shape==(len(ids),queries.shape[1]) and len(set(ids))==len(ids)
        tick=perf_counter()
        with threadpool_limits(limits=4):
            for group in range(0,len(ix),32):
                positions=ix[group:group+32]
                values=np.empty((len(positions),len(ids)),np.float32)
                for start in range(0,len(ids),8192):
                    values[:,start:start+8192]=queries[positions] @ matrix[start:start+8192].astype(np.float32).T
                for k,i in enumerate(positions):
                    predictions.append(dict(domain=d,qid=locked['rows'][i]['qid'],second=[ids[j] for j in exact(values[k],depth)]))
        clocks[d]=perf_counter()-tick
        identities[d]=provenance['vector_sha256']
        print(d,len(ix),round(clocks[d],2),flush=True)
    destination='second-search.json.gz' if depth==100 else f'second-search-{depth}.json.gz'
    with gzip.open(work/destination,'wt',encoding='utf8') as out:
        json.dump(dict(rows=predictions,sha256=digest(predictions),query_sha256=locked['sha256'],
                       vector_sha256=identities,seconds=clocks),out,separators=(',',':'))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ('work','store','corpus'):
        cli.add_argument('--'+name,type=Path,required=True)
    cli.add_argument('--depth',type=int,default=100)
    a=cli.parse_args()
    search(a.work,a.store,a.corpus,a.depth)
