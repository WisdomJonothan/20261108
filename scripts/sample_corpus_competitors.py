"""Draw exactly uniform competitors outside each fitting query's known group."""
import hashlib
import json
from pathlib import Path

import numpy as np

from conditional_residual_retrieval import file_sha
from score_query_fusion_ce import digest


def skip_excluded(draws, excluded):
    return draws+np.searchsorted(excluded-np.arange(len(excluded)),draws,side='right')


class CorpusCompetitors:
    size=256

    def __init__(self, root, rows, manifest):
        self.corpora={}
        self.index={}
        self.banned={}
        self.rows=rows
        for domain,identity in manifest['corpus'].items():
            path=root/'data/track1_tempo'/domain/'documents.jsonl'
            with path.open(encoding='utf8') as f:
                ids=[json.loads(line)['id'] for line in f]
            assert digest(ids)==identity['ids_sha256']
            feature=root/'emb'/f'doc_emb_mxbai_{len(ids)}.npy'
            assert file_sha(feature)==identity['vector_sha256']
            self.corpora[domain]=np.load(feature,mmap_mode='r')
            self.index[domain]={d:i for i,d in enumerate(ids)}
            assert len(self.index[domain])==len(self.corpora[domain])==identity['documents']

    def sample(self, selected, epoch, fingerprint):
        samples=np.empty((len(selected),self.size,1024),dtype=np.float32)
        population=np.empty(len(selected),dtype=np.int64)
        for j,i in enumerate(selected):
            r=self.rows[i]
            domain=r['domain']
            if i not in self.banned:
                self.banned[i]=np.array(sorted(self.index[domain][d] for d in r['group']),dtype=int)
            excluded=self.banned[i]
            population[j]=len(self.corpora[domain])-len(excluded)
            rng=np.random.default_rng([20261203,epoch,int(i)])
            draws=rng.choice(population[j],self.size,replace=False)
            indices=skip_excluded(draws,excluded)
            assert len(set(indices))==self.size and set(indices).isdisjoint(excluded)
            samples[j]=self.corpora[domain][indices]
            fingerprint.update(np.array([epoch,i],dtype='<i8').tobytes()+indices.astype('<i8').tobytes())
        return samples,population
