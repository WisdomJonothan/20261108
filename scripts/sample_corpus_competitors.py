"""Draw exactly uniform competitors outside each fitting query's known group."""
import json

import numpy as np

from conditional_residual_retrieval import file_sha, load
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


class StratifiedCompetitors(CorpusCompetitors):
    per_stratum=128

    def __init__(self, root, rows, manifest, source):
        super().__init__(root,rows,manifest)
        packet=load(source)
        assert packet['group_sha256']==manifest['row_sha256']
        assert len(packet['rows'])==len(rows) and digest(packet['rows'])==packet['rows_sha256']
        self.strata_sha256=packet['rows_sha256']
        self.partitions=[]
        for row,near_ids in zip(rows,packet['rows'],strict=True):
            domain=row['domain']
            index=self.index[domain]
            known={index[d] for d in row['group']}
            near=np.array(sorted({index[d] for d in near_ids}-known),dtype=np.int64)
            outside=np.array(sorted(known.union(near)),dtype=np.int64)
            rest_size=len(self.corpora[domain])-len(outside)
            assert len(near)>=self.per_stratum and rest_size>=self.per_stratum
            self.partitions.append((near,outside,rest_size))

    def sample(self, selected, epoch, fingerprint):
        features=np.empty((len(selected),self.size,1024),dtype=np.float32)
        log_weights=np.empty((len(selected),2),dtype=np.float32)
        for j,i in enumerate(selected):
            near,excluded,rest_size=self.partitions[i]
            rng=np.random.default_rng([20261203,epoch,int(i)])
            a=near[rng.choice(len(near),self.per_stratum,replace=False)]
            b=skip_excluded(rng.choice(rest_size,self.per_stratum,replace=False),excluded)
            assert len(set(a).union(b))==self.size and set(b).isdisjoint(excluded)
            indices=np.concatenate((a,b))
            features[j]=self.corpora[self.rows[i]['domain']][indices]
            log_weights[j]=np.log(np.array([len(near),rest_size])/self.per_stratum)
            fingerprint.update(np.array([epoch,i],dtype='<i8').tobytes()+indices.astype('<i8').tobytes())
        return features,log_weights
