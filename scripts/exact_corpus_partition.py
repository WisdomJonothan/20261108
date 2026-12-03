"""Compute exact differentiable retrieval normalizers against frozen corpus vectors."""
from collections import defaultdict
import json

import numpy as np
import torch
from torch.nn import functional as F

from conditional_residual_retrieval import file_sha
from score_query_fusion_ce import digest


def log_partition(queries,selected,domain_for_row,matrices):
    by_domain=defaultdict(list)
    for offset,index in enumerate(selected):
        by_domain[domain_for_row[index]].append(offset)
    at=[];values=[]
    for domain,offsets in by_domain.items():
        at.extend(offsets)
        query=queries[offsets]
        values.append(torch.logsumexp((query@matrices[domain].T)*20,dim=1))
    restore=np.argsort(at)
    return torch.cat(values).index_select(0,torch.as_tensor(restore,device=queries.device))


def load_matrices(root,manifest):
    out={}
    for domain,identity in manifest['corpus'].items():
        with (root/'data/track1_tempo'/domain/'documents.jsonl').open(encoding='utf8') as f:
            ids=[json.loads(l)['id'] for l in f]
        assert digest(ids)==identity['ids_sha256']
        path=root/'emb'/f'doc_emb_mxbai_{len(ids)}.npy'
        assert file_sha(path)==identity['vector_sha256']
        source=np.load(path,mmap_mode='r')
        assert source.shape==(len(ids),1024) and source.dtype==np.float32
        docs=torch.empty(source.shape,device='cuda',dtype=torch.float32)
        for start in range(0,len(source),8192):
            block=torch.from_numpy(np.array(source[start:start+8192])).to(docs.device)
            docs[start:start+len(block)]=F.normalize(block,dim=1)
        out[domain]=docs
    return out


def check():
    generator=torch.Generator().manual_seed(431)
    query=torch.randn(7,5,generator=generator,dtype=torch.float64).requires_grad_()
    matrices={k:torch.randn(13+i,5,generator=generator,dtype=torch.float64) for i,k in enumerate('abc')}
    domains=['a','b','c','a','c','b','a']
    selected=[4,0,1,5,3,6,2]
    result=log_partition(query,selected,domains,matrices)
    expect=torch.stack([torch.logsumexp((matrices[domains[s]]@query[i])*20,dim=0) for i,s in enumerate(selected)])
    torch.testing.assert_close(result,expect,rtol=1e-12,atol=1e-12)
    torch.testing.assert_close(torch.autograd.grad(result.sum(),query)[0],torch.autograd.grad(expect.sum(),query)[0],
                               rtol=1e-12,atol=1e-12)
