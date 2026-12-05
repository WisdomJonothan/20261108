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


def load_matrices(root,manifest,rows=None):
    out={}
    positive_positions=[] if rows is None else [None]*len(rows)
    for domain,identity in manifest['corpus'].items():
        with (root/'data/track1_tempo'/domain/'documents.jsonl').open(encoding='utf8') as f:
            ids=[json.loads(l)['id'] for l in f]
        assert digest(ids)==identity['ids_sha256']
        if rows is not None:
            index={doc:i for i,doc in enumerate(ids)}
            for i,row in enumerate(rows):
                if row['domain']==domain:
                    positive_positions[i]=[index[d] for d,y in zip(row['group'],row['gold'],strict=True) if y]
                    assert len(positive_positions[i])==row['n_positive']
        path=root/'emb'/f'doc_emb_mxbai_{len(ids)}.npy'
        assert file_sha(path)==identity['vector_sha256']
        source=np.load(path,mmap_mode='r')
        assert source.shape==(len(ids),1024) and source.dtype==np.float32
        docs=torch.empty(source.shape,device='cuda',dtype=torch.float32)
        for start in range(0,len(source),8192):
            block=torch.from_numpy(np.array(source[start:start+8192])).to(docs.device)
            docs[start:start+len(block)]=F.normalize(block,dim=1)
        out[domain]=docs
    if rows is None:
        return out
    assert all(v is not None for v in positive_positions)
    return out,positive_positions


def competitive_boundary(queries,selected,domain_for_row,matrices,positives,k=100):
    """Select the kth competing document, then differentiate through its score."""
    groups=defaultdict(list)
    for offset,index in enumerate(selected):
        groups[domain_for_row[index]].append(offset)
    ordered=[];values=[]
    for d,offsets in groups.items():
        q=queries[offsets]
        docs=matrices[d]
        with torch.no_grad():
            score=q@docs.T
            at=[];columns=[]
            for j,i in enumerate(offsets):
                missing=positives[selected[i]]
                at.extend([j]*len(missing))
                columns.extend(missing)
            if at:
                score[at,columns]=-torch.inf
            top=score.topk(k,dim=1,sorted=False)
            position=top.indices.gather(1,top.values.argmin(1,keepdim=True)).squeeze(1)
        selected_docs=docs.index_select(0,position)
        values.append((q*selected_docs).sum(1)*20)
        ordered.extend(offsets)
    restore=np.argsort(ordered)
    return torch.cat(values).index_select(0,torch.as_tensor(restore,device=queries.device))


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
    positives=[[0,2] if i%2==0 else [1,4] for i in range(len(domains))]
    boundary=competitive_boundary(query,selected,domains,matrices,positives,k=3)
    reference=torch.stack([((matrices[domains[i]][[j for j in range(len(matrices[domains[i]])) if j not in positives[i]]]@query[t])*20)
                           .sort(descending=True).values[2] for t,i in enumerate(selected)])
    torch.testing.assert_close(boundary,reference,rtol=1e-12,atol=1e-12)
    torch.testing.assert_close(torch.autograd.grad(boundary.sum(),query)[0],torch.autograd.grad(reference.sum(),query)[0],
                               rtol=1e-12,atol=1e-12)
