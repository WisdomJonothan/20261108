"""Fit the registered native query-only and two-sided dense retrieval students."""
import argparse
from collections import Counter
import hashlib
import json
from math import sqrt
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from conditional_residual_retrieval import DOMAINS,file_sha,load
from score_query_fusion_ce import digest


ARMS=('query_gold','query_taught','both_gold','both_taught')


class Projection(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.down=nn.Linear(1024,width,bias=False)
        self.up=nn.Linear(width,1024,bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self,values):
        unit=F.normalize(values,dim=-1)
        shift=self.up(F.gelu(self.down(unit*sqrt(1024))))/sqrt(1024)
        return F.normalize(unit+shift,dim=-1)


class Retriever(nn.Module):
    def __init__(self,arm):
        super().__init__()
        self.query=Projection(64 if arm.startswith('both') else 128)
        self.document=Projection(64) if arm.startswith('both') else None

    def documents(self,vectors):
        return self.document(vectors) if self.document is not None else F.normalize(vectors,dim=-1)


def main(work, competition_root=None, leave_domain_out=False, stratified=False, exact=False, boundary=False,
         boundary_replication_seed=None):
    cpu_start=perf_counter()
    manifest=json.loads((work/'manifest.json').read_text(encoding='utf8'))
    bank=load(work/'groups.private.json.gz');rows=bank['rows']
    assert digest(rows)==manifest['row_sha256']==bank['sha256']
    assert all(file_sha(work/name)==h for name,h in manifest['feature_sha256'].items())
    sampler=None
    arms=ARMS
    seed=431 if boundary_replication_seed is None else boundary_replication_seed
    assert boundary_replication_seed is None or boundary
    if exact:
        assert leave_domain_out and competition_root is not None and not stratified
        arms=('query_fixed_boundary','query_dynamic_boundary') if boundary else ('query_exact',)
        if boundary_replication_seed is not None:
            arms=('query_dynamic_boundary',)
    else:
        assert not boundary
    if not exact and stratified:
        assert leave_domain_out and competition_root is not None
        from sample_corpus_competitors import StratifiedCompetitors
        sampler=StratifiedCompetitors(competition_root,rows,manifest,work/'strata.private.json.gz')
        arms=('query_strata_unweighted','query_strata_weighted')
    elif not exact and competition_root is not None:
        from sample_corpus_competitors import CorpusCompetitors
        sampler=CorpusCompetitors(competition_root,rows,manifest)
        arms=('query_unweighted','query_weighted','both_unweighted','both_weighted')
    if leave_domain_out and not (stratified or exact):
        assert sampler is not None
        arms=('query_taught','query_unweighted','query_weighted')
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32=False
    torch.cuda.set_per_process_memory_fraction(.34 if exact else .16)
    def tensor(name):
        return torch.from_numpy(np.load(work/name)).float().cuda()
    documents=tensor('group-vectors.npy');queries=tensor('query-vectors.npy');raw_teacher=tensor('teacher.npy')
    with torch.no_grad():
        teacher=F.softmax((raw_teacher-raw_teacher.mean(1,keepdim=True))/raw_teacher.std(1,keepdim=True,unbiased=False).clamp_min(1e-12),dim=1)
    n,width,_=documents.shape;assert (n,width)==(1211,manifest['width'])
    if exact:
        from exact_corpus_partition import check,competitive_boundary,load_matrices,log_partition
        check()
        if boundary:
            matrices,positive_positions=load_matrices(competition_root,manifest,rows)
        else:
            matrices=load_matrices(competition_root,manifest)
        domains=[r['domain'] for r in rows]
        with torch.no_grad():
            selected=list(range(0,len(rows),53))
            q=F.normalize(queries[selected],dim=1)
            torch.testing.assert_close(log_partition(q,selected,domains,matrices),torch.stack([
                torch.logsumexp((matrices[domains[i]]@q[j])*20,dim=0)
                for j,i in enumerate(selected)
            ]),rtol=1e-5,atol=1e-4)
        print('Exact normalizers and gradients verified',flush=True)
    positives=torch.zeros((n,width));mask=torch.arange(width).view(1,-1)<torch.tensor([len(r['group']) for r in rows]).view(-1,1)
    for i,r in enumerate(rows):positives[i,:len(r['group'])]=torch.tensor(r['gold'],dtype=torch.float)
    target=(positives/positives.sum(1,keepdim=True).clamp_min(1)).cuda();mask=mask.cuda()
    folder='trained-boundary' if boundary else 'trained-exact' if exact else 'trained-stratified' if stratified else (
        'trained-lodo' if leave_domain_out else ('trained-competition' if sampler is not None else 'trained'))
    if boundary_replication_seed is not None:
        folder=f'trained-boundary-seed{seed}'
    output=work/folder;output.mkdir(exist_ok=True)
    preparation=perf_counter()-cpu_start
    split_key='domain' if leave_domain_out else 'fold'
    for fold in (DOMAINS if leave_domain_out else range(3)):
        fit=[i for i,r in enumerate(rows) if r[split_key]!=fold and r['n_positive']]
        held=[i for i,r in enumerate(rows) if r[split_key]==fold]
        assert {rows[i]['component'] for i in fit}.isdisjoint(rows[i]['component'] for i in held)
        sizes=Counter(rows[i]['domain'] for i in fit)
        weights=torch.tensor([len(fit)/(len(sizes)*sizes[r['domain']]) if r['domain'] in sizes else 0 for r in rows],device='cuda')
        reference_seconds=0.
        if 'query_fixed_boundary' in arms:
            tick=perf_counter()
            initial=torch.empty(len(rows),device='cuda')
            with torch.no_grad():
                for start in range(0,len(fit),16):
                    ids=fit[start:start+16]
                    initial[ids]=competitive_boundary(F.normalize(queries[ids],dim=1),ids,domains,matrices,positive_positions)
            torch.cuda.synchronize()
            reference_seconds=perf_counter()-tick
        for arm in arms:
            torch.manual_seed(seed)
            model=Retriever(arm).cuda()
            assert sum(p.numel() for p in model.parameters())==262144
            optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
            rng=np.random.default_rng(seed);orders=[];losses=[];calls=0;tick=perf_counter()
            draw_hash=hashlib.sha256()
            noise_ess=noise_mass=0.
            exact_pairs=0
            stratum_ess=np.zeros(2)
            torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
            for epoch in range(8):
                order=rng.permutation(fit);orders.append(digest(order.tolist()));epoch_loss=0.
                for start in range(0,len(fit),16):
                    selected=order[start:start+16]
                    ix=torch.as_tensor(selected,device='cuda')
                    q=model.query(queries[ix]);d=model.documents(documents[ix])
                    logits=20*torch.einsum('bi,bji->bj',q,d)
                    local=logits.masked_fill(~mask[ix],-1e4)
                    if boundary:
                        if arm=='query_dynamic_boundary':
                            cutoff=competitive_boundary(q,selected,domains,matrices,positive_positions)
                            exact_pairs+=sum(len(matrices[domains[i]]) for i in selected)
                        else:
                            cutoff=initial[ix]
                        supervised=(F.softplus(cutoff[:,None]-logits)*target[ix]).sum(1)
                    elif exact:
                        normalizer=log_partition(q,selected,domains,matrices)
                        supervised=normalizer-(target[ix]*logits).sum(1)
                        exact_pairs+=sum(len(matrices[domains[i]]) for i in selected)
                    elif sampler is None or arm=='query_taught':
                        supervised=-(F.log_softmax(local,dim=1)*target[ix]).sum(1)
                    else:
                        samples,pop=sampler.sample(selected,epoch,draw_hash)
                        additional=model.documents(torch.from_numpy(samples).to(q.device))
                        noise=20*torch.einsum('bi,bji->bj',q,additional)
                        if arm.endswith('_weighted'):
                            log_weights=np.repeat(pop,sampler.per_stratum,axis=1) if stratified else np.log(pop/sampler.size)[:,None]
                            noise=noise+torch.as_tensor(log_weights,device=q.device,dtype=q.dtype)
                        normalizer=torch.logaddexp(local.logsumexp(1),noise.logsumexp(1))
                        supervised=normalizer-(target[ix]*logits).sum(1)
                        with torch.no_grad():
                            noise_ess+=(1/noise.softmax(1).square().sum(1)).sum().item()
                            noise_mass+=(noise.logsumexp(1)-normalizer).exp().sum().item()
                            if stratified:
                                stratum_ess+=(1/noise.reshape(len(selected),2,sampler.per_stratum).softmax(2)
                                              .square().sum(2)).sum(0).cpu().numpy()
                    if arm.endswith('taught') or sampler is not None or exact:
                        distilled=-(F.log_softmax(logits[:,:100],dim=1)*teacher[ix]).sum(1)
                        per_query=.5*(supervised+distilled)
                    else:per_query=supervised
                    loss=(per_query*weights[ix]).mean()
                    optimizer.zero_grad(set_to_none=True);loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                    optimizer.step();epoch_loss+=loss.item()*len(selected);calls+=1
                losses.append(epoch_loss/len(fit))
            torch.cuda.synchronize();seconds=perf_counter()-tick
            tag=f'fold{fold}-{arm}';path=output/(tag+'.npz')
            np.savez(path,**{k:v.detach().cpu().numpy() for k,v in model.state_dict().items()})
            result=dict(arm=arm,fold=fold,train_queries=len(fit),held_queries=len(held),fit_domain_counts=dict(sizes),
                        epoch_order_hashes=orders,fit_keys_sha256=digest([(rows[i]['domain'],rows[i]['qid']) for i in fit]),
                        num_parameters=262144,epochs=8,updates=calls,epoch_losses=losses,seconds=seconds,
                        model_sha256=file_sha(path),inputs=manifest['row_sha256'],teacher=manifest['teacher_weight_sha256'],
                        gpu=torch.cuda.get_device_name(),torch_version=torch.__version__,seed=seed,
                        peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
                        shared_preparation_seconds=preparation)
            if sampler is not None and arm!='query_taught':
                result.update(competition_draws_sha256=draw_hash.hexdigest(),sampled_documents_per_query=sampler.size,
                              mean_effective_sample_size=noise_ess/(8*len(fit)),mean_softmax_mass_outside=noise_mass/(8*len(fit)))
                if stratified:
                    result.update(strata_sha256=sampler.strata_sha256,
                                  mean_effective_sample_size_by_stratum=(stratum_ess/(8*len(fit))).tolist())
            if exact:
                result.update(exact_query_document_products=exact_pairs,embedding_sha256={
                    d:identity['vector_sha256'] for d,identity in manifest['corpus'].items() if d!=fold})
            if boundary:
                result.update(competitor_cutoff=100,frozen_boundary_seconds=reference_seconds,
                              frozen_boundary_products=(sum(len(matrices[domains[i]]) for i in fit)
                                                        if 'query_fixed_boundary' in arms else 0))
            (output/(tag+'.json')).write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
            print(tag,'training finished',round(seconds,2),'s',flush=True)
            del model,optimizer
    print('All',len(arms)*(len(DOMAINS) if leave_domain_out else 3),'fits completed',flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('--work',type=Path,required=True)
    cli.add_argument('--competition-root',type=Path)
    cli.add_argument('--leave-domain-out',action='store_true')
    cli.add_argument('--stratified',action='store_true')
    cli.add_argument('--exact',action='store_true')
    cli.add_argument('--competitive-boundary',action='store_true')
    cli.add_argument('--boundary-replication-seed',type=int)
    args=cli.parse_args();main(args.work,args.competition_root,args.leave_domain_out,args.stratified,
                              args.exact or args.competitive_boundary,args.competitive_boundary,args.boundary_replication_seed)
