"""Fixed-index auxiliary retrieval trained on marginal evidence utility."""
import argparse
from collections import Counter,defaultdict
import gzip
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits
from score_query_fusion_ce import digest


DOMAINS=('bitcoin','cardano','economics','genealogy','history','hsm','iota','law',
         'monero','politics','quant','travel','workplace')
HELD=(DOMAINS[::2],DOMAINS[1::2])
ARMS=('query_all','query_residual','context_all','context_residual')


def load(path):
    with gzip.open(path,'rt',encoding='utf8') as f:
        return json.load(f)


def save(path,obj):
    temp=path.with_name(path.name+'.tmp')
    with gzip.open(temp,'wt',encoding='utf8') as f:
        json.dump(obj,f,ensure_ascii=False,allow_nan=False)
    temp.replace(path)


def file_sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def top_stable(scores,k):
    """Exact top-k with file-order tie breaking, without full-corpus sorting."""
    candidates=np.argpartition(-scores,k-1)[:k]
    threshold=scores[candidates].min()
    greater=np.flatnonzero(scores>threshold)
    tied=np.flatnonzero(scores==threshold)[:k-len(greater)]
    chosen=np.concatenate((greater,tied))
    return chosen[np.lexsort((chosen,-scores[chosen]))]


def prepare(root,work):
    work.mkdir(parents=True,exist_ok=True)
    if (work/'prepared.json.gz').exists():
        raise ValueError('A complete preparation already exists; preserve its frozen inputs')
    start=perf_counter()
    original=root/'experiments/step-query-adapter-20261130'
    source=original/'prepared-v2'
    metadata=load(source/'prepared.json.gz')
    summary=json.loads((original/'server-results/summary.json').read_text(encoding='utf8'))
    assert metadata['fit_sha256']==summary['fit_sha256']==digest(metadata['fit_rows'])
    assert metadata['query_sha256']==summary['query_sha256']==digest(metadata['queries'])
    assert file_sha(source/'fitting-vectors.npz')==metadata['vectors_sha256']
    allq=np.load(original/'server-results/vectors-frozen.npy')
    assert len(allq)==len(metadata['queries'])==len(summary['queries'])
    assert all((a['dataset'],a['domain'],a['qid'])==(b['dataset'],b['domain'],b['qid'])
               for a,b in zip(metadata['queries'],summary['queries'],strict=True))
    selected=[i for i,r in enumerate(metadata['queries']) if r['dataset']=='reteco']
    given=[metadata['queries'][i] for i in selected]
    queries=np.asarray(allq[selected],dtype=np.float32)
    assert queries.shape==(883,1024) and np.isfinite(queries).all()
    assert np.allclose(np.linalg.norm(queries,axis=1),1,atol=1e-4)
    np.save(work/'queries.npy',queries)
    contexts=np.lib.format.open_memmap(work/'contexts.npy',mode='w+',dtype='float32',shape=(883,80,1024))
    packets=[None]*883
    provenance={}
    scan_seconds={}
    for domain in DOMAINS:
        group=[i for i,r in enumerate(given) if r['domain']==domain]
        directory=root/'data/track1_tempo'/domain
        ids=[]
        with (directory/'documents.jsonl').open(encoding='utf8') as stream:
            for line in stream:
                ids.append(json.loads(line)['id'])
        declared=metadata['document_cache_provenance'][domain]
        assert digest(ids)==declared['ordered_ids_sha256']
        path=root/'emb'/f'doc_emb_mxbai_{len(ids)}.npy'
        identity=file_sha(path)
        expected=declared['embedding_fingerprint']
        if 'legacy_cache_sha256' not in expected:
            raise ValueError('Explicitly validate the newer document fingerprint format before proceeding')
        assert identity==expected['legacy_cache_sha256']
        matrix=np.load(path,mmap_mode='r')
        assert matrix.shape==(len(ids),1024)
        begun=perf_counter()
        scores=queries[group]@matrix.T
        for i,values in zip(group,scores,strict=True):
            order=top_stable(values,100)
            contexts[i]=matrix[order[:80]]
            row=given[i]
            packets[i]=dict(dataset='reteco',qid=row['qid'],domain=domain,cohort=str(row['size']),
                            docs=[ids[j] for j in order],dense=values[order].astype(float).tolist())
        scan_seconds[domain]=perf_counter()-begun
        provenance[domain]=dict(documents=len(ids),ordered_ids_sha256=digest(ids),embedding_sha256=identity)
        print('Conditional retrieval prepared',domain,len(group),flush=True)
        del scores,matrix
    contexts.flush()
    lookup={(r['domain'],r['qid']):i for i,r in enumerate(packets)}
    fit_indices=[lookup[r['domain'],r['qid']] for r in metadata['fit_rows']]
    with np.load(source/'fitting-vectors.npz',allow_pickle=False) as arrays:
        positives=arrays['positives']
        residual=positives.copy()
        for i,(row,position) in enumerate(zip(metadata['fit_rows'],fit_indices,strict=True)):
            protected=set(packets[position]['docs'][:80])
            residual[i]&=np.array([d not in protected for d in row['candidate_ids']])
    np.save(work/'residual-mask.npy',residual)
    packet=dict(rows=packets,sha256=digest(packets),fit_rows=metadata['fit_rows'],fit_indices=fit_indices,
                source_fit_sha256=metadata['fit_sha256'],source_query_sha256=metadata['query_sha256'],
                fitting_vectors=str(source/'fitting-vectors.npz'),fitting_vectors_sha256=metadata['vectors_sha256'],
                frozen_query_source_sha256=file_sha(original/'server-results/vectors-frozen.npy'),
                queries_sha256=file_sha(work/'queries.npy'),contexts_sha256=file_sha(work/'contexts.npy'),
                residual_mask_sha256=file_sha(work/'residual-mask.npy'),document_provenance=provenance,
                seconds=perf_counter()-start,search_seconds=scan_seconds,
                fitting_queries_with_residual=int(residual.any(1).sum()),fitting_residual_positives=int(residual.sum()),
                labels_accessed='Only the prior 450 fitting-query candidate masks; no held-panel qrels read')
    save(work/'prepared.json.gz',packet)
    print('Conditional preparation complete',packet['sha256'],packet['fitting_queries_with_residual'],flush=True)


def network():
    import torch
    from torch import nn

    class Residual(nn.Module):
        def __init__(self):
            super().__init__()
            self.key=nn.Linear(1024,32,bias=False)
            self.query=nn.Linear(1024,32,bias=False)
            self.down=nn.Linear(4096,32)
            self.up=nn.Linear(32,1024,bias=False)
            nn.init.zeros_(self.up.weight)

        def forward(self,q,context,use_context):
            observed=context if use_context else q[:,None,:].expand(-1,80,-1)
            weights=(self.key(observed*32)*self.query(q*32)[:,None,:]).sum(-1)/(32**.5)
            centroid=(weights.softmax(-1)[:,:,None]*observed).sum(1)
            features=torch.cat((q,centroid,q-centroid,q*centroid*32),dim=-1)*32
            proposed=q+self.up(torch.nn.functional.gelu(self.down(features)))
            return torch.nn.functional.normalize(proposed,dim=-1)
    return Residual()


def train(work):
    import torch
    torch.set_num_threads(2)
    packet=load(work/'prepared.json.gz')
    assert digest(packet['rows'])==packet['sha256']
    for name in ('queries','contexts','residual-mask'):
        field=name.replace('-','_')+'_sha256'
        assert file_sha(work/(name+'.npy'))==packet[field]
    assert file_sha(Path(packet['fitting_vectors']))==packet['fitting_vectors_sha256']
    queries=np.load(work/'queries.npy')
    contexts=np.load(work/'contexts.npy',mmap_mode='r')
    with np.load(packet['fitting_vectors'],allow_pickle=False) as source:
        docs=source['vectors']
        positives=source['positives']
    residual=np.load(work/'residual-mask.npy')
    prepared_sha256=file_sha(work/'prepared.json.gz')
    code_sha256=file_sha(Path(__file__))
    recipe=dict(version=1,width=32,epochs=16,batch=16,learning_rate=.001,weight_decay=.01,
                optimizer='AdamW',temperature_inverse=20,kl_coefficient=1,seed=431)
    fits=[]
    for arm in ARMS:
        for fold in ('0','1','transfer'):
            destination=work/(arm+'-'+fold+'.pt')
            held=HELD[int(fold)] if fold!='transfer' else ()
            ix=[i for i,r in enumerate(packet['fit_rows']) if r['domain'] not in held]
            domains=Counter(packet['fit_rows'][i]['domain'] for i in ix)
            assert not set(domains)&set(held)
            if destination.exists():
                old=torch.load(destination,map_location='cpu',weights_only=False)['metadata']
                assert old['prepared_sha256']==prepared_sha256 and old['recipe']==recipe
                assert old['arm']==arm and old['fold']==fold and old['training_indices']==ix
                assert old['code_sha256']==code_sha256
                old=old|dict(checkpoint_sha256=file_sha(destination))
                fits.append(old)
                print('Verified existing conditional fit',arm,fold,flush=True)
                continue
            torch.manual_seed(431)
            rng=np.random.default_rng(431)
            net=network()
            optimizer=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.01)
            targets=residual if arm.endswith('residual') else positives
            begun=perf_counter()
            updates=0
            losses=[]
            for epoch in range(16):
                order=rng.permutation(ix)
                epoch_loss=[]
                for first in range(0,len(order),16):
                    batch=order[first:first+16]
                    positions=np.array(packet['fit_indices'])[batch]
                    q=torch.from_numpy(queries[positions])
                    c=torch.from_numpy(np.array(contexts[positions]))
                    vectors=torch.from_numpy(docs[batch])
                    mask=torch.from_numpy(targets[batch])
                    optimizer.zero_grad(set_to_none=True)
                    proposed=net(q,c,arm.startswith('context'))
                    logits=20*torch.bmm(vectors,proposed[:,:,None]).squeeze(-1)
                    reference=20*torch.bmm(vectors,q[:,:,None]).squeeze(-1)
                    logp=logits.log_softmax(-1)
                    ref=reference.log_softmax(-1)
                    kl=(ref.exp()*(ref-logp)).sum(-1)
                    supervised=-(logp*mask).sum(-1)/mask.sum(-1).clamp_min(1)
                    weights=torch.tensor([len(ix)/len(domains)/domains[packet['fit_rows'][int(i)]['domain']] for i in batch])
                    loss=((supervised+kl)*weights).mean()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
                    optimizer.step()
                    epoch_loss.append(float(loss.detach()))
                    updates+=1
                losses.append(float(np.mean(epoch_loss)))
            record=dict(arm=arm,fold=fold,seed=431,epochs=16,updates=updates,seconds=perf_counter()-begun,
                        training_indices=ix,training_domains=dict(domains),excluded_domains=list(held),
                        training_qids=[packet['fit_rows'][i]['qid'] for i in ix],
                        source_sha256=packet['sha256'],parameter_count=sum(p.numel() for p in net.parameters()),
                        epoch_losses=losses,device='cpu',gpu_model_calls=0,prepared_sha256=prepared_sha256,
                        recipe=recipe,code_sha256=code_sha256)
            torch.save(dict(state=net.state_dict(),metadata=record),destination)
            record['checkpoint_sha256']=file_sha(destination)
            fits.append(record)
            save(work/'training-progress.json.gz',dict(fits=fits))
            print('Conditional fit',arm,fold,'seconds',round(record['seconds'],2),'final loss',round(losses[-1],4),flush=True)
    save(work/'training.json.gz',dict(fits=fits,source_sha256=packet['sha256']))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('prepare','train'))
    cli.add_argument('--root',type=Path,default=Path('D:/RETECO'))
    cli.add_argument('--work',type=Path,required=True)
    args=cli.parse_args()
    with threadpool_limits(limits=2):
        if args.stage=='prepare':
            prepare(args.root,args.work)
        else:
            train(args.work)
