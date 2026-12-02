"""Training-only anchor-logit preserving reflections and exact full-index replay."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits
from conditional_residual_retrieval import DOMAINS,file_sha,load,save,network,top_stable
from score_query_fusion_ce import digest


def reserve(root,work,out):
    source=root/'experiments/conditional-residual-retrieval-20261202'
    prepared=load(source/'prepared.json.gz')
    chosen=[]
    for d in DOMAINS:
        available=[(i,r) for i,r in enumerate(prepared['fit_rows']) if r['domain']==d]
        available.sort(key=lambda x:digest('candidate-observability-20261202/'+d+'/'+x[1]['qid']))
        assert len(available)>=4
        chosen.extend(dict(domain=d,qid=r['qid'],fit_index=i,query_index=prepared['fit_indices'][i]) for i,r in available[:4])
    assert len(chosen)==52
    work.mkdir(parents=True,exist_ok=True)
    if (work/'reservation.json.gz').exists():
        raise ValueError('Preserve the existing reservation')
    packet=dict(rows=chosen,sha256=digest(chosen),prepared_sha256=file_sha(source/'prepared.json.gz'),
                model_sha256=file_sha(source/'context_residual-transfer.pt'),
                role='Fitting-only mechanism experiment; all selected queries are among the 450 fitting queries')
    save(work/'reservation.json.gz',packet)
    save(out,packet)
    print('Reserved observability training queries',len(chosen),packet['sha256'],flush=True)


def logp(values):
    shifted=values-values.max()
    return shifted-np.log(np.exp(shifted).sum())


def reflect(anchors,q,learned):
    anchors=np.asarray(anchors,dtype=np.float64)
    q=np.asarray(q,dtype=np.float64)
    _,singular,basis=np.linalg.svd(anchors,full_matrices=False)
    basis=basis[singular>singular[0]*1e-9]
    projection=basis.T@(basis@q)
    null=q-projection
    reflected=(projection-null).astype(np.float32)
    before=20*(anchors@q)
    after=20*(anchors@reflected.astype(float))
    a,b=logp(before),logp(after)
    delta=np.asarray(learned,dtype=np.float64)-q
    unidentified=delta-basis.T@(basis@delta)
    actual=logp(20*(anchors@np.asarray(learned,dtype=np.float64)))
    details=dict(rank=len(basis),max_anchor_logit_error=float(np.abs(before-after).max()),
                 local_kl=float((np.exp(a)*(a-b)).sum()),
                 norm_error=float(abs(np.linalg.norm(q)-np.linalg.norm(reflected.astype(float)))),
                 reflection_cosine=float(np.dot(q,reflected)/np.linalg.norm(q)/np.linalg.norm(reflected)),
                 frozen_null_energy=float(np.dot(null,null)/np.dot(q,q)),
                 learned_delta_null_fraction=float(np.dot(unidentified,unidentified)/max(1e-20,np.dot(delta,delta))),
                 actual_learned_local_kl=float((np.exp(a)*(a-actual)).sum()),
                 maximum_singular_value=float(singular[0]),relative_svd_threshold=1e-9)
    assert details['max_anchor_logit_error']<1e-5 and abs(details['local_kl'])<1e-8
    return reflected,details


def predict(root,work,out):
    import torch
    torch.set_num_threads(2)
    start=perf_counter()
    source=root/'experiments/conditional-residual-retrieval-20261202'
    reservation=load(work/'reservation.json.gz')
    assert digest(reservation['rows'])==reservation['sha256']
    prepared=load(source/'prepared.json.gz')
    assert file_sha(source/'prepared.json.gz')==reservation['prepared_sha256']
    assert file_sha(source/'context_residual-transfer.pt')==reservation['model_sha256']
    assert file_sha(source/'queries.npy')==prepared['queries_sha256']
    assert file_sha(source/'contexts.npy')==prepared['contexts_sha256']
    assert file_sha(Path(prepared['fitting_vectors']))==prepared['fitting_vectors_sha256']
    qbank=np.load(source/'queries.npy')
    context=np.load(source/'contexts.npy',mmap_mode='r')
    with np.load(prepared['fitting_vectors'],allow_pickle=False) as arrays:
        fitting=arrays['vectors']
    indices=[r['query_index'] for r in reservation['rows']]
    original=np.asarray(qbank[indices],dtype=np.float32)
    loaded=torch.load(source/'context_residual-transfer.pt',map_location='cpu',weights_only=True)
    assert loaded['metadata']['source_sha256']==prepared['sha256']
    assert loaded['metadata']['prepared_sha256']==reservation['prepared_sha256']
    assert set(r['fit_index'] for r in reservation['rows'])<=set(loaded['metadata']['training_indices'])
    net=network().eval()
    net.load_state_dict(loaded['state'],strict=True)
    with torch.inference_mode():
        learned=net(torch.from_numpy(original),torch.from_numpy(np.array(context[indices])),True).numpy()
    vectors={k:np.empty_like(original) for k in ('original','learned','fitting_reflection','retrieved_reflection')}
    vectors['original'][:]=original
    vectors['learned'][:]=learned
    result=[dict(r,cohort='fit52',ranks={},diagnostics={}) for r in reservation['rows']]
    profiles={}
    for domain in DOMAINS:
        begun=perf_counter()
        rows=[i for i,r in enumerate(result) if r['domain']==domain]
        with (root/'data/track1_tempo'/domain/'documents.jsonl').open(encoding='utf8') as stream:
            ids=[json.loads(line)['id'] for line in stream]
        declared=prepared['document_provenance'][domain]
        assert digest(ids)==declared['ordered_ids_sha256']
        path=root/'emb'/f'doc_emb_mxbai_{len(ids)}.npy'
        assert file_sha(path)==declared['embedding_sha256']
        corpus=np.load(path,mmap_mode='r')
        lookup={d:i for i,d in enumerate(ids)}
        for i in rows:
            r=result[i]
            base=prepared['rows'][r['query_index']]
            assert base['cohort']=='450' and base['qid']==r['qid'] and base['domain']==domain
            for variant,anchors in (('fitting_reflection',fitting[r['fit_index']]),
                                    ('retrieved_reflection',corpus[[lookup[d] for d in base['docs']]])):
                reflected,details=reflect(anchors,original[i],learned[i])
                vectors[variant][i]=reflected
                r['diagnostics'][variant]=details
        scan=perf_counter()
        for name,query in vectors.items():
            scores=query[rows]@corpus.T
            for i,values in zip(rows,scores,strict=True):
                result[i]['ranks'][name]=[ids[j] for j in top_stable(values,100)]
        for i in rows:
            base=prepared['rows'][result[i]['query_index']]['docs']
            result[i]['replay_overlap']=len(set(base)&set(result[i]['ranks']['original']))
        profiles[domain]=dict(n=len(rows),documents=len(ids),scan_seconds=perf_counter()-scan,
                              total_seconds=perf_counter()-begun)
        print('Observability full-index replay',domain,flush=True)
    np.savez(work/'query-vectors.npz',**vectors)
    save(out,dict(rows=result,sha256=digest(result),reservation_sha256=reservation['sha256'],
                  query_vectors_sha256=file_sha(work/'query-vectors.npz'),profiles=profiles,
                  seconds=perf_counter()-start,gpu_calls=0,prompt_tokens=0,generated_tokens=0,
                  scope='Fitting-only, constructed reflections; not a deployable or held-out performance claim'))


def grade(root,path,out):
    from check_head_release import label_bank
    from ir_metrics import ndcg_at_k
    from test_support_anchors import bootstrap
    p=load(path)
    assert digest(p['rows'])==p['sha256']
    gold=label_bank(p['rows'],root/'data/track1_tempo',None,'reteco')
    metrics=defaultdict(list)
    for r in p['rows']:
        d,q=r['domain'],r['qid']
        labels=gold[d,q]
        values={}
        for name,seq in r['ranks'].items():
            values[name+'/recall100']=len(set(seq)&labels)/len(labels)
            values[name+'/ndcg']=ndcg_at_k(seq,labels,10)
        for name in ('learned','fitting_reflection','retrieved_reflection'):
            values[name+'_minus_original']=values[name+'/recall100']-values['original/recall100']
        for name,value in values.items():metrics[name].append((d,q,value))
    scored={k:bootstrap(v) for k,v in metrics.items()}
    checks={}
    for variant in ('fitting_reflection','retrieved_reflection'):
        checks[variant]={key:float(max(abs(r['diagnostics'][variant][key]) for r in p['rows']))
                         for key in ('max_anchor_logit_error','local_kl','norm_error')}
    save(out,dict(prediction_sha256=p['sha256'],metrics=scored,preservation_checks=checks,
                  noteworthy_gap=abs(scored['fitting_reflection_minus_original']['point'])>=.05,
                  scope=p['scope']))
    print({k:round(v['point'],6) for k,v in scored.items() if k.endswith('/recall100')},checks,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('reserve','predict','grade'))
    cli.add_argument('--root',type=Path,default=Path('D:/RETECO'))
    cli.add_argument('--work',type=Path,required=True)
    cli.add_argument('--predictions',type=Path)
    cli.add_argument('--output',type=Path)
    args=cli.parse_args()
    with threadpool_limits(limits=2):
        if args.stage=='reserve':reserve(args.root,args.work,args.output)
        elif args.stage=='predict':predict(args.root,args.work,args.predictions)
        else:grade(args.root,args.predictions,args.output)
