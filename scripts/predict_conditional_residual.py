"""Freeze and then independently grade conditional auxiliary-query candidate pools."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits
from conditional_residual_retrieval import ARMS,DOMAINS,HELD,file_sha,load,save,network,top_stable
from score_query_fusion_ce import digest
from test_two_probe_recall import build_probes


def complete_pool(base,orders):
    additions=(doc for values in zip(*orders,strict=True) for doc in values)
    out=list(dict.fromkeys([*base[:80],*additions]))[:100]
    assert len(out)==len(set(out))==100 and out[:80]==base[:80]
    return out


def predict(root,work,out):
    import torch
    torch.set_num_threads(2)
    start=perf_counter()
    packet=load(work/'prepared.json.gz')
    assert digest(packet['rows'])==packet['sha256']
    training=load(work/'training.json.gz')
    assert training['source_sha256']==packet['sha256']
    for name in ('queries','contexts'):
        assert file_sha(work/(name+'.npy'))==packet[name+'_sha256']
    queries=np.load(work/'queries.npy')
    contexts=np.load(work/'contexts.npy',mmap_mode='r')
    selected=[i for i,r in enumerate(packet['rows']) if r['cohort'] in ('242','191')]
    assert len(selected)==433
    given=[packet['rows'][i] for i in selected]
    baseq=queries[selected]
    donors=np.arange(len(selected))
    groups=defaultdict(list)
    for i,r in enumerate(given):
        groups[r['domain'],r['cohort']].append(i)
    for indices in groups.values():
        order=sorted(indices,key=lambda i:digest(given[i]['qid']))
        for j,i in enumerate(order):
            donors[i]=order[(j+1)%len(order)]
    vectors={}
    models={}
    network_seconds=0.
    forwards=0
    for arm in ARMS:
        variants=(arm,arm+'_donor') if arm.startswith('context') else (arm,)
        for variant in variants:
            values=np.empty((433,1024),dtype=np.float32)
            for fold in (0,1):
                path=work/(arm+'-'+str(fold)+'.pt')
                loaded=torch.load(path,map_location='cpu',weights_only=True)
                meta=loaded['metadata']
                assert meta['source_sha256']==packet['sha256'] and meta['prepared_sha256']==file_sha(work/'prepared.json.gz')
                assert set(meta['excluded_domains'])==set(HELD[fold])
                assert not set(meta['training_domains'])&set(HELD[fold])
                recorded=[r for r in training['fits'] if r['arm']==arm and r['fold']==str(fold)]
                assert len(recorded)==1 and file_sha(path)==recorded[0]['checkpoint_sha256']
                models[arm+'-'+str(fold)]=recorded[0]
                net=network().eval()
                net.load_state_dict(loaded['state'],strict=True)
                ix=[i for i,r in enumerate(given) if r['domain'] in HELD[fold]]
                begun=perf_counter()
                with torch.inference_mode():
                    for first in range(0,len(ix),16):
                        batch=np.array(ix[first:first+16])
                        context_positions=np.array(selected)[donors[batch] if variant.endswith('_donor') else batch]
                        q=torch.from_numpy(baseq[batch])
                        c=torch.from_numpy(np.array(contexts[context_positions]))
                        values[batch]=net(q,c,arm.startswith('context')).numpy()
                        forwards+=1
                network_seconds+=perf_counter()-begun
            assert np.isfinite(values).all() and np.allclose(np.linalg.norm(values,axis=1),1,atol=1e-4)
            vectors[variant]=values
    for name,which in (('one_centroid',2),('probe_positive',0),('probe_negative',1)):
        vectors[name]=np.array([build_probes(r,q,contexts[selected[i],:5])[which]
                               for i,(r,q) in enumerate(zip(given,baseq,strict=True))],dtype=np.float32)
    rows=[{k:r[k] for k in ('qid','domain','cohort')}|dict(pools={'original':r['docs']},
          auxiliary_cosines={name:float(np.dot(baseq[i],v[i])/np.linalg.norm(v[i])) for name,v in vectors.items()},
          context_donor_qid=given[donors[i]]['qid']) for i,r in enumerate(given)]
    profiles={}
    for domain in DOMAINS:
        ix=[i for i,r in enumerate(given) if r['domain']==domain]
        begun=perf_counter()
        with (root/'data/track1_tempo'/domain/'documents.jsonl').open(encoding='utf8') as stream:
            ids=[json.loads(line)['id'] for line in stream]
        declared=packet['document_provenance'][domain]
        assert digest(ids)==declared['ordered_ids_sha256']
        path=root/'emb'/f'doc_emb_mxbai_{len(ids)}.npy'
        assert file_sha(path)==declared['embedding_sha256']
        corpus=np.load(path,mmap_mode='r')
        response={}
        scan=perf_counter()
        for name,values in vectors.items():
            scores=values[ix]@corpus.T
            response[name]=[top_stable(row,100) for row in scores]
            del scores
        elapsed=perf_counter()-scan
        for j,i in enumerate(ix):
            for name in vectors:
                if name.startswith('probe_'):
                    continue
                found=[ids[p] for p in response[name][j]]
                rows[i]['pools'][name]=complete_pool(given[i]['docs'],[found])
            found=[[ids[p] for p in response[name][j]] for name in ('probe_positive','probe_negative')]
            rows[i]['pools']['two_probe']=complete_pool(given[i]['docs'],found)
        profiles[domain]=dict(questions=len(ix),documents=len(ids),additional_vector_scans=len(vectors),
                              scan_seconds=elapsed,total_seconds=perf_counter()-begun)
        print('Conditional full-index prediction',domain,len(ix),flush=True)
        del corpus
    save(out,dict(rows=rows,sha256=digest(rows),prepared_sha256=file_sha(work/'prepared.json.gz'),
                  source_sha256=packet['sha256'],models=models,network_seconds=network_seconds,
                  network_forward_batches=forwards,profiles=profiles,seconds=perf_counter()-start,
                  gpu_model_calls=0,prompt_tokens=0,generated_tokens=0,
                  budget='100 documents; original top 80 retained; one additional vector except the two-probe control'))
    print('Frozen conditional predictions',digest(rows),flush=True)


def grade(root,path,out):
    from check_head_release import label_bank
    from ir_metrics import ndcg_at_k
    from test_support_anchors import bootstrap
    p=load(path)
    assert digest(p['rows'])==p['sha256']
    gold=label_bank(p['rows'],root/'data/track1_tempo',None,'reteco')
    groups=defaultdict(lambda:defaultdict(list))
    for r in p['rows']:
        d,q,c=r['domain'],r['qid'],r['cohort']
        relevant=gold[d,q]
        assert relevant
        metrics={}
        for name,pool in r['pools'].items():
            hit=set(pool)&relevant
            metrics[name+'/recall100']=len(hit)/len(relevant)
            metrics[name+'/oracle']=ndcg_at_k(sorted(hit),relevant,10)
            metrics[name+'/all']=int(relevant<=set(pool))
        for control in ('original','query_residual','context_all','one_centroid','two_probe','context_residual_donor'):
            metrics['context_residual_minus_'+control]=metrics['context_residual/recall100']-metrics[control+'/recall100']
        for arm in r['pools']:
            if arm!='original':
                metrics[arm+'_minus_original']=metrics[arm+'/recall100']-metrics['original/recall100']
        for name,value in metrics.items():
            groups[c][name].append((d,q,value))
    panels={c:{k:bootstrap(v) for k,v in g.items()} for c,g in groups.items()}
    core=('original','query_residual','context_all')
    passed=all(m['context_residual_minus_'+k]['point']>0 for m in panels.values() for k in core)
    passed=passed and max(m['context_residual_minus_original']['point'] for m in panels.values())>=.02
    save(out,dict(prediction_sha256=p['sha256'],panels=panels,eligible_for_ce=passed))
    for c,m in panels.items():
        print(c,{k:round(v['point'],6) for k,v in m.items() if k.endswith('/recall100')})
    print('Registered CE advancement gate',passed)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('predict','grade'))
    cli.add_argument('--root',type=Path,default=Path('D:/RETECO'))
    cli.add_argument('--work',type=Path,required=True)
    cli.add_argument('--predictions',type=Path,required=True)
    cli.add_argument('--output',type=Path)
    args=cli.parse_args()
    with threadpool_limits(limits=2):
        if args.stage=='predict':
            predict(args.root,args.work,args.predictions)
        elif args.output is None:
            cli.error('--output is required for grading')
        else:
            grade(args.root,args.predictions,args.output)
