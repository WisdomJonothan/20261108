"""Frozen independent full retrieval and canonical BGE confirmation; never reads labels."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits
from conditional_residual_retrieval import file_sha,load,save,top_stable
from confirm_ordinary_nominations import launch
from frozen_probe_bge import predict
from score_query_fusion_ce import digest
from test_two_probe_recall import build_probes


def retrieve(root,work):
    lock=json.loads((work/'lock.json').read_text(encoding='utf8'))
    inputs=load(work/'queries.private.json.gz')
    assert digest(inputs['rows'])==inputs['query_sha256']==lock['query_sha256']
    encoder=work/'encoder'
    summary=json.loads((encoder/'summary.json').read_text(encoding='utf8'))
    assert summary['query_sha256']==lock['query_sha256']
    assert summary['checkpoint_sha256']['adapted']==lock['model_checkpoint_sha256']
    queries=np.load(encoder/'vectors-adapted.npy')
    assert len(queries)==len(inputs['rows'])
    assert all((a['dataset'],a['domain'],a['qid'])==(b['dataset'],b['domain'],b['qid'])
               for a,b in zip(inputs['rows'],summary['queries'],strict=True))
    for dataset in ('musique','multihop_news'):
        folder=work/dataset
        folder.mkdir(exist_ok=True)
        if (folder/'retrieval.json.gz').exists():
            previous=load(folder/'retrieval.json.gz')
            assert previous['confirmation_query_sha256']==lock['query_sha256']
            assert digest(previous['rows'])==previous['sha256']
            print('Verified existing confirmation pools',dataset,flush=True)
            continue
        begun=perf_counter()
        study=root/'experiments/query-data-coverage-20261130/confirmation'/dataset
        documents=study/'data/track1_tempo'/dataset/'documents.jsonl'
        assert file_sha(documents)==lock['datasets'][dataset]['fixed_corpus_sha256']
        with documents.open(encoding='utf8') as stream:
            ids=[json.loads(line)['id'] for line in stream]
        index={d:k for k,d in enumerate(ids)}
        embedding=study/'emb'/f'doc_emb_mxbai_{len(ids)}.npy'
        matrix=np.load(embedding,mmap_mode='r')
        positions=[i for i,r in enumerate(inputs['rows']) if r['dataset']==dataset]
        original=queries[positions]@matrix.T
        orders=[top_stable(v,100) for v in original]
        views=[]
        for i,order in zip(positions,orders,strict=True):
            views.extend(build_probes(inputs['rows'][i],queries[i].astype(float),matrix[order[:5]])[:3])
        tick=perf_counter()
        scores=np.asarray(views,dtype=np.float32)@matrix.T
        responses=np.array([top_stable(v,100) for v in scores]).reshape(len(positions),3,100)
        search_seconds=perf_counter()-tick
        rows=[]
        ce_inputs=[]
        for j,i in enumerate(positions):
            given=inputs['rows'][i]
            base=[ids[k] for k in orders[j]]
            pools={'original':base}
            for name,branches in (('two_probe',[0,1]),('one_centroid',[2])):
                extra=(ids[k] for k in responses[j,branches].T.flat)
                pools[name]=list(dict.fromkeys([*base[:80],*extra]))[:100]
                assert len(pools[name])==len(set(pools[name]))==100 and pools[name][:80]==base[:80]
            union=list(dict.fromkeys(d for name in ('original','one_centroid','two_probe') for d in pools[name]))
            dense=[float(original[j,index[d]]) for d in union]
            ce_inputs.append(dict(given,docs=union))
            rows.append(dict(qid=given['qid'],domain=given['domain'],cohort=dataset+str(len(positions)),
                             docs=union,pools=pools,dense=dense))
        qrows=[inputs['rows'][i] for i in positions]
        save(folder/'ce-inputs.private.json.gz',dict(rows=ce_inputs,input_sha256=digest(ce_inputs),query_sha256=digest(qrows)))
        save(folder/'retrieval.json.gz',dict(rows=rows,sha256=digest(rows),confirmation_query_sha256=lock['query_sha256'],
                    corpus_sha256=file_sha(documents),embedding_sha256=file_sha(embedding),
                    query_vector_sha256=file_sha(encoder/'vectors-adapted.npy'),
                    additional_search_seconds=search_seconds,total_seconds=perf_counter()-begun,
                    method='Original top80 plus20 from fixed two-probe or centroid; confirmation with no labels'))
        print('Fresh confirmation pools frozen',dataset,len(rows),flush=True)


def calibration_counterfactual(folder,path):
    packet=load(path)
    retrieval=load(folder/'retrieval.json.gz')
    ce=load(folder/'ce.private.json.gz')
    assert digest(packet['rows'])==packet['sha256']
    for r,g,b in zip(packet['rows'],retrieval['rows'],ce['rows'],strict=True):
        assert r['qid']==g['qid']==b['qid'] and g['docs']==b['docs']
        index={d:i for i,d in enumerate(g['docs'])}
        old=np.array([index[d] for d in g['pools']['original']])
        ref=np.array([index[d] for d in g['pools']['two_probe']])
        dense=np.array(g['dense'])
        logits=np.array([d['score'] for d in b['documents']])
        def z(values):
            spread=values[ref].std()
            return (values-values[ref].mean())/spread if spread>1e-12 else values*0
        values=z(dense)+z(logits)
        r['ranks']['two_probe/calibration_only']=[g['docs'][i] for i in old[np.argsort(-values[old],kind='stable')]]
    packet['sha256']=digest(packet['rows'])
    packet['mechanism_control']='Original candidates normalized on two-probe pool; uses the research union score bank'
    save(path,packet)


def run(root,work):
    lock=json.loads((work/'lock.json').read_text(encoding='utf8'))
    assert file_sha(root/'results/ce_ft/v2m3_pool8_e2/best/model.safetensors')==lock['canonical_ce_sha256']
    retrieve(root,work)
    stages=[]
    for dataset in ('musique','multihop_news'):
        folder=work/dataset
        begun=perf_counter()
        phase=folder/'scorer-phase.json'
        used_cache=(folder/'ce.private.json.gz').exists()
        if not used_cache:
            launch('score_query_fusion_ce.py','--inputs',folder/'ce-inputs.private.json.gz',
                   '--data-root',root/f'experiments/query-data-coverage-20261130/confirmation/{dataset}/data/track1_tempo',
                   '--model',root/'results/ce_ft/v2m3_pool8_e2/best','--output',folder/'ce.private.json.gz',
                   '--checkpoint',folder/'ce-progress.private.json.gz','--gpu-fraction','.55','--retain-window-scores')
            phase.write_text(json.dumps(dict(scorer_process_seconds=perf_counter()-begun,
                         scope='Complete synchronous scorer process invocation'),indent=2),encoding='utf8')
        score_phase=json.loads(phase.read_text(encoding='utf8'))['scorer_process_seconds'] if phase.exists() else None
        cache=load(folder/'ce.private.json.gz')
        assert cache['model_sha256']==lock['canonical_ce_sha256']
        destination=folder/'predictions.json.gz'
        predict(folder,destination)
        calibration_counterfactual(folder,destination)
        stages.append(dict(dataset=dataset,scorer_process_seconds=score_phase,prediction_sha256=load(destination)['sha256'],
                           cache_reused_this_invocation=used_cache,
                           scope='Observed synchronous scoring phase retained across resumes; None when an earlier complete cache lacks that clock'))
        save(work/'inference-stages.json.gz',dict(stages=stages,confirmation_query_sha256=lock['query_sha256']))
        print('Fresh complete rankings frozen, no labels read',dataset,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('retrieve','run'))
    cli.add_argument('--root',type=Path,required=True)
    cli.add_argument('--work',type=Path,required=True)
    a=cli.parse_args()
    with threadpool_limits(limits=2):
        if a.stage=='retrieve':retrieve(a.root,a.work)
        else:run(a.root,a.work)
