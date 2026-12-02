"""Canonical BGE fusion on fixed frozen-query feedback pools."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits
from conditional_residual_retrieval import load,save,file_sha
from score_query_fusion_ce import digest


ARMS=('original','one_centroid','two_probe')


def prepare(root,work,adapted=False):
    start=perf_counter()
    work.mkdir(parents=True,exist_ok=True)
    if (work/'retrieval.json.gz').exists():
        raise ValueError('Keep the existing frozen preparation')
    source=root/'experiments/conditional-residual-retrieval-20261202'
    pools=load(root/'github_repo/results/analysis/conditional_residual_native_rankings_20261202.json.gz')
    assert digest(pools['rows'])==pools['sha256']
    prepared=load(source/'prepared.json.gz')
    assert digest(prepared['rows'])==prepared['sha256']==pools['source_sha256']
    assert file_sha(source/'queries.npy')==prepared['queries_sha256']
    queries=np.load(source/'queries.npy')
    original={(r['domain'],r['qid']):(i,r) for i,r in enumerate(prepared['rows'])}
    query_identity=prepared['queries_sha256']
    query_metadata_identity=file_sha(source/'prepared.json.gz')
    if adapted:
        old=load(root/'github_repo/results/analysis/two_probe_pools_20261201.json.gz')
        assert digest(old['rows'])==old['sha256']
        normalized=[dict(qid=r['qid'],domain=r['domain'],cohort=str(r['size']),
                    pools={'original':r['pools']['base'],'one_centroid':r['pools']['one_centroid'],
                           'two_probe':r['pools']['disagreement']}) for r in old['rows']]
        pools=dict(rows=normalized,sha256=digest(normalized),source_sha256=old['sha256'])
        study=root/'experiments/query-data-coverage-20261130'
        qmeta=json.loads((study/'merged-vectors/summary.json').read_text(encoding='utf8'))['queries']
        qindex={(r['domain'],r['qid']):i for i,r in enumerate(qmeta) if r['dataset']=='reteco'}
        qfile=study/'seed431/vectors-large_e8.npy'
        queries=np.load(qfile)
        assert len(queries)==len(qmeta)
        original={(r['domain'],r['qid']):(qindex[r['domain'],r['qid']],dict(docs=r['pools']['original'],dense=None))
                  for r in normalized}
        query_identity=file_sha(qfile)
        query_metadata_identity=file_sha(study/'merged-vectors/summary.json')
    reference=root/'experiments/native-entity-expansion-20261202'
    canonical=load(reference/'ce-inputs.private.json.gz')
    assert digest(canonical['rows'])==canonical['input_sha256']
    lookup={(r['domain'],r['qid']):r for r in pools['rows']}
    assert set(lookup)=={(r['domain'],r['qid']) for r in canonical['rows']}
    inputs=[]
    retrieval=[]
    for domain in sorted({r['domain'] for r in canonical['rows']}):
        with (root/'data/track1_tempo'/domain/'documents.jsonl').open(encoding='utf8') as stream:
            ids=[json.loads(line)['id'] for line in stream]
        declared=prepared['document_provenance'][domain]
        assert digest(ids)==declared['ordered_ids_sha256']
        embedding=root/'emb'/f'doc_emb_mxbai_{len(ids)}.npy'
        assert file_sha(embedding)==declared['embedding_sha256']
        vectors=np.load(embedding,mmap_mode='r')
        positions={d:i for i,d in enumerate(ids)}
        for row in canonical['rows']:
            if row['domain']!=domain:
                continue
            r=lookup[domain,row['qid']]
            qix,base=original[domain,row['qid']]
            assert r['pools']['original']==base['docs']
            selected={a:r['pools'][a] for a in ARMS}
            docs=list(dict.fromkeys(d for a in ARMS for d in selected[a]))
            dense=(np.asarray(vectors[[positions[d] for d in docs]],dtype=np.float32)@queries[qix]).astype(float)
            exact=dict(zip(base['docs'],base['dense'],strict=True)) if base['dense'] is not None else {}
            dense=[exact.get(d,float(score)) for d,score in zip(docs,dense,strict=True)]
            inputs.append(dict(row,docs=docs))
            retrieval.append({k:r[k] for k in ('qid','domain','cohort')}|dict(docs=docs,pools=selected,dense=dense))
        print('Frozen-probe CE preparation',domain,flush=True)
    # Preserve the canonical question order for exact cache identity.
    order={(r['domain'],r['qid']):i for i,r in enumerate(canonical['rows'])}
    inputs.sort(key=lambda r:order[r['domain'],r['qid']])
    retrieval.sort(key=lambda r:order[r['domain'],r['qid']])
    save(work/'ce-inputs.private.json.gz',dict(rows=inputs,input_sha256=digest(inputs),query_sha256=canonical['query_sha256']))
    save(work/'retrieval.json.gz',dict(rows=retrieval,sha256=digest(retrieval),
                    source_pools_sha256=pools['sha256'],prepared_sha256=file_sha(source/'prepared.json.gz'),
                    query_source_sha256=query_identity,query_metadata_sha256=query_metadata_identity,
                    query_mode='adapted_seed431' if adapted else 'frozen',
                    original_pool_source_sha256=pools.get('source_sha256',pools['sha256']),
                    seconds=perf_counter()-start))


def predict(work,out):
    packet=load(work/'retrieval.json.gz')
    ce=load(work/'ce.private.json.gz')
    inputs=load(work/'ce-inputs.private.json.gz')
    assert digest(packet['rows'])==packet['sha256']
    assert digest(ce['rows'])==ce['row_sha256']
    assert digest(inputs['rows'])==ce['input_sha256']==inputs['input_sha256']
    rows=[]
    for r,b in zip(packet['rows'],ce['rows'],strict=True):
        assert r['qid']==b['qid'] and r['domain']==b['domain'] and r['docs']==b['docs']
        ids=r['docs']
        lookup={d:i for i,d in enumerate(ids)}
        dense=np.array(r['dense'])
        logits=np.array([v['score'] for v in b['documents']])
        old=np.array([lookup[d] for d in r['pools']['original']])
        def z(values,ref):
            return (values-values[ref].mean())/values[ref].std() if values[ref].std()>1e-12 else values*0
        ranks={}
        costs={}
        for arm,seq in r['pools'].items():
            pool=np.array([lookup[d] for d in seq])
            for name,values in (('local',z(dense,pool)+z(logits,pool)),
                                ('fixed',z(dense,old)+z(logits,old)),
                                ('ce2',z(dense,pool)+2*z(logits,pool)),('ce',logits)):
                order=np.lexsort((pool,-values[pool])) if name=='fixed' else np.argsort(-values[pool],kind='stable')
                ranks[arm+'/'+name]=[ids[i] for i in pool[order]]
            costs[arm]={k:sum(b['documents'][i][k] for i in pool) for k in ('model_inputs','input_tokens')}
        for arm in ARMS[1:]:
            surviving=set(r['pools']['original'])&set(r['pools'][arm])
            assert [d for d in ranks[arm+'/fixed'] if d in surviving]==[
                d for d in ranks['original/fixed'] if d in surviving]
        rows.append({k:r[k] for k in ('qid','domain','cohort','pools')}|dict(ranks=ranks,costs=costs))
    save(out,dict(rows=rows,sha256=digest(rows),retrieval_sha256=packet['sha256'],
                  ce_sha256=ce['row_sha256'],new_cost=ce['new_cost'],inherited_cache=ce['inherited_cache']))
    print('Frozen BGE probe ranks',len(rows),digest(rows),flush=True)


def grade(root,path,out,dataset='reteco'):
    from check_head_release import label_bank
    from coverage_cf_bound import read_steps
    from ir_metrics import ndcg_at_k
    from test_support_anchors import bootstrap
    p=load(path)
    assert digest(p['rows'])==p['sha256']
    gold=label_bank(p['rows'],root/'data/track1_tempo' if dataset=='reteco' else None,
                    root/'data/external_evidence_20261129',dataset)
    steps={d:read_steps(root/'data/track1_tempo'/d/'qrels_steps_train.txt') for d in {r['domain'] for r in p['rows']}} if dataset=='reteco' else {}
    groups=defaultdict(lambda:defaultdict(list))
    for r in p['rows']:
        d,q,c=r['domain'],r['qid'],r['cohort']
        relevant=gold[d,q]
        metrics={}
        for name,seq in r['ranks'].items():
            metrics[name+'/ndcg']=ndcg_at_k(seq,relevant,10)
            metrics[name+'/recall10']=len(set(seq[:10])&relevant)/len(relevant)
            metrics[name+'/recall100']=len(set(seq)&relevant)/len(relevant)
            metrics[name+'/all10']=int(relevant<=set(seq[:10]))
            required=list(steps.get(d,{}).get(q,{}).values())
            if required:
                metrics[name+'/steps']=sum(bool(set(seq[:10])&s) for s in required)/len(required)
        for arm in ARMS[1:]:
            for mode in ('local','fixed','ce2','ce'):
                metrics[arm+'/'+mode+'_minus_original']=metrics[arm+'/'+mode+'/ndcg']-metrics['original/'+mode+'/ndcg']
        metrics['two_probe/local_minus_one_centroid']=metrics['two_probe/local/ndcg']-metrics['one_centroid/local/ndcg']
        if 'two_probe/calibration_only' in r['ranks']:
            calibration=metrics['two_probe/calibration_only/ndcg']-metrics['original/local/ndcg']
            candidate=metrics['two_probe/local/ndcg']-metrics['two_probe/calibration_only/ndcg']
            assert abs(calibration+candidate-metrics['two_probe/local_minus_original'])<1e-12
            metrics['two_probe/calibration_only_delta']=calibration
            metrics['two_probe/candidate_effect_at_new_reference']=candidate
        for name,value in metrics.items():
            groups[c][name].append((d,q,value))
    panels={c:{k:bootstrap(v) for k,v in g.items()} for c,g in groups.items()}
    eligible={a:all(m[a+'/local_minus_original']['point']>0 for m in panels.values()) and
                 max(m[a+'/local_minus_original']['point'] for m in panels.values())>=.005 for a in ARMS[1:]}
    save(out,dict(prediction_sha256=p['sha256'],panels=panels,eligible=eligible))
    for c,m in panels.items():
        print(c,{a:round(m[a+'/local/ndcg']['point'],6) for a in ARMS})
    print('Native point gates',eligible)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('prepare','predict','grade'))
    cli.add_argument('--root',type=Path,default=Path('D:/RETECO'))
    cli.add_argument('--work',type=Path,required=True)
    cli.add_argument('--predictions',type=Path)
    cli.add_argument('--output',type=Path)
    cli.add_argument('--adapted',action='store_true',help='Use the previously frozen seed-431 adapted-query pools')
    cli.add_argument('--dataset',choices=('reteco','musique','multihop_news'),default='reteco')
    args=cli.parse_args()
    with threadpool_limits(limits=2):
        if args.stage=='prepare':prepare(args.root,args.work,args.adapted)
        elif args.stage=='predict':predict(args.work,args.predictions)
        else:grade(args.root,args.predictions,args.output,args.dataset)
