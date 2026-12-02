"""Reuse neural logits; change retrieval-source scoring only for incoming candidates."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits
from conditional_residual_retrieval import load,save,file_sha
from score_query_fusion_ce import digest
from test_two_probe_recall import build_probes


def predict(root,work,out):
    started=perf_counter()
    packet=load(work/'retrieval.json.gz')
    ce=load(work/'ce.private.json.gz')
    assert digest(packet['rows'])==packet['sha256']
    assert digest(ce['rows'])==ce['row_sha256']
    source=root/'experiments/conditional-residual-retrieval-20261202'
    prepared=load(source/'prepared.json.gz')
    if packet.get('query_mode','frozen')=='frozen':
        assert file_sha(source/'prepared.json.gz')==packet['prepared_sha256']
        qmeta=prepared['rows']
        queries=np.load(source/'queries.npy')
        assert file_sha(source/'queries.npy')==prepared['queries_sha256']
        adapted=False
    else:
        study=root/'experiments/query-data-coverage-20261130'
        meta=study/'merged-vectors/summary.json'
        assert file_sha(meta)==packet['query_metadata_sha256']
        qmeta=json.loads(meta.read_text(encoding='utf8'))['queries']
        query_file=study/'seed431/vectors-large_e8.npy'
        assert file_sha(query_file)==packet['query_source_sha256']
        queries=np.load(query_file)
        adapted=True
    qindex={(r['domain'],r['qid']):i for i,r in enumerate(qmeta) if r.get('dataset','reteco')=='reteco'}
    by_domain=defaultdict(list)
    for r,b in zip(packet['rows'],ce['rows'],strict=True):
        assert r['qid']==b['qid'] and r['domain']==b['domain'] and r['docs']==b['docs']
        by_domain[r['domain']].append((r,b))
    rows=[]
    profiles={}
    for domain,group in sorted(by_domain.items()):
        begun=perf_counter()
        with (root/'data/track1_tempo'/domain/'documents.jsonl').open(encoding='utf8') as stream:
            ids=[json.loads(line)['id'] for line in stream]
        declared=prepared['document_provenance'][domain]
        assert digest(ids)==declared['ordered_ids_sha256']
        embedding=root/'emb'/f'doc_emb_mxbai_{len(ids)}.npy'
        assert file_sha(embedding)==declared['embedding_sha256']
        corpus=np.load(embedding,mmap_mode='r')
        position={d:i for i,d in enumerate(ids)}
        scoring=0.
        for r,b in group:
            docs=r['docs']
            lookup={d:i for i,d in enumerate(docs)}
            old=np.array([lookup[d] for d in r['pools']['original']])
            pool=np.array([lookup[d] for d in r['pools']['two_probe']])
            oldset=set(r['pools']['original'])
            incoming=np.array([d not in oldset for d in docs])
            vectors=np.asarray(corpus[[position[d] for d in docs]],dtype=np.float32)
            q=queries[qindex[domain,r['qid']]]
            if adapted:q=q.astype(float)
            probes=np.asarray(build_probes(r,q,vectors[old[:5]]),dtype=np.float32)
            tick=perf_counter()
            scores=probes@vectors.T
            def z(values):
                spread=values[old].std()
                return (values-values[old].mean())/spread if spread>1e-12 else values*0
            original=z(np.array(r['dense']))
            logits=z(np.array([v['score'] for v in b['documents']]))
            sources={name:z(scores[indices].max(axis=0).astype(float)) for name,indices in
                     (('probe',[0,1]),('centroid',[2,3]),('random',[4,5]))}
            dense={'candidate_original':original,'all_probe':sources['probe'],
                   'bonus':original+incoming.astype(float)}
            for name,values in sources.items():
                adjusted=original.copy()
                adjusted[incoming]=values[incoming]
                dense['new_only' if name=='probe' else 'new_only_'+name]=adjusted
            ranks={}
            for coefficient in (1,2):
                suffix='' if coefficient==1 else '_ce2'
                values=original+coefficient*logits
                ranks['original'+suffix]=[docs[i] for i in old[np.lexsort((old,-values[old]))]]
                for name,values in dense.items():
                    if coefficient==2 and name in ('new_only_centroid','new_only_random'):continue
                    final=values+coefficient*logits
                    ranks[name+suffix]=[docs[i] for i in pool[np.lexsort((pool,-final[pool]))]]
                    if name!='all_probe':
                        assert np.array_equal(final[old],(original+coefficient*logits)[old])
                        surviving=oldset&set(r['pools']['two_probe'])
                        assert [d for d in ranks[name+suffix] if d in surviving]==[
                            d for d in ranks['original'+suffix] if d in surviving]
            elapsed=perf_counter()-tick
            scoring+=elapsed
            rows.append({k:r[k] for k in ('qid','domain','cohort')}|dict(
                pools={'original':r['pools']['original'],'expanded':r['pools']['two_probe']},
                ranks=ranks,score_seconds=elapsed))
        profiles[domain]=dict(questions=len(group),score_seconds=scoring,total_seconds=perf_counter()-begun)
        print('Probe-source score replay',domain,len(group),flush=True)
    save(out,dict(rows=rows,sha256=digest(rows),retrieval_sha256=packet['sha256'],ce_sha256=ce['row_sha256'],
                  profiles=profiles,seconds=perf_counter()-started,query_mode='adapted' if adapted else 'frozen',
                  new_neural_inputs=0,new_prompt_tokens=0,new_generated_tokens=0))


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
        labels=gold[d,q]
        incoming=set(r['pools']['expanded'])-set(r['pools']['original'])
        values={}
        for name,seq in r['ranks'].items():
            values[name+'/ndcg']=ndcg_at_k(seq,labels,10)
            values[name+'/incoming_positive10']=len(set(seq[:10])&incoming&labels)
        for control in ('original','candidate_original','all_probe','bonus','new_only_centroid','new_only_random'):
            values['new_only_minus_'+control]=values['new_only/ndcg']-values[control+'/ndcg']
        values['new_only_ce2_minus_original_ce2']=values['new_only_ce2/ndcg']-values['original_ce2/ndcg']
        for name,value in values.items():groups[c][name].append((d,q,value))
    panels={c:{k:bootstrap(v) for k,v in g.items()} for c,g in groups.items()}
    primary=all(m['new_only_minus_original']['point']>0 and
                m['new_only/incoming_positive10']['unweighted_sum']>=1 for m in panels.values())
    primary=primary and max(m['new_only_minus_original']['point'] for m in panels.values())>=.01
    stability=primary and all(m['new_only_minus_'+k]['point']>0 for m in panels.values() for k in ('all_probe','bonus'))
    save(out,dict(prediction_sha256=p['sha256'],panels=panels,primary_gate=primary,stability_gate=stability))
    for c,m in panels.items():
        print(c,{k:round(v['point'],6) for k,v in m.items() if k.endswith('/ndcg')})
    print('Primary/stability gates',primary,stability)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('predict','grade'))
    cli.add_argument('--root',type=Path,default=Path('D:/RETECO'))
    cli.add_argument('--work',type=Path,required=True)
    cli.add_argument('--predictions',type=Path,required=True)
    cli.add_argument('--output',type=Path)
    args=cli.parse_args()
    with threadpool_limits(limits=2):
        if args.stage=='predict':predict(args.root,args.work,args.predictions)
        else:grade(args.root,args.predictions,args.output)
