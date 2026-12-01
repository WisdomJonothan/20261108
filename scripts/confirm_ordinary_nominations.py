"""Reserve, run and grade fixed new MuSiQue and temporal-news transfers."""
import argparse
from collections import Counter,defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from check_head_release import label_bank
from confirm_reference_scale import file_hash,load,write
from eval_balanced_evidence_pairs import external
from fit_conditional_step_nominations import feature_matrix
from ir_metrics import ndcg_at_k
from lib_reteco import load_corpus
from replay_reference_sample import ranking
from score_query_fusion_ce import digest
from test_deep_nominations import choose
from test_support_anchors import bootstrap


DATASETS=('musique','multihop_news')


def scan_ids(repo,root):
    # Conservative for numeric news IDs: any explicit prior QID counts, including unrelated tasks.
    news=set()
    mu=set()
    files=[p for area in ('results','docs') for p in (repo/area).rglob('*') if p.is_file() and
           p.suffix.lower() in ('.md','.json','.jsonl','.gz','.trec','.tsv','.csv')]
    files+=list((root/'experiments').rglob('transfer-plan.json'))
    recent=root/'experiments/reference-scale-confirmation-20261201/confirmation.json'
    files.append(recent)
    patt=re.compile(rb'"(?:qid|query_id)"\s*:\s*"?([0-9]{1,4})(?=["\s,}])')
    musique=re.compile(rb'(?<![\w])([234]hop[0-9]*__[0-9]+(?:_[0-9]+){1,8})(?![\w])')
    for p in files:
        opener=gzip.open if p.suffix=='.gz' else open
        with opener(p,'rb') as f:
            carry=b''
            while block:=f.read(1<<20):
                buf=carry+block
                news.update(m.decode('ascii') for m in patt.findall(buf))
                mu.update(m.decode('ascii') for m in musique.findall(buf))
                carry=buf[-160:]
    return {'musique':mu,'multihop_news':news},len(files)


def reserve(root,work):
    repo=Path(__file__).resolve().parents[1]
    seen,files=scan_ids(repo,root)
    source=root/'data/external_evidence_20261129'
    plan={}
    private=[]
    for ds in DATASETS:
        prefix,requested=(500,96) if ds=='musique' else (450,64)
        _,items=external(source,ds,10000)
        grouped=defaultdict(list)
        for r in items:
            grouped[r['group']].append(r)
        norm=lambda r:' '.join(r['query'].casefold().split())
        unavailable={norm(r) for g,seq in grouped.items() for r in seq[:prefix]}
        unavailable.update(norm(r) for r in items if r['qid'] in seen[ds])
        selected=[]
        for group in (('2-hop','3-hop') if ds=='musique' else ('temporal_query',)):
            count=0
            for r in grouped[group][prefix:]:
                if norm(r) in unavailable or r['qid'] in seen[ds]:
                    continue
                selected.append(dict(dataset=ds,domain=group,qid=r['qid'],query=r['query'],size='external'))
                unavailable.add(norm(r))
                count+=1
                if count==requested:
                    break
        assert selected and all(r['qid'] not in seen[ds] for r in selected)
        prior=load(root/'experiments/query-data-coverage-20261130/confirmation'/ds/'transfer-plan.json')
        plan[ds]=dict(qids=[r['qid'] for r in selected],groups=Counter(r['domain'] for r in selected),
                      previous_explicit_qids=len(seen[ds]),overlap=0,skip=prefix,request_per_group=requested,
                      reservation_sha256=digest(selected),fixed_corpus_sha256=prior['corpus_sha256'],
                      source_sha256=file_hash(source/('musique-dev.jsonl' if ds=='musique' else 'news-queries.json')))
        private+=selected
    work.mkdir(parents=True,exist_ok=True)
    assert not (work/'reservation.json').exists()
    write(work/'reserve.private.json.gz',dict(rows=private,query_sha256=digest(private)))
    write(work/'reservation.json',dict(datasets=plan,scanned_files=files,query_sha256=digest(private)))
    print({d:r['groups'] for d,r in plan.items()},flush=True)


def launch(script,*args):
    subprocess.run([sys.executable,str(Path(__file__).with_name(script)),*map(str,args)],check=True)


def run(root,work,ds):
    start=perf_counter()
    reservation=load(work/'reservation.json')
    packet=load(work/'reserve.private.json.gz')
    assert digest(packet['rows'])==reservation['query_sha256']
    rows=[r for r in packet['rows'] if r['dataset']==ds]
    qsha=digest(rows)
    assert qsha==reservation['datasets'][ds]['reservation_sha256']
    output=work/ds
    output.mkdir(exist_ok=True)
    checkpoint=root/'experiments/query-data-coverage-20261130/seed431/large-transfer-e8.pt'
    study=root/'experiments/query-data-coverage-20261130/confirmation'/ds
    source=study/'data/track1_tempo'
    assert file_hash(source/ds/'documents.jsonl')==reservation['datasets'][ds]['fixed_corpus_sha256']
    encoder=output/'encoder'
    write(output/'questions.private.json.gz',dict(rows=rows,query_sha256=qsha))
    if not (encoder/'summary.json').exists():
        launch('encode_fixed_query_adapters.py','--inputs',output/'questions.private.json.gz','--model',root/'models/mxbai-embed-large-v1',
               '--output',encoder,'--adapter','adapted='+str(checkpoint),'--gpu-fraction','.55')
    profile=load(encoder/'summary.json')
    assert profile['query_sha256']==qsha and profile['checkpoint_sha256']['adapted']==file_hash(checkpoint)
    ids,_=load_corpus(source/ds)
    docs=np.load(study/f'emb/doc_emb_mxbai_{len(ids)}.npy',mmap_mode='r')
    search=perf_counter()
    scores=np.load(encoder/'vectors-adapted.npy')@docs.T
    orders=np.argsort(-scores,axis=1,kind='stable')[:,:100]
    search=perf_counter()-search
    ce_inputs=[dict(r,docs=[ids[j] for j in order]) for r,order in zip(rows,orders,strict=True)]
    ipath=output/'input.private.json.gz'
    write(ipath,dict(rows=ce_inputs,query_sha256=qsha,input_sha256=digest(ce_inputs)))
    cpath=output/'ce.private.json.gz'
    if not cpath.exists():
        launch('score_query_fusion_ce.py','--inputs',ipath,'--data-root',source,'--model',root/'results/ce_ft/v2m3_pool8_e2/best',
               '--output',cpath,'--gpu-fraction','.62','--checkpoint',output/'ce-progress.private.json.gz')
    ce=load(cpath)
    assert ce['input_sha256']==digest(ce_inputs) and ce['model_sha256']=='0227ff42dca10494dde631590b8a45fc659f1fa92e54a4aa25e87acacd24e682'
    weights=load(root/'experiments/deep-nomination-20261201/ordinary-external.json.gz')['weights']
    mean,scale,coef=(np.array(weights[k]) for k in ('mean','scale','coef'))
    result=[]
    start_ranking=perf_counter()
    for i,(given,c) in enumerate(zip(ce_inputs,ce['rows'],strict=True)):
        assert c['docs']==given['docs'] and c['qid']==given['qid']
        pool=c['docs']
        raw=dict(zip(pool,[e['score'] for e in c['documents']]))
        dense=dict(zip(pool,scores[i,orders[i]].astype(float)))
        head=ranking(pool,dense,raw,np.std(list(dense.values())),np.std(list(raw.values())))[:10]
        cand=[j for j,d in enumerate(pool) if d not in head]
        hidx=[pool.index(d) for d in head]
        v=docs[orders[i]].astype(float)
        v/=np.linalg.norm(v,axis=1,keepdims=True)
        features=feature_matrix(v[cand]@v[hidx].T,np.array(cand)+1,10)
        pred=(features-mean)/scale@coef+weights['intercept']
        proposals={'shallow':[pool[j] for j in cand[:4]],
                   'relevance':[pool[cand[j]] for j in np.argsort(-pred,kind='stable')[:4]]}
        ranks={'current':head}
        costs={}
        for arm,slate in proposals.items():
            decision=choose(head,slate,raw)
            for gate,accept in decision['gate'].items():
                seq=head.copy()
                if accept:
                    seq[decision['pos']]=decision['entrant']
                ranks[arm+'/'+gate]=seq
            observed=[c['documents'][pool.index(d)] for d in slate+head[7:]]
            costs[arm]=dict(windows=sum(t['model_inputs'] for t in observed),tokens=sum(t['input_tokens'] for t in observed))
        result.append(dict(domain=c['domain'],qid=c['qid'],offers=proposals,ranks=ranks,costs=costs))
    payload=dict(dataset=ds,rows=result,sha256=digest(result),weight_sha256=digest(weights),upstream_ce=ce['new_cost'],
                 encoder=profile['query_profiles'],encoder_setup_seconds=profile['setup_seconds'],search_seconds=search,
                 rank_seconds=perf_counter()-start_ranking,elapsed_seconds=perf_counter()-start)
    write(output/'predictions.json.gz',payload)
    print('new predictions frozen',ds,payload['sha256'],flush=True)


def grade(root,work,out):
    packets=[load(work/ds/'predictions.json.gz') for ds in DATASETS]
    result={}
    for p in packets:
        ds,rows=p['dataset'],p['rows']
        assert p['sha256']==digest(rows)
        gold=label_bank(rows,None,root/'data/external_evidence_20261129',ds)
        values=defaultdict(list)
        counts=Counter()
        raw_rows=[]
        for r in rows:
            d,q=r['domain'],r['qid']
            g=gold[d,q]
            m={a:ndcg_at_k(seq,g,10) for a,seq in r['ranks'].items()}
            for a,docs in r['offers'].items():
                m[a+'/hit']=int(not g.isdisjoint(docs))
                counts[a+'_helps']+=int(m[a+'/median']>m['current'])
                counts[a+'_harms']+=int(m[a+'/median']<m['current'])
            for k in ('median','pair','hit'):
                m['relevance_minus_shallow/'+k]=m['relevance/'+k]-m['shallow/'+k]
            m['relevance_minus_current']=m['relevance/median']-m['current']
            for k,v in m.items():
                values[k].append((d,q+'_single',v))
            raw_rows.append(dict(qid=q,domain=d,metrics=m))
        result[ds]=dict({k:v for k,v in p.items() if k!='rows'},counts=counts,n=len(rows),per_query=raw_rows,
                        metrics={k:bootstrap(v) for k,v in values.items()})
    eligible=all(v['metrics'][k]['point']>0 for v in result.values() for k in ('relevance_minus_shallow/median','relevance_minus_current'))
    write(out,dict(datasets=result,eligible=eligible))
    for ds,r in result.items():
        print(ds,{k:round(r['metrics'][k]['point'],6) for k in ('current','shallow/median','relevance/median')})
    print('gate',eligible)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('reserve','run','grade'))
    parser.add_argument('--dataset',choices=DATASETS)
    for flag in ('root','work','output'):
        parser.add_argument('--'+flag,type=Path,required=flag!='output')
    args=parser.parse_args()
    with threadpool_limits(limits=1):
        if args.stage=='reserve':
            reserve(args.root,args.work)
        elif args.stage=='run':
            run(args.root,args.work,args.dataset)
        else:
            grade(args.root,args.work,args.output)
