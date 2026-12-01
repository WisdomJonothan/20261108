"""Run the fixed 2/3-hop reference-scale confirmation with local checkpoints."""
import argparse
from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np

from check_head_release import label_bank
from eval_balanced_evidence_pairs import external
from ir_metrics import ndcg_at_k
from lib_reteco import load_corpus
from replay_reference_sample import ranking
from score_query_fusion_ce import digest


def write(path, obj):
    if path.suffix=='.gz':
        with gzip.open(path,'wt',encoding='utf-8') as stream:
            json.dump(obj,stream)
    else:
        path.write_text(json.dumps(obj,indent=2)+'\n',encoding='utf-8')


def load(path):
    if path.suffix=='.gz':
        with gzip.open(path,'rt',encoding='utf-8') as stream:
            return json.load(stream)
    return json.loads(path.read_text(encoding='utf-8'))


def file_hash(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def main(args):
    root, out=args.root,args.output
    out.mkdir(exist_ok=True,parents=True)
    study=root/'experiments/query-data-coverage-20261130'
    source=root/'data/external_evidence_20261129'
    base=study/'confirmation/musique'
    corpus=base/'data/track1_tempo'
    archive=load(base/'transfer-plan.json')
    assert file_hash(corpus/'musique/documents.jsonl')==archive['corpus_sha256']
    assert file_hash(source/'musique-dev.jsonl')==archive['source_sha256']
    _, candidates=external(source,'musique',10000)
    by_hop=defaultdict(list)
    for row in candidates:
        by_hop[row['group']].append(row)
    def normalized(row):
        return ' '.join(row['query'].casefold().split())
    seen={normalized(r) for group in by_hop.values() for r in group[:401]}
    rows=[]
    for hop in ('2-hop','3-hop'):
        selected=[]
        for row in by_hop[hop][401:]:
            if normalized(row) in seen:
                continue
            seen.add(normalized(row))
            selected.append(dict(dataset='musique',domain=hop,qid=row['qid'],query=row['query'],size='external'))
            if len(selected)==32:
                break
        assert len(selected)==32
        rows.extend(selected)
    qhash=digest(rows)
    adapters=out/'encoder'
    checkpoint=study/'seed431/large-transfer-e8.pt'
    assert file_hash(checkpoint)==load(study/'confirmation/encoded-seed431/summary.json')['checkpoint_sha256']['large_e8']
    write(out/'queries.private.json.gz',dict(rows=rows,query_sha256=qhash))
    def launch(name,*argv):
        subprocess.run([sys.executable,str(Path(__file__).with_name(name)),*map(str,argv)],check=True)
    if not (adapters/'summary.json').exists():
        launch('encode_fixed_query_adapters.py','--inputs',out/'queries.private.json.gz','--model',root/'models/mxbai-embed-large-v1',
               '--output',adapters,'--adapter','adapted='+str(checkpoint),'--gpu-fraction','.65')
    encoder=load(adapters/'summary.json')
    assert encoder['query_sha256']==qhash and encoder['checkpoint_sha256']['adapted']==file_hash(checkpoint)
    ids,_=load_corpus(corpus/'musique')
    docs=np.load(base/'emb/doc_emb_mxbai_21100.npy',mmap_mode='r')
    assert len(ids)==len(docs)==21100
    search_start=perf_counter()
    matrices={k:np.load(adapters/f'vectors-{k}.npy') @ docs.T for k in ('adapted','frozen')}
    search_seconds=perf_counter()-search_start
    inputs, timing, records = [], [], []
    for i,row in enumerate(rows):
        orders={k:np.argsort(-v[i],kind='stable')[:100] for k,v in matrices.items()}
        a,b=([ids[j] for j in orders[k]] for k in ('frozen','adapted'))
        missing=[d for d in a if d not in b[:90]]
        sampled=sorted(missing,key=lambda d:hashlib.sha256(json.dumps(['reference-sample-v1','musique',row['qid'],d]).encode()).digest())[:10]
        pool=b[:90]+sampled
        assert len(set(pool))==100
        union=list(dict.fromkeys(a+b))
        indices=set(orders['adapted'])|set(orders['frozen'])
        scores={k:{ids[j]:float(v[i,j]) for j in indices} for k,v in matrices.items()}
        inputs.append(dict(row,docs=union))
        timing.append(dict(row,docs=pool))
        records.append((a,b,pool,sampled,scores))
    for tag,packet in [('union',inputs),('timing',timing)]:
        inp=out/f'{tag}.private.json.gz'
        write(inp,dict(rows=packet,input_sha256=digest(packet),query_sha256=qhash))
        scorepath=out/f'{tag}-ce.json.gz'
        if not scorepath.exists():
            launch('score_query_fusion_ce.py','--inputs',inp,'--model',root/'results/ce_ft/v2m3_pool8_e2/best',
                   '--data-root',corpus,'--output',scorepath,'--gpu-fraction','.72')
    scored=load(out/'union-ce.json.gz')
    timed=load(out/'timing-ce.json.gz')
    assert scored['model_sha256']==timed['model_sha256']=='0227ff42dca10494dde631590b8a45fc659f1fa92e54a4aa25e87acacd24e682'
    preds=[]
    for i,(a,b,pool,sampled,scores) in enumerate(records):
        line=scored['rows'][i]
        assert line['qid']==rows[i]['qid'] and line['docs']==inputs[i]['docs']
        ce={d:v['score'] for d,v in zip(line['docs'],line['documents'])}
        def sd(mapping,docs):
            return np.std([mapping[d] for d in docs])
        d=scores['adapted']
        overlap=[doc for doc in b[:90] if doc in a]
        weights=[1.]*len(overlap)+[(100-len(overlap))/10]*10
        vals=np.array([ce[doc] for doc in overlap+sampled])
        est=np.sqrt(np.average((vals-np.average(vals,weights=weights))**2,weights=weights))
        dp,cp,dr,cr=sd(d,pool),sd(ce,pool),sd(d,a),sd(ce,a)
        arms={name:ranking(pool,d,ce,x,y)[:10] for name,x,y in [('ordinary',dp,cp),('sampled_reference',dr,est),
              ('dense_only',dr,cp),('ce_only',dp,est),('exact_reference',dr,cr)]}
        for name,docs,mapping in [('fixed',a,d),('joint',b,d),('frozen',a,scores['frozen'])]:
            arms[name]=ranking(docs,mapping,ce,sd(mapping,docs),sd(ce,docs))[:10]
        preds.append(dict(qid=rows[i]['qid'],domain=rows[i]['domain'],rankings=arms))
    lock=dict(query_sha256=qhash,prediction_sha256=digest(preds),predictions=preds,
              checkpoint_sha256=file_hash(checkpoint),corpus_sha256=archive['corpus_sha256'])
    predpath=out/'predictions.json'
    if predpath.exists():
        assert load(predpath)==lock
    else:
        write(predpath,lock)
    # Gold is first consulted after writing and re-reading all predicted lists.
    assert digest(load(predpath)['predictions'])==lock['prediction_sha256']
    gold=label_bank(rows,None,source,'musique')
    arms=list(preds[0]['rankings'])
    values=np.array([[ndcg_at_k(r['rankings'][k],gold[r['domain'],r['qid']],10) for k in arms] for r in preds])
    rng=np.random.default_rng(431)
    samples=np.concatenate([rng.integers(0,32,size=(10000,32)),32+rng.integers(0,32,size=(10000,32))],axis=1)
    gains={}
    for k in arms:
        delta=values[:,arms.index('sampled_reference')]-values[:,arms.index(k)]
        gains[k]=dict(point=delta.mean(),ci95=np.quantile(delta[samples].mean(axis=1),[.025,.975]).tolist(),
                      per_hop=[delta[:32].mean(),delta[32:].mean()])
    cost=timed['new_cost']
    r=dict(queries=64,seed=431,means=dict(zip(arms,values.mean(axis=0))),paired_gains=gains,
           query_sha256=qhash,prediction_sha256=lock['prediction_sha256'],qids=[r['qid'] for r in preds],
           ce_cost_64=cost,encoder=encoder['query_profiles'],encoder_setup_seconds=encoder['setup_seconds'],
           cpu_search_seconds=search_seconds,union_research_cost=scored['new_cost'],generated_tokens=0,api_calls=0)
    write(out/'confirmation.json',r)
    print(json.dumps(r['means']),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    main(parser.parse_args())
