"""Fixed-budget deep nominations on three archived native question panels."""
import argparse
from collections import defaultdict
import gzip
import json
from math import log
from pathlib import Path
from time import perf_counter

from audit_candidate_evidence_flow import read
from audit_rejected_swap_evidence import read_documents
from benchmark_pairwise_replacement_v2 import terms
from eval_fifth_ranker import query_text
from score_query_fusion_ce import digest
from score_specialist_shortlists import evidence


def save(path, payload):
    temp = path.with_name(path.name+'.tmp')
    with gzip.open(temp,'wt',encoding='utf-8',compresslevel=1) as stream:
        json.dump(payload,stream,separators=(',',':'),allow_nan=False)
    temp.replace(path)


def nominate(old, adapted, head):
    old_rank = {doc:i for i,doc in enumerate(old,1)}
    outside = [(i,d) for i,d in enumerate(adapted[:100],1) if d not in head]
    movers, matched = [], []
    for lo,hi in ((11,25),(26,50),(51,75),(76,100)):
        band = [(i,d) for i,d in outside if lo<=i<=hi]
        pos,selected = max(band,key=lambda p:log(old_rank.get(p[1],1001)/p[0]))
        control = min((p for p in band if p[1]!=selected),key=lambda p:(abs(p[0]-pos),p[0]))
        movers.append(selected)
        matched.append(control[1])
    return {'movers':movers,'matched':matched,'shallow':[d for _,d in outside[:4]]}


def prepare(root, repo, out):
    ranks = read(root/'experiments/query-data-coverage-20261130/retrieval-ranks.json.gz')
    rank_rows = {(r['domain'],r['qid']):r for r in ranks['rows'] if r['dataset']=='reteco'}
    by_domain = defaultdict(list)
    for size in (450,242,191):
        base = read(repo/f'results/analysis/fifth_ranker_{size}_20261127.json.gz')
        for r in base['per_query']:
            domain,qid,head = r['domain'],r['qid'],r['current']
            rr = rank_rows[domain,qid]
            assert rr['size']==size and len(set(head))==10
            old,new = (rr['rankings'][k+'_e8_s431'] for k in ('small','large'))
            arms = nominate(old,new,set(head))
            docs = list(dict.fromkeys(head[7:]+[d for seq in arms.values() for d in seq]))
            by_domain[domain].append(dict(domain=domain,qid=qid,size=size,head=head,arms=arms,docs=docs,
                                          top100=new[:100]))
    del ranks,rank_rows
    rows = []
    for domain,group in sorted(by_domain.items()):
        folder=root/'data/track1_tempo'/domain
        queries=query_text(folder/'examples_train.jsonl',{r['qid'] for r in group})
        corpus=read_documents(folder/'documents.jsonl',{d for r in group for d in r['docs']})
        for r in group:
            query=queries[r['qid']]
            words=terms(query)
            rows.append(dict(r,query=query,excerpts=[evidence(corpus[d],words,'dispersed') for d in r['docs']]))
        print('prepared',domain,len(rows),flush=True)
    assert len(rows)==len({(r['domain'],r['qid']) for r in rows})==883
    save(out,dict(rows=rows))


def inference(root, work, rows, name):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    torch.set_num_threads(3)
    model_path=root/'models/mxbai-rerank-large-v1-98f6558'
    start=perf_counter()
    tokenizer=AutoTokenizer.from_pretrained(model_path,local_files_only=True)
    model=AutoModelForSequenceClassification.from_pretrained(model_path,local_files_only=True,
                          torch_dtype=torch.bfloat16).eval().to('cuda')
    torch.cuda.synchronize()
    load_s=perf_counter()-start
    torch.cuda.reset_peak_memory_stats()
    start=perf_counter()
    records=[]
    totals=defaultdict(int)
    with torch.inference_mode():
        for row in rows:
            docs=row['docs'] if name=='union' else row['head'][7:]+row['arms']['movers']
            texts=dict(zip(row['docs'],row['excerpts'],strict=True))
            ids=tokenizer.encode(row['query'],add_special_tokens=False,truncation=True,max_length=192)
            query=tokenizer.decode(ids,skip_special_tokens=True)
            x=tokenizer([query]*len(docs),[texts[d] for d in docs],padding=True,truncation='only_second',
                        max_length=512,return_tensors='pt')
            lengths=x['attention_mask'].sum(dim=1).tolist()
            totals['tokens']+=sum(lengths)
            totals['padded_tokens']+=x['attention_mask'].numel()
            totals['inputs']+=len(docs)
            logits=model(**x.to('cuda')).logits[:,0].float().cpu().tolist()
            records.append(dict(qid=row['qid'],domain=row['domain'],docs=docs,scores=logits,tokens=lengths))
            if len(records)%120==0:
                print(name,len(records),len(rows),flush=True)
    seconds=perf_counter()-start
    cost=dict(totals,questions=len(rows),forwards=len(rows),load_seconds=load_s,scoring_seconds=seconds,
              peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
              peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,gpu=torch.cuda.get_device_name(),
              api_calls=0,generated_tokens=0)
    save(work/(name+'.json.gz'),dict(rows=records,cost=cost,model=model_path.name))


def choose(head, slate, scores):
    entrant=max(slate,key=scores.__getitem__)
    pos=min(range(7,10),key=lambda i:(scores[head[i]],-i))
    median=sorted(scores[d] for d in head[7:])[1]
    gate={k:scores[entrant]>threshold for k,threshold in [('median',median),('pair',scores[head[pos]])]}
    return dict(entrant=entrant,pos=pos,gate=gate)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',required=True,type=Path)
    parser.add_argument('--work',required=True,type=Path)
    args=parser.parse_args()
    root,work=args.root,args.work
    work.mkdir(parents=True,exist_ok=True)
    inputs=work/'inputs.private.json.gz'
    if not inputs.exists():
        start=perf_counter()
        prepare(root,Path(__file__).resolve().parents[1],inputs)
        (work/'preparation.json').write_text(json.dumps({'seconds':perf_counter()-start}),encoding='utf-8')
    rows=read(inputs)['rows']
    for name in ('union','deployment'):
        if not (work/(name+'.json.gz')).exists():
            inference(root,work,rows,name)
    predictions=[]
    banks={name:read(work/(name+'.json.gz')) for name in ('union','deployment')}
    for i,r in enumerate(rows):
        decisions={}
        for name,bank in banks.items():
            raw=bank['rows'][i]
            assert (raw['domain'],raw['qid'])==(r['domain'],r['qid'])
            scores=dict(zip(raw['docs'],raw['scores'],strict=True))
            for arm,slate in r['arms'].items():
                if name=='union' or arm=='movers':
                    decisions[arm if name=='union' else 'deployment']=choose(r['head'],slate,scores)
        predictions.append({k:r[k] for k in ('domain','qid','size','head','arms','top100')}|
                           {'decisions':decisions})
    locked=dict(rows=predictions,prediction_sha256=digest(predictions),
                costs={k:b['cost'] for k,b in banks.items()})
    out=work/'predictions.json.gz'
    if out.exists():
        assert locked==read(out)
    else:
        save(out,locked)
    print('frozen',locked['prediction_sha256'],flush=True)


if __name__=='__main__':
    main()
