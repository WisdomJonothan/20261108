"""Controlled, label-free nominations from each possible maintained support anchor."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from audit_candidate_evidence_flow import read
from check_head_release import label_bank
from coverage_cf_bound import read_steps
from score_query_fusion_ce import digest
from test_deep_nominations import save


def prepare(root, work, output):
    start=perf_counter()
    groups=defaultdict(list)
    for r in read(work/'inputs.private.json.gz')['rows']:
        groups[r['domain']].append(r)
    result=[]
    search_s=0.
    for domain,rows in sorted(groups.items()):
        with (root/'data/track1_tempo'/domain/'documents.jsonl').open(encoding='utf-8') as f:
            ids={json.loads(line)['id']:i for i,line in enumerate(f)}
        vectors=np.load(root/'emb'/f'doc_emb_mxbai_{len(ids)}.npy',mmap_mode='r')
        assert len(vectors)==len(ids)
        for r in rows:
            t=perf_counter()
            head=r['head']
            docs=list(dict.fromkeys(head+r['top100']))
            vec=vectors[[ids[d] for d in docs]].astype(np.float64)
            vec/=np.maximum(np.linalg.norm(vec,axis=1,keepdims=True),1e-12)
            similarities=vec @ vec[:10].T
            residual=(10*similarities-similarities.sum(axis=1,keepdims=True))/9
            index={d:i for i,d in enumerate(docs)}
            bands=[[d for d in r['top100'][lo:hi] if d not in head] for lo,hi in ((10,25),(25,50),(50,75),(75,100))]
            nominations={}
            for arm,mat in [('raw',similarities),('residual',residual)]:
                nominations[arm]=[[max(band,key=lambda d:mat[index[d],a]) for band in bands] for a in range(10)]
            nominations['stratified']=[b[0] for b in bands]
            nominations['shallow']=r['arms']['shallow']
            result.append({k:r[k] for k in ('size','qid','domain','head')}|dict(nominations=nominations))
            search_s+=perf_counter()-t
        print('vector nominations',domain,flush=True)
    save(output,dict(rows=result,sha256=digest(result),seconds=perf_counter()-start,nomination_seconds=search_s))


def bootstrap(records):
    if not records:
        return None
    by_domain=defaultdict(lambda:defaultdict(list))
    for domain,qid,value in records:
        by_domain[domain][qid.rsplit('_',1)[0]].append(value)
    mean={}
    boot=np.zeros(5000)
    rng=np.random.default_rng(431)
    for domain,families in sorted(by_domain.items()):
        values=[np.array(v) for _,v in sorted(families.items())]
        sums=np.array([v.sum() for v in values])
        counts=np.array([len(v) for v in values])
        mean[domain]=float(sums.sum()/counts.sum())
        ix=rng.integers(0,len(values),size=(len(boot),len(values)))
        boot+=sums[ix].sum(axis=1)/counts[ix].sum(axis=1)/len(by_domain)
    total=float(sum(r[2] for r in records))
    omitted=[np.mean([v for k,v in mean.items() if k!=d]) for d in mean] if len(mean)>1 else []
    return dict(n=len(records),domains=len(mean),point=float(np.mean(list(mean.values()))),per_domain=mean,
                ci95=np.quantile(boot,[.025,.975]).tolist(),unweighted_sum=total,query_mean=total/len(records),
                sources_per_domain={d:len(f) for d,f in by_domain.items()},
                leave_one_domain_range=[float(min(omitted)),float(max(omitted))] if omitted else None)


def grade(root, packet, output):
    rows=packet['rows']
    assert packet['sha256']==digest(rows)
    data=root/'data/track1_tempo'
    gold=label_bank(rows,data,None,'reteco')
    annotations={d:read_steps(data/d/'qrels_steps_train.txt') for d in {r['domain'] for r in rows}}
    panels=defaultdict(lambda:defaultdict(list))
    query_stats=[]
    for r in rows:
        domain,qid,head=r['domain'],r['qid'],r['head']
        relevant=gold[domain,qid]
        missing=[docs for docs in annotations[domain].get(qid,{}).values() if docs.isdisjoint(head)]
        bank=r['nominations']
        def measures(slate):
            z=set(slate)
            assert len(z)==4 and z.isdisjoint(head)
            out=dict(hit=int(bool(z & relevant)),count=len(z & relevant))
            if missing:
                out['new_step_hit']=int(any(z & step for step in missing))
            return out
        deployed={arm:measures(bank[arm][0] if arm in ('raw','residual') else bank[arm])
                  for arm in ('raw','residual','stratified','shallow')}
        fields={}
        for arm,metrics in deployed.items():
            for m,v in metrics.items():
                fields[arm+'/'+m]=v
                fields['residual_minus_'+arm+'/'+m]=deployed['residual'][m]-v
        pairs=[(i,j) for i,a in enumerate(head) if a in relevant for j,b in enumerate(head) if b not in relevant]
        if pairs:
            support,other=min(pairs,key=lambda p:(abs(p[0]-p[1]),sum(p),p[0]))
            for arm in ('raw','residual'):
                a,b=(measures(bank[arm][k]) for k in (support,other))
                for m in a:
                    contrast=a[m]-b[m]
                    fields[arm+'/support_anchor_'+m]=a[m]
                    fields[arm+'/other_anchor_'+m]=b[m]
                    fields[arm+'/anchor_difference_'+m]=contrast
                    ordering='support_first' if support<other else 'other_first'
                    fields[arm+'/'+ordering+'_'+m]=contrast
        for k,v in fields.items():
            panels[r['size']][k].append((domain,qid,v))
        query_stats.append({k:r[k] for k in ('size','domain','qid')}|dict(missing_steps=len(missing),
                           values=fields))
    stats={s:{k:bootstrap(v) for k,v in b.items()} for s,b in panels.items()}
    gate=all(stats[s]['residual_minus_'+arm+'/'+m]['point']>0 for s in (242,191)
             for arm in ('raw','stratified') for m in ('hit','new_step_hit'))
    save(output,dict(panels=stats,eligible=gate,nominations_sha256=packet['sha256'],rows=query_stats,
                     total_preparation_seconds=packet['seconds'],nomination_seconds=packet['nomination_seconds'],
                     incremental_neural_calls=0))
    print('gate',gate)
    for s,v in stats.items():
        print(s,{k:round(v[k]['point'],5) for k in ('raw/hit','residual/hit','stratified/hit','shallow/hit',
              'raw/anchor_difference_hit','residual/anchor_difference_new_step_hit')})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('prepare','grade'))
    for flag in ('work','root','nominations','output'):
        parser.add_argument('--'+flag,type=Path,required=flag!='output')
    args=parser.parse_args()
    if args.stage=='prepare':
        prepare(args.root,args.work,args.nominations)
    else:
        if not args.output:
            parser.error('grading needs an output')
        grade(args.root,read(args.nominations),args.output)
