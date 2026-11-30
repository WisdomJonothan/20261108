"""Separate learned correction direction from update radius on assessed data."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from fuse_scores import norm
from replay_query_fusion_objectives import read, write, digest, SEEDS


ARMS = ('kl_original','dense_original','fusion_original','kl_at_fusion_radius',
        'dense_at_fusion_radius','fusion_at_kl_radius')


def unit(values):
    return values/np.linalg.norm(values,axis=-1,keepdims=True)


def match(base, direction, radius):
    cosine = np.clip(np.sum(base*radius,axis=-1,keepdims=True),-1,1)
    tangent = direction-np.sum(base*direction,axis=-1,keepdims=True)*base
    length = np.linalg.norm(tangent,axis=-1,keepdims=True)
    if np.any(length<1e-12):
        raise ValueError('A direction is undefined at zero angular displacement')
    return unit(cosine*base+np.sqrt(np.maximum(0,1-cosine*cosine))*tangent/length)


def freeze(args):
    from threadpoolctl import threadpool_limits
    threadpool_limits(3)
    meta=read(args.prior/'merged-vectors/summary.json')
    original=read(args.experiment/'correction-ranks.json.gz')
    if digest(original['rows'])!=original['rank_sha256']:raise ValueError('Correction rank matrix changed')
    baseline=read(args.prior/'fusion-baseline-ce.json.gz')
    ce={(r['dataset'],r['qid']):r for r in baseline['rows']}
    lookup={(r['dataset'],r['qid']):i for i,r in enumerate(meta['queries']) if r['dataset']!='reteco'}
    q0=unit(np.load(args.prior/'merged-vectors/vectors-frozen.npy').astype(np.float64))
    vectors={};errors=[];geometry=[]
    for seed in SEEDS:
        kl=unit(np.load(args.prior/f'merged-vectors/vectors-kl_guard_s{seed}.npy').astype(np.float64))
        dense=unit(np.load(args.experiment/f'seed{seed}/vectors-dense_ndcg_guard_e8.npy').astype(np.float64))
        fused=unit(np.load(args.experiment/f'seed{seed}/vectors-fusion_ndcg_guard_e8.npy').astype(np.float64))
        values=(kl,dense,fused,match(q0,kl,fused),match(q0,dense,fused),match(q0,fused,kl))
        for name,value in zip(ARMS,values):vectors[name,seed]=value
        for name,target in [('kl_at_fusion_radius',fused),('dense_at_fusion_radius',fused),('fusion_at_kl_radius',kl)]:
            errors.append(float(np.max(np.abs(np.sum(q0*vectors[name,seed],axis=1)-np.sum(q0*target,axis=1)))))
        selected=list(lookup.values())
        geometry.append({'seed':seed,**{name:float(np.linalg.norm(value[selected]-q0[selected],axis=1).mean())
                                       for name,value in zip(ARMS,values)}})
    if max(errors)>1e-11:raise ValueError('Angular radii did not match')
    corpora={}
    for dataset in ('musique','multihop_news'):
        folder=args.prior/dataset
        with (folder/'data/track1_tempo'/dataset/'documents.jsonl').open(encoding='utf-8') as stream:
            ids=[json.loads(line)['id'] for line in stream]
        corpora[dataset]=({d:i for i,d in enumerate(ids)},np.load(folder/'emb'/f'doc_emb_mxbai_{len(ids)}.npy',mmap_mode='r'))
    output=[];matches=0
    for row in original['rows']:
        key=row['dataset'],row['qid'];index=lookup[key];ids=row['candidate_ids'];book,matrix=corpora[row['dataset']]
        docs=np.asarray(matrix[[book[d] for d in ids]],dtype=np.float64)
        scores=norm([d['score'] for d in ce[key]['documents']],'z')
        ranks={}
        for name in ('frozen',*ARMS):
            for seed in SEEDS:
                query=q0[index] if name=='frozen' else vectors[name,seed][index]
                final=norm(docs@query,'z')+scores
                order=[ids[i] for i in sorted(range(100),key=lambda i:-final[i])]
                ranks[f'{name}_s{seed}']=order
                if name in ('frozen','kl_original','dense_original','fusion_original'):
                    previous=('frozen' if name=='frozen' else
                              {'kl_original':'kl_guard','dense_original':'dense_ndcg_guard','fusion_original':'fusion_ndcg_guard'}[name]
                              +f'_s{seed}__standard')
                    if order[:10]!=row['rankings'][previous][:10]:raise ValueError('An original top10 changed during the radius audit')
                    matches+=1
        output.append({k:row[k] for k in ('dataset','domain','qid')}|{'rankings':ranks})
    write(args.output,{'rows':output,'rank_sha256':digest(output),'role':'post-assessment exploratory development audit',
                       'original_rank_sha256':original['rank_sha256'],'geometry':geometry,'max_cosine_radius_error':max(errors),
                       'original_top10_order_matches':matches,'additional_neural_inputs':0,
                       'deployed_query_inputs':{'frozen':1,'original_corrections':2,'matched_radius_interventions':3}})
    print('Frozen matched-radius predictions',len(output),digest(output),flush=True)


def grade(args):
    from check_head_release import label_bank
    from ir_metrics import ndcg_at_k
    from query_seed_statistics import joint_effect
    bank=read(args.ranks)
    if digest(bank['rows'])!=bank['rank_sha256']:raise ValueError('Radius predictions changed')
    panels={}
    comparisons=[('fusion_original','kl_at_fusion_radius'),('fusion_original','dense_at_fusion_radius'),
                 ('kl_at_fusion_radius','kl_original'),('fusion_at_kl_radius','kl_original'),
                 ('fusion_original','frozen')]
    for dataset in ('musique','multihop_news'):
        rows=[r for r in bank['rows'] if r['dataset']==dataset];gold=label_bank(rows,None,args.external,dataset)
        scores=defaultdict(lambda:defaultdict(list));effects=defaultdict(lambda:defaultdict(lambda:defaultdict(list)))
        for row in rows:
            domain,qid=row['domain'],row['qid']
            values={a:np.array([ndcg_at_k(row['rankings'][f'{a}_s{s}'],gold[domain,qid],10) for s in SEEDS])
                    for a in ('frozen',*ARMS)}
            for a,v in values.items():scores[a][domain].append(v)
            for a,b in comparisons:effects[a+'_vs_'+b][domain][qid].append(values[a]-values[b])
        panels[dataset]={'queries':len(rows),'scores':{},'effects':{k:joint_effect(v) for k,v in effects.items()}}
        for name,groups in scores.items():
            vector=np.mean([np.mean(v,axis=0) for v in groups.values()],axis=0)
            panels[dataset]['scores'][name]={'mean':float(vector.mean()),'per_seed':vector.tolist()}
    write(args.output,{k:v for k,v in bank.items() if k!='rows'}|{'panels':panels})
    print(json.dumps({d:p['scores'] for d,p in panels.items()},indent=2),flush=True)


def main():
    cli=argparse.ArgumentParser(description=__doc__);subs=cli.add_subparsers(dest='command',required=True)
    rank=subs.add_parser('rank');rank.add_argument('--experiment',type=Path,required=True);rank.add_argument('--prior',type=Path,required=True)
    score=subs.add_parser('grade');score.add_argument('--ranks',type=Path,required=True);score.add_argument('--external',type=Path,required=True)
    for parser in (rank,score):parser.add_argument('--output',type=Path,required=True)
    args=cli.parse_args()
    if args.output.exists():cli.error('Use a fresh output')
    (freeze if args.command=='rank' else grade)(args)


if __name__=='__main__':main()
