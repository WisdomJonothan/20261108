"""Diagnose domain-excluded query corrections on the original fitting pools.

The CE has prior RETECO training exposure. This measures the held-domain
query-adaptation component with that fixed CE, not a fully domain-held stack.
"""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from fuse_scores import norm
from ir_metrics import ndcg_at_k
from query_seed_statistics import joint_effect
from replay_query_fusion_objectives import OLD, NEW, MODELS, SEEDS, RULES, digest, read, write, rank_positions


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('experiment','prior','prepared','output'):
        cli.add_argument('--'+name,type=Path,required=True)
    args = cli.parse_args()
    if args.output.exists():cli.error('Use a fresh output')
    started = perf_counter()
    prepared = read(args.prepared/'prepared.json.gz')
    meta = read(args.prior/'merged-vectors/summary.json')
    target_meta = read(args.experiment/'targets/fusion-targets.json')
    if prepared['fit_sha256'] != target_meta['fit_sha256'] or prepared['query_sha256'] != meta['query_sha256']:
        raise ValueError('Fitting/query populations differ')
    lookup = {(r['domain'],r['qid']):i for i,r in enumerate(meta['queries']) if r['dataset']=='reteco'}
    chosen = [lookup[r['domain'],r['qid']] for r in prepared['fit_rows']]
    with np.load(args.prepared/'fitting-vectors.npz',allow_pickle=False) as data:
        documents = data['vectors'].astype(np.float64)
        gold = data['positives']
        steps = data['steps']
    with np.load(args.experiment/'targets/fusion-targets.npz',allow_pickle=False) as data:
        positions,ce = data['positions'],data['ce_zscores']
    document100 = np.take_along_axis(documents,positions[:,:,None],axis=1)
    frozen = np.load(args.prior/'merged-vectors/vectors-frozen.npy')[chosen].astype(np.float64)
    original = np.einsum('qnd,qd->qn',document100,frozen)
    query_scores = {'frozen':[original]*3}
    for model in MODELS:
        query_scores[model] = []
        for seed in SEEDS:
            path = (args.prior/f'merged-vectors/vectors-{model}_s{seed}.npy' if model in OLD else
                    args.experiment/f'seed{seed}/vectors-{model}_e8.npy')
            vectors = np.load(path)[chosen].astype(np.float64)
            query_scores[model].append(np.einsum('qnd,qd->qn',document100,vectors))
    keys = ['frozen',*[m+'__'+r for m in MODELS for r in RULES]]
    all_values = {metric:defaultdict(list) for metric in ('ndcg10','step10')}
    rows = []
    for index,row in enumerate(prepared['fit_rows']):
        candidate = [row['candidate_ids'][i] for i in positions[index]]
        labels = {d for d,yes in zip(row['candidate_ids'],gold[index]) if yes}
        support = steps[index][steps[index].any(axis=1)]
        values = {metric:{} for metric in all_values}
        source = row['qid'].rsplit('_',1)[0]
        for key in keys:
            model,rule = ('frozen','standard') if key=='frozen' else key.split('__')
            ndcgs,coverage = [],[]
            for j in range(3):
                dense = query_scores[model][j][index]
                if rule=='standard':score=norm(dense,'z')+ce[index]
                elif rule=='reference_variance':score=(dense-dense.mean())/original[index].std()+ce[index]
                else:score=1/(60+rank_positions(dense))+1/(60+rank_positions(ce[index]))
                order = sorted(range(100),key=lambda i:-score[i])
                ndcgs.append(ndcg_at_k([candidate[i] for i in order],labels,10))
                coverage.append(float(support[:,positions[index,order[:10]]].any(axis=1).mean()) if len(support) else None)
            values['ndcg10'][key] = ndcgs
            values['step10'][key] = coverage
        rows.append({'domain':row['domain'],'qid':row['qid'],'source':source,'values':values})
    scores,contrasts = {},{}
    primary='fusion_ndcg_guard__standard'
    pairs=[(m+'__'+r,'frozen') for m in MODELS for r in RULES]
    pairs += [(primary,k) for k in ['dense_ndcg_guard__standard','kl_guard__standard','kl_guard__reference_variance','kl_guard__rrf60']]
    for metric in all_values:
        scores[metric] = {}
        for key in keys:
            groups=defaultdict(list)
            for row in rows:
                values=row['values'][metric][key]
                if values[0] is not None:groups[row['domain']].append(values)
            vector=np.mean([np.mean(v,axis=0) for v in groups.values()],axis=0)
            scores[metric][key]={'mean':float(vector.mean()),'per_seed':vector.tolist(),
                                'queries':sum(len(v) for v in groups.values()),'domains':len(groups)}
        contrasts[metric]={}
        for a,b in pairs:
            groups=defaultdict(lambda:defaultdict(list))
            for row in rows:
                first,second=row['values'][metric][a],row['values'][metric][b]
                if first[0] is not None:
                    groups[row['domain']][row['source']].append(np.asarray(first)-second)
            contrasts[metric][a+'_vs_'+b]=joint_effect(groups)
    output={'role':__doc__,'query_sha256':prepared['query_sha256'],'fit_sha256':prepared['fit_sha256'],
            'query_score_sha256':digest(rows),'scores':scores,'effects':contrasts,
            'seconds':perf_counter()-started,'additional_neural_inputs':0,'queries':len(rows),
            'ce_targets_sha256':target_meta['target_file_sha256']}
    write(args.output,output)
    print(json.dumps({m:{k:round(v['mean'],6) for k,v in models.items() if k=='frozen' or k.endswith('__standard')}
                      for m,models in scores.items()},indent=2),flush=True)


if __name__=='__main__':
    main()
