"""Check for candidate signal beneath the joint prompt's absolute abstention gate."""

import argparse
from collections import defaultdict
from math import log
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.metrics import roc_auc_score

from analyze_bright_boundary_transfer import paired_intervals
from audit_joint_evidence_labels import ARMS, freeze_rankings
from audit_retained_evidence_pair import key
from conditional_residual_retrieval import file_sha, load as read_gzip, save
from ir_metrics import ndcg_at_k
from official.scorer import load_qrels
from score_anchor_inference import load


def margin(pair):
    return min(log(max(v['challenger'],1e-30))-log(max(v['incumbent'],1e-30)) for v in pair.values())


def select(rows, prior):
    reference = freeze_rankings(rows,{key(r):r for r in prior})
    populations = defaultdict(list)
    for row in rows:
        populations[row['panel'],row['domain']].append(row)
    outputs = {}
    for group in populations.values():
        quota = sum(reference[key(r)]['direct'] != r['current'] for r in group)
        for row in group:
            outputs[key(row)] = {a:reference[key(row)][a] for a in ('current','direct')}
        for arm in ARMS:
            offers = [max(zip(map(margin,row[arm]),row['offers'],strict=True),key=lambda x:x[0]) for row in group]
            selected = set(sorted(range(len(group)),key=lambda i:-offers[i][0])[:quota])
            for i,row in enumerate(group):
                order = row['current'].copy()
                if i in selected:
                    order[7] = offers[i][1]
                outputs[key(row)][arm] = order
    return outputs


def measure(rows, outcomes, qrels, prior):
    stats, groups, clusters = [], defaultdict(list), []
    arms = ('current','direct',*ARMS)
    pair_truth, pair_scores = [], defaultdict(list)
    for i,row in enumerate(rows):
        d,q = key(row)
        label = qrels[d][q]
        incumbent = row['current'][7]
        selected = outcomes[d,q]
        scores = {arm:ndcg_at_k(order,label) for arm,order in selected.items()}
        paid = {arm:order!=row['current'] for arm,order in selected.items()}
        stats.append(dict(domain=d,qid=q,scores=scores,changed=paid,rankings=selected))
        groups[d].append(i)
        clusters.append(dict(corpus_sha256=d,positive_ids=['family:'+q.rsplit('_',1)[0], *('doc:'+doc for doc in sorted(label))]))
        for slot, challenger in enumerate(row['offers']):
            signed = int(challenger in label)-int(incumbent in label)
            if not signed:
                continue
            pair_truth.append(signed>0)
            for arm in ARMS:
                pair_scores[arm].append(margin(row[arm][slot]))
            pair_scores['direct'].append(margin(prior[d,q]['direct'][slot]))
    domains = sorted(groups)
    indices = [np.asarray(groups[d]) for d in domains]
    tests = [('split_both',b) for b in ('four','split_neither','direct','current')]
    values = np.asarray([[r['scores'][a]-r['scores'][b] for a,b in tests] for r in stats])
    scores = {a:float(np.mean([np.mean([stats[i]['scores'][a] for i in ix]) for ix in indices])) for a in arms}
    edits = {a:dict(changed=sum(r['changed'][a] for r in stats), helpful=sum(r['scores'][a]>r['scores']['current']+1e-12 for r in stats),
                    harmful=sum(r['scores'][a]<r['scores']['current']-1e-12 for r in stats)) for a in arms}
    paired = paired_intervals(clusters,indices,values,domains,[f'{a}_vs_{b}' for a,b in tests])
    return {'scores':scores,'edits':edits,'paired':paired,'unequal_pairs':len(pair_truth),
            'conditional_auc':{a:roc_auc_score(pair_truth,r) for a,r in pair_scores.items()},'rows':stats}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('predictions','baseline','data-root','output'):
        parser.add_argument(f'--{name}',type=Path,required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Use a fresh diagnostic output')
    clock = perf_counter()
    run, old = load(args.predictions),read_gzip(args.baseline)
    rows = run['rows']
    prior = {key(r):r for r in old['rows']}
    if {key(r) for r in rows}!=prior.keys() or any(prior[key(r)]['offers']!=r['offers'] for r in rows):
        raise ValueError('Use the two original readings of the same four offers')
    outcomes = select(rows,old['rows'])
    sources = {r['domain']:args.data_root/r['domain']/'qrels_train.txt' for r in rows}
    qrels = {d:load_qrels(p) for d,p in sources.items()}
    results = {name:measure([r for r in rows if r['panel']==name or name=='pooled'],outcomes,qrels,prior)
               for name in ('reserve-109','reserve-242','pooled')}
    save(args.output,dict(results=results,scope='Post-hoc diagnostic with original direct edit counts',
                          prediction_sha256=file_sha(args.predictions),direct_sha256=file_sha(args.baseline),
                          qrels_sha256={d:file_sha(p) for d,p in sources.items()},cpu_seconds=perf_counter()-clock,
                          model_calls=0,prompt_tokens=0,gpu_seconds=0,api_cost=0))


if __name__ == '__main__':
    main()
