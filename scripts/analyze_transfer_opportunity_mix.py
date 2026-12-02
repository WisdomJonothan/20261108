"""Descriptive decomposition of checkpoint transfer between fixed external populations."""
import argparse
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from check_head_release import label_bank
from conditional_residual_retrieval import file_sha, load, save
from evaluate_bright_full_pipeline import components, ndcg
from prepare_bright_full_pipeline import DOMAINS
from score_query_fusion_ce import digest


STRATA = ('no_evidence','head_only','deep_only','both')


def row(group, dense, gold, effect, corpus):
    head = bool(gold.intersection(dense[:10]))
    deep = bool(gold.intersection(dense[10:]))
    assert len(dense)==len(set(dense))==100 and (head or deep or abs(effect)<1e-12)
    return (group,int(head)+2*int(deep),effect,dict(corpus_sha256=corpus,positive_ids=sorted(gold)))


def collect(root, public):
    bright = load(public/'bright_full_pipeline_results_20261202.json.gz')
    graded = load(root/'experiments/bright-full-pipeline-20261202/graded-query-metrics.private.json.gz')
    assert digest(graded['rows'])==graded['sha256']
    targets = {(r['domain'],r['qid']):r for r in graded['rows']}
    samples = {'bright':[]}
    for domain in DOMAINS:
        path = public/f'bright_full_pipeline_{domain}_rankings_20261202.json.gz'
        assert file_sha(path)==bright['frozen_file_sha256'][domain]
        for r in load(path)['rows']:
            g = targets[domain,r['qid']]
            scores = g['ndcg10']
            samples['bright'].append(row(domain,r['ranks']['adapted/dense'],set(g['positive_ids']),
                scores['adapted/tuned_fusion']-scores['adapted/zero_fusion'],g['corpus_sha256']))
    prior = load(public/'boundary_multihop_replication_results_20261203.json.gz')
    orig = json.loads((public/'probe_bge_confirmation_lock_20261202.json').read_text())
    reference = {'bright':bright['full']['contrasts']['ce_tuning_with_adapted_queries']['delta']}
    for name,filename in [('musique','musique-dev.jsonl'),('multihop_news','news-queries.json')]:
        external = root/'data/external_evidence_20261129'
        assert file_sha(external/filename)==orig['datasets'][name]['source_sha256']
        ranks = load(public/f'boundary_replication_{name}_rankings_20261203.json.gz')
        assert ranks['sha256']==digest(ranks['rows'])==prior['datasets'][name]['predictions_sha256']
        gold = label_bank(ranks['rows'],None,external,name)
        samples[name] = []
        for r in ranks['rows']:
            g = gold[r['domain'],r['qid']]
            effect = ndcg(r['ranks']['tuned'],g)-ndcg(r['ranks']['zero'],g)
            samples[name].append(row(r['domain'],r['dense'],g,effect,orig['datasets'][name]['fixed_corpus_sha256']))
        reference[name]=prior['datasets'][name]['paired_inference']['estimates']['ndcg10_delta']['point']
    return samples,reference


def moments(rows, rng, draws=5000, shared=False):
    groups = sorted({r[0] for r in rows})
    strata = np.array([r[1] for r in rows])
    delta = np.array([r[2] for r in rows])
    indicator = np.eye(4)[strata]
    data = np.column_stack((indicator,indicator*delta[:,None]))
    indices = [np.array([i for i,r in enumerate(rows) if r[0]==g]) for g in groups]
    parts = [data[ix] for ix in indices]
    cluster = components([r[3] for r in rows])
    n = int(cluster.max()+1)
    point = np.mean([g.mean(axis=0) for g in parts],axis=0)
    samples,accepted,attempts = [],0,0
    while accepted<draws:
        batch = np.zeros((64,8))
        valid = np.ones(64,dtype=bool)
        if shared:
            ids = rng.integers(0,n,size=(64,n))
            multiplicity = np.zeros((64,n),dtype=int)
            np.add.at(multiplicity,(np.arange(64)[:,None],ids),1)
            for ix,g in zip(indices,parts,strict=True):
                weights = multiplicity[:,cluster[ix]]
                mass = weights.sum(axis=1)
                valid &= mass>0
                batch += (weights@g)/np.maximum(mass,1)[:,None]/len(parts)
        else:
            for g in parts:
                idx = rng.integers(0,len(g),size=(64,len(g)))
                batch += g[idx].mean(axis=1)/len(parts)
        good = batch[valid & (batch[:,:4][:,point[:4]>0]>0).all(axis=1)]
        samples.append(good)
        attempts += len(batch)
        accepted += len(good)
    return point,np.concatenate(samples)[:draws],dict(questions=len(rows),groups=groups,
        counts=dict(zip(STRATA,np.bincount(strata,minlength=4).tolist(),strict=True)),
        observed_weight=dict(zip(STRATA,point[:4].tolist(),strict=True)),
        conditional_mean={k:float(y/p) if p else None for k,p,y in zip(STRATA,point[:4],point[4:],strict=True)},
        total_effect=float(point[4:].sum()),draws=draws,bootstrap_attempts=attempts,
        accepted_before_trimming=accepted,acceptance_fraction=accepted/attempts,shared_components=n)


def decompose(first,second):
    p0,s0 = first[...,:4], first[...,4:]
    p1,s1 = second[...,:4], second[...,4:]
    m0 = np.divide(s0,p0,out=np.zeros_like(s0),where=p0>0)
    m1 = np.divide(s1,p1,out=np.zeros_like(s1),where=p1>0)
    common = (p0>0)&(p1>0)
    mix = (common*(p1-p0)*(m1+m0)/2).sum(axis=-1)
    within = (common*(p1+p0)*(m1-m0)/2).sum(axis=-1)
    unmatched = ((~common)*(s1-s0)).sum(axis=-1)
    gap = (s1-s0).sum(axis=-1)
    assert np.max(np.abs(mix+within+unmatched-gap))<1e-12
    return np.stack((gap,mix,within,unmatched),axis=-1)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--root',type=Path,default=Path('D:/RETECO'))
    cli.add_argument('--public',type=Path,default=Path(__file__).resolve().parents[1]/'results/analysis')
    cli.add_argument('--output',type=Path,required=True)
    a = cli.parse_args()
    start,cpu = perf_counter(),process_time()
    samples,reference = collect(a.root,a.public)
    rng = np.random.default_rng(20261203)
    parts = {k:moments(rows,rng) for k,rows in samples.items()}
    cluster_rng = np.random.default_rng(20261204)
    clustered = {k:moments(rows,cluster_rng,shared=True) for k,rows in samples.items()}
    for k,(_,_,report) in parts.items():
        assert abs(report['total_effect']-reference[k])<1e-12
    contrasts = {}
    for k in ('musique','multihop_news'):
        point = decompose(parts['bright'][0],parts[k][0])
        draws = decompose(parts['bright'][1],parts[k][1])
        cluster_draws = decompose(clustered['bright'][1],clustered[k][1])
        contrasts[k+'_minus_bright'] = {name:dict(point=float(point[j]),query_ci95=np.quantile(draws[:,j],[.025,.975]).tolist(),
            shared_support_ci95=np.quantile(cluster_draws[:,j],[.025,.975]).tolist())
            for j,name in enumerate(('effect_difference','composition_on_common_support','within_stratum_on_common_support','unmatched'))}
    result = dict(scope='Retrospective composition analysis; same adapted retrieval checkpoint, original candidate pool and two matched CE checkpoints',
        strata=STRATA,datasets={k:v[2] for k,v in parts.items()},contrasts=contrasts,
        component_sensitivity_acceptance={k:v[2]['acceptance_fraction'] for k,v in clustered.items()},
        cost=dict(wall_seconds=perf_counter()-start,process_cpu_seconds=process_time()-cpu,
                  new_model_inputs=0,input_tokens=0,paid_api_requests=0,gpu_hours=0))
    save(a.output,result)
    print(json.dumps(contrasts,indent=2))


if __name__=='__main__':
    main()
