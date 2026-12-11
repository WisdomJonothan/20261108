"""Attribute the published RETECO first-place exchange without changing any rankings."""

import argparse
from collections import Counter, defaultdict
import json
from math import fsum, log2
from pathlib import Path
from statistics import mean
from time import perf_counter, process_time

import numpy as np

from analyze_bright_boundary_transfer import paired_intervals
from audit_swap_step_coverage import coverage
from conditional_residual_retrieval import file_sha, save
from coverage_cf_bound import read_steps
from ir_metrics import ndcg_at_k
from official.scorer import load_qrels


STRATA = ('promote_judged_positive','displace_judged_positive','both_judged_positive','neither_judged_positive')


def paired(rows, fields, extra_weights=False):
    domain_idx = defaultdict(list)
    for i,r in enumerate(rows):
        domain_idx[r['domain']].append(i)
    names = list(domain_idx)
    groups = [np.asarray(v) for v in domain_idx.values()]
    values = np.asarray([[r[f] for f in fields] for r in rows])
    nearby = [r['cluster'] for r in rows]
    if extra_weights:
        scales = np.asarray([len(names)*len(domain_idx[r['domain']])/len(rows) for r in rows])
        values = np.column_stack((values,values[:,0]*scales,values[:,0]*(1-scales)))
        fields = (*fields,'query_weighted_ndcg','domain_minus_query')
    return paired_intervals(nearby,groups,values,names,fields)


def audit(case, source, root):
    archived = json.loads(source.read_text(encoding='utf-8'))
    selected = archived['selected']
    expected = {'dev':519,'train':186}[case]
    if selected!='verified_0.5' or len(archived['per_query'])!=expected:
        raise ValueError('Unexpected original first-place policy or query count')
    domains = Counter(r['domain'] for r in archived['per_query'])
    qrels = {d:root/d/f'qrels_{case}.txt' for d in domains}
    step_paths = {d:root/d/f'qrels_steps_{case}.txt' for d in domains}
    labels = {d:load_qrels(p) for d,p in qrels.items()}
    steps = {d:read_steps(p) for d,p in step_paths.items()}
    result = []
    by_domain = defaultdict(list)
    for raw in archived['per_query']:
        d,q = raw['domain'],raw['qid']
        gold = labels[d][q]
        before,after = (raw['rankings'][m] for m in ('candidate',selected))
        if len(before)!=10 or len(set(before))!=10 or set(before)!=set(after):
            raise ValueError('The published head policy must keep the same ten documents')
        new_index = before.index(after[0])
        swapped = before.copy()
        swapped[0],swapped[new_index] = swapped[new_index],swapped[0]
        if new_index>4 or swapped!=after:
            raise ValueError('The output is not the published two-position exchange')
        original, final = ndcg_at_k(before,gold),ndcg_at_k(after,gold)
        if any(abs(actual-raw['scores'][m])>1e-12 for actual,m in ((original,'candidate'),(final,selected))):
            raise ValueError('Replaying published scores failed')
        head_delta = int(after[0] in gold)-int(before[0] in gold)
        ideal = fsum(1/log2(i+2) for i in range(min(10,len(gold)))) or 1.
        delta = final-original
        if abs(delta-head_delta*(1-1/log2(new_index+2))/ideal)>1e-12:
            raise ValueError('The binary nDCG change must equal the discounted head exchange')
        tag = None
        if new_index:
            tag = STRATA[0] if head_delta>0 else STRATA[1] if head_delta<0 else (
                STRATA[2] if before[0] in gold else STRATA[3])
        step_gold = steps[d].get(q,{})
        record = dict(domain=d,qid=q,original_first=before[0],final_first=after[0],
                      nominee_previous_rank=new_index+1,swap_type=tag,ndcg=delta,head_positive=head_delta,
                      annotated_steps=len(step_gold),cluster=dict(corpus_sha256=d,
                          positive_ids=['family:'+q.rsplit('_',1)[0],*('doc:'+doc for doc in sorted(gold))]))
        if step_gold:
            for k in (1,3,10):
                a,b = coverage(before[:k],step_gold),coverage(after[:k],step_gold)
                record[f'step_coverage_at_{k}'] = (len(b)-len(a))/len(step_gold)
        by_domain[d].append(record)
        result.append(record)
    annotated = [r for r in result if r['annotated_steps']]
    headline = paired(result,('ndcg','head_positive'),extra_weights=True)
    step_intervals = paired(annotated,('step_coverage_at_1','step_coverage_at_3','step_coverage_at_10'))
    original_point = archived['fixed_choice_against_consensus']['point']
    if abs(headline['estimates']['ndcg']['point']-original_point)>1e-12:
        raise ValueError('Published domain-macro point estimate changed')
    differences = {}
    for d,rows in by_domain.items():
        mean_delta = mean(r['ndcg'] for r in rows)
        differences[d] = dict(n=len(rows),ndcg=mean_delta,
                              domain_minus_query_contribution=mean_delta*(1/len(domains)-len(rows)/expected),
                              swap_types=dict(Counter(r['swap_type'] for r in rows if r['swap_type'])))
    swaps = sum(r['swap_type'] is not None for r in result)
    types = {tag:dict(n=sum(r['swap_type']==tag for r in result),
                      within_domain_discounted_contribution=fsum(r['ndcg']/domains[r['domain']]/len(domains)
                                                                for r in result if r['swap_type']==tag)) for tag in STRATA}
    documented = sum(r['step_coverage_at_10'] != 0 for r in annotated)
    if documented:
        raise ValueError('Top-ten step coverage must be identical under a fixed-membership exchange')
    return dict(n=expected,annotated=len(annotated),swaps=swaps,swap_types=types,headline=headline,
                step_intervals=step_intervals,per_domain=differences,source_sha256=file_sha(source),
                label_sha256={d:{'binary':file_sha(qrels[d]),'steps':file_sha(step_paths[d])} for d in domains},
                rows=[{k:v for k,v in r.items() if k!='cluster'} for r in result])


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('dev','train','data-root','output'):
        cli.add_argument('--'+name,type=Path,required=True)
    args = cli.parse_args()
    if args.output.exists():
        cli.error('Use a fresh output path')
    start,cpu = perf_counter(),process_time()
    dev,train = (audit(case,getattr(args,case),args.data_root) for case in ('dev','train'))
    save(args.output,dict(dev=dev,train=train,scope='fixed published policy audit; no tuning on development',
                          cost=dict(wall_seconds=perf_counter()-start,cpu_seconds=process_time()-cpu,
                                    gpu_seconds=0,model_calls=0,input_tokens=0,paid_api_calls=0)))
    for name,report in (('dev',dev),('train',train)):
        print(name,{k:v['point'] for k,v in report['headline']['estimates'].items()},report['swap_types'],flush=True)


if __name__=='__main__':
    main()
