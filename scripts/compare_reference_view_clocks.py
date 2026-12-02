"""Summarize paired resident-GPU timings and decision changes for the two 4B schedules."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from audit_official_consensus_compute import identity
from conditional_residual_retrieval import load, save
from eval_evidence_reasoner import select_evidence_pool
from predict_maintained_consensus import archived_dev, compute_reference, predict


def compare(public, measurements):
    record = load(measurements)
    heads = {identity(r):r for r in archived_dev(public)}
    model = json.loads((public / 'maintained_reference_model_20261203.json').read_text(encoding='utf8'))
    pairs = defaultdict(lambda: defaultdict(list))
    for run in record['measures']:
        pairs[identity(run)][run['policy']].append(run)
    assert len(pairs) == 13 and len(record['measures']) == 52
    rows = []
    for key, arms in pairs.items():
        head = heads[key]
        judged, refs, totals = {}, {}, {}
        for arm in ('full', 'reuse'):
            a, b = arms[arm]
            assert a['scores'] == b['scores'] and a['cost'] == b['cost']
            docs = a['docs']
            assert docs == head['docs'][:30] == b['docs']
            views = {k:dict(zip(docs, scores, strict=True)) for k,scores in a['scores'].items()}
            ref = compute_reference(docs, views, model)
            refs[arm] = ref
            pool = select_evidence_pool(head['docs'], ref, [head['pointwise_8b'],head['yuanbao']],2)
            judged[arm] = predict(head | {'reference':ref}) if set(pool)==head['observations'].keys() else None
            totals[arm] = dict(mean_seconds=(a['seconds']+b['seconds'])/2, cost=a['cost'],
                               peak_allocated_mib=max(x['peak_allocated_mib'] for x in (a,b)),
                               peak_reserved_mib=max(x['peak_reserved_mib'] for x in (a,b)))
        live_drift = [abs(f-r) for view in ('temporal','dispersed')
                      for f,r in zip(arms['full'][0]['scores'][view],arms['reuse'][0]['scores'][view],strict=True)]
        both = all(x is not None for x in judged.values())
        rows.append(dict(domain=key[0], qid=key[1], schedules=totals, reference_agrees=refs['full']==refs['reuse'],
                         reference_matches_archive={k:ref==head['reference'] for k,ref in refs.items()},
                         max_score_difference=max(live_drift), unequal_scores=sum(v!=0 for v in live_drift),
                         replayable={k:v is not None for k,v in judged.items()},
                         final_agrees=(judged['full']==judged['reuse']) if both else None))
    summary = {}
    for arm in ('full','reuse'):
        clocks = [r['schedules'][arm]['mean_seconds'] for r in rows]
        summary[arm] = dict(mean_seconds=np.mean(clocks),median_seconds=np.median(clocks),
            p95_seconds=np.quantile(clocks,.95),queries_per_second=1/np.mean(clocks),
            gpu_hours_per_1000=np.mean(clocks)/3.6,per_query={
                item:np.mean([r['schedules'][arm]['cost'][item] for r in rows])
                for item in ('forwards','prompts','real_tokens','padded_tokens')},
            peak_allocated_mib=max(r['schedules'][arm]['peak_allocated_mib'] for r in rows),
            peak_reserved_mib=max(r['schedules'][arm]['peak_reserved_mib'] for r in rows))
    summary['reference_agreement'] = sum(r['reference_agrees'] for r in rows)
    summary['evaluated_heads'] = sum(r['final_agrees'] is not None for r in rows)
    summary['equal_evaluated_heads'] = sum(r['final_agrees'] is True for r in rows)
    return dict(summary=summary, per_query=rows, hardware_traces=record,
                scope='One preselected query in each native domain, two warm timings per schedule. Upstream features and downstream grades archived. Evaluation uses no qrels.')


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--measurements', type=Path, required=True)
    parser.add_argument('--public', type=Path, default=Path(__file__).resolve().parents[1]/'results/analysis')
    args=parser.parse_args()
    result=compare(args.public,args.measurements)
    save(args.public/'reference_view_clock_20261203.json.gz',result)
    print(result['summary'])
