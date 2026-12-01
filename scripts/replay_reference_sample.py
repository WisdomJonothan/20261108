"""Estimate reference-pool score scales at a fixed 100-document CE budget."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from audit_candidate_evidence_flow import read
from check_head_release import label_bank
from ir_metrics import ndcg_at_k
from query_seed_statistics import joint_effect


def ranking(pool, dense, ce, ds, cs):
    def score(d):
        return (dense[d]/ds if ds else 0.) + (ce[d]/cs if cs else 0.)
    return sorted(pool, key=score, reverse=True)


def run_row(row, cache, baseline, arm, gold):
    reference = row['candidate_sets']['frozen']
    adapted = row['candidate_sets'][arm]
    head = adapted[:90]
    remaining = [d for d in reference if d not in head]
    sampled = sorted(remaining, key=lambda d: sha256(
        json.dumps(['reference-sample-v1',row['dataset'],row['qid'],d]).encode()).digest())[:10]
    pool = list(dict.fromkeys(head + sampled + adapted))[:100]
    assert len(reference)==len(set(pool))==100 and len(remaining)>=10
    ce = {d:record['score'] for d,record in cache.items()}
    dense = dict(zip(row['docs'],row['dense_scores'][arm]))
    overlap = [d for d in head if d in reference]
    weight = len(remaining)/len(sampled)
    values = np.array([ce[d] for d in overlap+sampled])
    weights = np.array([1.]*len(overlap)+[weight]*len(sampled))
    assert np.isclose(weights.sum(),100)
    mean = np.average(values,weights=weights)
    est = np.sqrt(np.average((values-mean)**2,weights=weights))
    dr, cr = (np.std([scores[d] for d in reference]) for scores in (dense,ce))
    dp, cp = (np.std([scores[d] for d in pool]) for scores in (dense,ce))
    settings = dict(ordinary=(dp,cp), dense_only=(dr,cp), ce_only=(dp,est),
                    sampled_reference=(dr,est), exact_reference=(dr,cr))
    out = {k:ndcg_at_k(ranking(pool,dense,ce,*scale),gold,10) for k,scale in settings.items()}
    out['joint']=ndcg_at_k(baseline[arm+'__joint'],gold,10)
    for k in ('ordinary','joint','exact_reference'):
        out['sampled_minus_'+k] = out['sampled_reference']-out[k]
    out['relative_ce_sd_error']=abs(est-cr)/cr if cr else 0.
    lengths=[n for d in pool for n in cache[d]['window_input_lengths']]
    out.update(windows=len(lengths), tokens=sum(lengths), batches=(len(lengths)+31)//32)
    return out


def block(folder,external):
    inputs=read(folder/'fusion-inputs.private.json.gz')
    ce=read(folder/'fusion-ce.json.gz')
    ranks=read(folder/'fusion-ranks.json.gz')
    assert ranks['ce_row_sha256']==ce['row_sha256'] and inputs['query_sha256']==ce['query_sha256']==ranks['query_sha256']
    def key(row):
        return row['dataset'],row['domain'],row['qid']
    book={key(r): dict(zip(r['docs'],r['documents'])) for r in ce['rows']}
    baseline={key(r):r['rankings'] for r in ranks['rows']}
    result={}
    for dataset in ('musique','multihop_news'):
        rows=[r for r in inputs['rows'] if r['dataset']==dataset]
        gold=label_bank(rows,None,external,dataset)
        stats=defaultdict(lambda:defaultdict(lambda:defaultdict(list)))
        for row in rows:
            _,domain,qid=key(row)
            for budget in (8,24):
                values=[run_row(row,book[key(row)],baseline[key(row)],f'large_e{budget}_s{seed}',gold[domain,qid])
                        for seed in (431,432,433)]
                for k in values[0]:
                    stats[f'{budget}/{k}'][domain][qid].append([v[k] for v in values])
        result[dataset]={k:joint_effect(groups) for k,groups in stats.items()}
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    start=perf_counter()
    folder=args.root/'experiments/query-data-coverage-20261130'
    panels={label:block(study,args.root/'data/external_evidence_20261129') for label,study in
            [('previous96_32',folder),('previous48_32',folder/'confirmation')]}
    passed=all(v['8/sampled_minus_'+control]['point']>0 for b in panels.values()
               for v in b.values() for control in ('ordinary','joint'))
    args.output.write_text(json.dumps(dict(panels=panels,advance=passed,replay_seconds=perf_counter()-start,
                                           new_neural_calls=0),indent=2)+'\n',encoding='utf-8')
