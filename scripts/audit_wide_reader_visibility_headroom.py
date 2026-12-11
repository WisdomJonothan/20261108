"""Measure one protected admission's judged ceiling by excerpt visibility."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from analyze_bright_boundary_transfer import paired_intervals
from audit_consensus_promotion import promote
from conditional_residual_retrieval import file_sha, load, save
from ir_metrics import ndcg_at_k
from official.scorer import load_qrels
from replay_incumbent_evidence import key


STATES = ('displayed','alternative_window','no_matching_window','no_grounded_event_annotation','all_missed')
FIRST_POSITIONS = (2,8)


def audit(args):
    frozen = load(args.predictions)
    trace = load(args.visibility)
    cached_result = load(args.scored)
    prediction_hash = file_sha(args.predictions)
    if (trace['sources'].get(args.predictions.name)!=prediction_hash or cached_result['prediction_sha256']!=prediction_hash
            or trace['sources'].get(args.scored.name)!=file_sha(args.scored)):
        raise ValueError('Use the published excerpts and fixed baseline ranks')
    by_query = defaultdict(lambda:defaultdict(list))
    for row in trace['rows']:
        if row['stage']=='missed_both':
            by_query[key(row)][row['event_state']].append(row['docid'])
    paths = {d:args.data_root/d/'qrels_train.txt' for d in sorted({r['domain'] for r in frozen['rows']})}
    labels_hash = {d:file_sha(p) for d,p in paths.items()}
    if labels_hash != cached_result['labels']:
        raise ValueError('Use the same TRAIN relevance judgments as the fixed baseline')
    labels = {d:load_qrels(p) for d,p in paths.items()}
    rows, clusters, groups = [], [], defaultdict(list)
    for i,row in enumerate(frozen['rows']):
        d,q = key(row)
        base = row['rankings']['direct']
        positive = labels[d][q]
        original = ndcg_at_k(base,positive)
        candidates = by_query[d,q]
        if any(doc not in positive or doc not in row['docs'][14:] for docs in candidates.values() for doc in docs):
            raise ValueError(f'Unexpected evidence candidates on {d}/{q}')
        by_rank = {}
        for first in FIRST_POSITIONS:
            gains = {state:max(0.,max((ndcg_at_k(promote(base,doc,target-1),positive)-original
                                      for doc in candidates[state] if doc not in base for target in range(first,11)),default=0.))
                     for state in STATES[:-1]}
            by_rank[str(first)] = gains | {'all_missed':max(gains.values())}
        rows.append(dict(domain=d,qid=q,gains=by_rank))
        groups[d].append(i)
        clusters.append(dict(corpus_sha256=d,positive_ids=['family:'+q.rsplit('_',1)[0],*('doc:'+doc for doc in sorted(positive))]))
    indices = [np.asarray(g) for g in groups.values()]
    macro, by_domain, nonzero = {}, {}, {}
    values, names = [], []
    for first in FIRST_POSITIONS:
        r = str(first)
        original_values = np.asarray([[x['gains'][r][s] for s in STATES] for x in rows])
        by_domain[r] = {d:dict(zip(STATES,original_values[g].mean(axis=0).tolist(),strict=True))
                        for d,g in zip(groups,indices,strict=True)}
        macro[r] = dict(zip(STATES,np.mean([original_values[g].mean(axis=0) for g in indices],axis=0).tolist(),strict=True))
        nonzero[r] = dict(zip(STATES,np.count_nonzero(original_values>1e-12,axis=0).tolist(),strict=True))
        names.extend(f'{r}/{s}' for s in STATES)
        values.append(original_values)
    intervals = paired_intervals(clusters,indices,np.column_stack(values),list(groups),names)
    save(args.output,dict(macro=macro,by_domain=by_domain,nonzero_queries=nonzero,intervals=intervals,rows=rows,
                          labels_sha256=labels_hash,sources={p.name:file_sha(p) for p in (args.predictions,args.visibility,args.scored)},
                          model_calls=0,input_tokens=0,gpu_seconds=0,paid_api_calls=0))
    print(macro,flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('predictions','scored','visibility','data-root','output'):
        cli.add_argument('--'+name,type=Path,required=True)
    args = cli.parse_args()
    if args.output.exists():
        cli.error('Use a fresh output path')
    audit(args)


if __name__=='__main__':
    main()
