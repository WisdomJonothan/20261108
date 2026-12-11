"""Measure the headroom of each gate in the released first-place exchange."""

import argparse
from collections import defaultdict
from math import fsum, log2
from pathlib import Path
from statistics import mean
from time import perf_counter, process_time

import numpy as np

from analyze_bright_boundary_transfer import paired_intervals
from audit_official_consensus_compute import archived, identity, load as load_json
from conditional_residual_retrieval import file_sha, load, save
from ir_metrics import ndcg_at_k
from official.scorer import load_qrels
from replay_consensus_head import head
from score_query_fusion_ce import digest


GATES = ('any_top_ten','positions_2_through_5','pointwise_top_five','verified_with_incumbent',
         'grade_at_least_two','margin_at_least_half')
PARTS = {
    'dev':('official_dev','audited-dev','evidence_reasoner_official_scores_20261126.tar.gz',519),
    'train':('holdout','holdout','evidence_reasoner_holdout_scores_20261125.tar.gz',186),
}


def distinct(rows):
    lookup = {identity(r):r for r in rows}
    if len(lookup)!=len(rows):
        raise ValueError('Duplicate rows in a frozen release score archive')
    return lookup


def inputs(root, mode):
    report_tag, ballot_tag, archive_name, expected = PARTS[mode]
    release_path = root/f'evidence_consensus_head_{report_tag}_20261126.json'
    ballots_path = root/'evidence_ranking_consensus_20261126.tar.gz'
    evidence_path = root/archive_name
    release = load_json(release_path)
    ballots = archived(ballots_path)[f'evidence-consensus-extension-{ballot_tag}.json']['per_query']
    grades = distinct([r for block in archived(evidence_path).values() for r in block['per_query']])
    refs = distinct(ballots)
    if len(release['per_query'])!=expected or refs.keys()!=grades.keys() or release['selected']!='verified_0.5':
        raise ValueError('Wait for all published first-place pipeline inputs')
    rows = []
    for row in release['per_query']:
        key = identity(row)
        observed = grades[key]['observations']
        rankings = refs[key]['rankings']
        original, final = row['rankings']['candidate'],row['rankings'][release['selected']]
        pointwise = set(rankings['pointwise'][:5])
        if original != rankings['agreement_offset60'] or len(original)!=10 or len(set(original))!=10:
            raise ValueError('Archived four-list consensus input changed')
        if head(original,rankings['pointwise'],observed,True,.5) != final:
            raise ValueError('The archived model inputs did not reproduce the maintained prediction')
        stages = {GATES[0]:original[1:],GATES[1]:original[1:5]}
        stages[GATES[2]] = [d for d in stages[GATES[1]] if d in pointwise]
        incumbent = observed.get(original[0])
        stages[GATES[3]] = [d for d in stages[GATES[2]] if incumbent and d in observed and observed[d]['verified']]
        stages[GATES[4]] = [d for d in stages[GATES[3]] if observed[d]['reasoned']>=2]
        stages[GATES[5]] = [d for d in stages[GATES[4]] if observed[d]['reasoned']-incumbent['reasoned']>=.5]
        if final[0] != original[0] and final[0] not in stages[GATES[5]]:
            raise ValueError('A maintained edit bypassed its registered gate')
        rows.append(dict(domain=key[0],qid=key[1],original=original,final=final,gates=stages))
    files = {p.name:file_sha(p) for p in (release_path,ballots_path,evidence_path)}
    return dict(rows=rows,rows_sha256=digest(rows),input_file_sha256=files)


def freeze(args):
    begun,cpu = perf_counter(),process_time()
    scopes = {scope:inputs(args.archive,scope) for scope in PARTS}
    save(args.output,dict(scopes=scopes,freeze_wall_seconds=perf_counter()-begun,
                          freeze_cpu_seconds=process_time()-cpu,model_calls=0,input_tokens=0,gpu_seconds=0))


def evaluate(part, mode, data):
    if digest(part['rows'])!=part['rows_sha256']:
        raise ValueError('Frozen eligibility rows have changed')
    domains = list(dict.fromkeys(r['domain'] for r in part['rows']))
    paths = {d:data/d/f'qrels_{mode}.txt' for d in domains}
    labels = {d:load_qrels(path) for d,path in paths.items()}
    by_domain, cluster, rows = defaultdict(list),[],[]
    for r in part['rows']:
        d,q = identity(r)
        before,after = r['original'],r['final']
        gold = labels[d][q]
        ideal = fsum(1/log2(i+2) for i in range(min(10,len(gold)))) or 1.
        candidate_delta = {d:(int(d in gold)-int(before[0] in gold))*(1-1/log2(i+2))/ideal
                           for i,d in enumerate(before[1:],1)}
        upper = {gate:max(0.,max((candidate_delta[d] for d in r['gates'][gate]),default=0.))
                 for gate in GATES}
        if any(upper[a]+1e-12<upper[b] for a,b in zip(GATES[:-1],GATES[1:],strict=True)):
            raise ValueError('Headroom along nested gates must be non-increasing')
        base = ndcg_at_k(before,gold)
        actual = ndcg_at_k(after,gold)-base
        if abs(actual-candidate_delta.get(after[0],0.))>1e-12:
            raise ValueError('The candidate-specific change did not reproduce actual nDCG')
        by_domain[d].append(len(rows))
        cluster.append(dict(corpus_sha256=d,positive_ids=['family:'+q.rsplit('_',1)[0],*('doc:'+x for x in sorted(gold))]))
        rows.append(dict(domain=d,qid=q,baseline=base,actual=actual,oracle=upper,
                         useful_count={gate:sum(candidate_delta[d]>0 for d in r['gates'][gate]) for gate in GATES}))
    indices = [np.asarray(by_domain[d]) for d in domains]
    macro = lambda field: mean(mean(field(rows[i]) for i in ids) for ids in indices)
    nested_pairs = list(zip(GATES[:-1],GATES[1:],strict=True))
    metrics = [*GATES,'actual',*(f'{a}_removed_by_{b}' for a,b in nested_pairs)]
    values = np.asarray([[*(r['oracle'][g] for g in GATES),r['actual'],
                          *(r['oracle'][a]-r['oracle'][b] for a,b in nested_pairs)] for r in rows])
    intervals = paired_intervals(cluster,indices,values,domains,metrics)
    summary = {g:dict(headroom=macro(lambda r:r['oracle'][g]),opportunities=sum(r['oracle'][g]>0 for r in rows),
                      candidates_with_positive_gain=sum(r['useful_count'][g] for r in rows)) for g in GATES}
    chosen_gain = macro(lambda r:max(0.,r['actual']))
    harm = macro(lambda r:max(0.,-r['actual']))
    remaining = summary[GATES[-1]]['headroom']-chosen_gain
    return dict(n=len(rows),summary=summary,intervals=intervals,rows=rows,base=macro(lambda r:r['baseline']),
                realized_positive_gain=chosen_gain,realized_harm_cost=harm,
                unconverted_eligible_headroom=remaining,label_sha256={d:file_sha(p) for d,p in paths.items()})


def score(args):
    begun,cpu = perf_counter(),process_time()
    frozen = load(args.predictions)
    scopes = {mode:evaluate(frozen['scopes'][mode],mode,args.data_root) for mode in PARTS}
    save(args.output,dict(scopes=scopes,prediction_sha256=file_sha(args.predictions),cost=dict(
        freeze_wall_seconds=frozen['freeze_wall_seconds'],score_wall_seconds=perf_counter()-begun,
        score_cpu_seconds=process_time()-cpu,model_calls=0,input_tokens=0,gpu_seconds=0,paid_api_calls=0)))
    for mode,report in scopes.items():
        print(mode,report['summary'],'eligible unconverted',report['unconverted_eligible_headroom'],flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest='action',required=True)
    for action,fn,flags in (('freeze',freeze,('archive',)),('score',score,('predictions','data-root'))):
        s = sub.add_parser(action)
        for flag in (*flags,'output'):
            s.add_argument('--'+flag,type=Path,required=True)
        s.set_defaults(run=fn)
    args = cli.parse_args()
    if args.output.exists():
        cli.error('Use a fresh output path')
    args.run(args)


if __name__=='__main__':
    main()
