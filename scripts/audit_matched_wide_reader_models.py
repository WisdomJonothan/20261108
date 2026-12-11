"""Compare ordinal reader models and combine them on identical frozen candidates."""

import argparse
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np

from analyze_bright_boundary_transfer import paired_intervals
from audit_evidence_reading_width import WIDTHS, indexed, measurements, movements
from audit_pinned_pointwise_models import read
from audit_swap_step_coverage import coverage
from conditional_residual_retrieval import file_sha, load, save
from coverage_cf_bound import read_steps
from eval_evidence_reasoner import shared_prefix_scale
from ir_metrics import ndcg_at_k
from official.scorer import load_qrels
from replay_evidence_ranking_consensus import reciprocal
from replay_incumbent_evidence import key


ARMS = ('small', 'large', 'mixed', 'mean_score')
LARGE_MODEL = 'Qwen3-8B-b968826'
LARGE_REVISION = 'b968826d9c46dd6066d109eabc6255188de91218'


def rankings(row, small, large):
    docs = row['docs']
    prior = shared_prefix_scale(1/np.log2(np.arange(len(docs))+2))
    scores = {m:shared_prefix_scale([bank[d]['direct'] for d in docs]) for m,bank in (('small',small),('large',large))}
    scores['mean_score'] = (scores['small']+scores['large'])/2
    by_width = {}
    for w in WIDTHS:
        def rank(values):
            return [docs[i] for i in np.argsort(-values[:w],kind='stable')[:10]]

        raw = {m:rank(scores[m]) for m in ('small','large')}
        ballots = {m:rank(values+prior) for m,values in scores.items()}
        ballots_by_arm = {'small':('small','small'), 'large':('large','large'),
                          'mixed':('small','large'), 'mean_score':('mean_score','mean_score')}
        final = {arm:reciprocal([row['upstream'],ballots[first],ballots[second],row['pointwise']],60)
                 for arm,(first,second) in ballots_by_arm.items()}
        by_width[str(w)] = dict(final=final, ballots=ballots, grade_only=raw)
    return by_width


def freeze(args):
    start = perf_counter()
    lock = load(args.lock)
    published = load(args.small_predictions)
    weight_lock = read(args.large_model_lock)['checkpoint']
    if (lock['panel'] != 'reserve-109' or len(indexed(lock['rows'])) != 109 or weight_lock['revision'] != LARGE_REVISION
            or published['lock_sha256'] != file_sha(args.lock) or not published['direct_only']):
        raise ValueError('Expected the pinned 109-question reader comparison')
    if published['measurement_sha256'].get(args.small_scores.name) != file_sha(args.small_scores):
        raise ValueError('The 4B bank differs from the frozen discovery run')
    small, small_direct, small_cost = measurements(args.small_scores,lock['rows'],60)
    large, large_direct, large_cost = measurements(args.large_scores,lock['rows'],60,model_name=LARGE_MODEL)
    frozen = indexed(published['rows'])
    if not (small_direct and large_direct and frozen.keys()==small.keys()==large.keys()):
        raise ValueError('Expect two matched direct-score banks')
    rows = []
    for row in lock['rows']:
        q = key(row)
        saved = frozen[q]
        ranks = rankings(row,small[q],large[q])
        if any((result['final']['small'],result['ballots']['small']) != (saved['rankings'][f'consensus_{w}'],
               saved['rankings'][f'reasoned_{w}']) for w,result in ranks.items()):
            raise ValueError(f'Frozen small baseline failed to replay for {q}')
        rows.append(dict(domain=q[0], qid=q[1], docs=row['docs'], rankings=ranks,
                         measures={d:{'4b':small[q][d], '8b':large[q][d]} for d in row['docs']}))
    sources = {p.name:file_sha(p) for p in (args.lock,args.small_predictions,args.small_scores,args.large_scores,args.large_model_lock)}
    save(args.output,dict(rows=rows,sources=sources,costs={'4b':small_cost,'8b':large_cost},
                          large_model_revision=LARGE_REVISION,cpu_freeze_seconds=perf_counter()-start))


def evaluate(rows, gold, steps):
    groups, labels, outcomes = defaultdict(list), [], []
    for i,row in enumerate(rows):
        d,q = key(row)
        positive = gold[d][q]
        annotation = steps[d].get(q,{})
        novel = (positive & set(row['docs'][14:])) - set(row['rankings']['14']['final']['small'])
        groups[d].append(i)
        labels.append(dict(corpus_sha256=d,positive_ids=['family:'+q.rsplit('_',1)[0],*('doc:'+doc for doc in sorted(positive))]))
        by_width = {}
        for w,ranks in row['rankings'].items():
            base = ranks['final']['small']
            scores = {a:ndcg_at_k(order,positive) for a,order in ranks['final'].items()}
            effects = {a:movements(base,order,positive) for a,order in ranks['final'].items()}
            for a, move in effects.items():
                if abs(sum(move[k] for k in ('admission_ndcg','departure_ndcg','retained_ndcg'))-(scores[a]-scores['small'])) > 1e-12:
                    raise ValueError(f'Attribution failed for {d}/{q}/{w}/{a}')
            by_width[w] = dict(scores=scores, effects=effects, novel_visible=len(novel & set(row['docs'][:int(w)])),
                               explained_final_positives={a:len(novel & set(order)) for a,order in ranks['final'].items()},
                               additional_on_ballots={a:len(novel & set(order)) for a,order in ranks['ballots'].items()},
                               additional_on_pure_grade={a:len(novel & set(order)) for a,order in ranks['grade_only'].items()},
                               standalone_pure_grade={a:ndcg_at_k(order,positive) for a,order in ranks['grade_only'].items()},
                               covered_steps={a:len(coverage(order,annotation)) for a,order in ranks['final'].items()})
        outcomes.append(dict(domain=d,qid=q,measurements=by_width))
    indices = [np.asarray(group) for group in groups.values()]

    def values(w,field,arms):
        return np.asarray([[r['measurements'][str(w)][field][a] for a in arms] for r in outcomes])

    def sum_by_arm(w,field,arms):
        return dict(zip(arms,values(w,field,arms).sum(axis=0).tolist(),strict=True))

    def macro(w,field,arms):
        data = values(w,field,arms)
        return dict(zip(arms,np.mean([data[g].mean(axis=0) for g in indices],axis=0).tolist(),strict=True))

    summary = {str(w):dict(scores=macro(w,'scores',ARMS), novel_visible=sum(r['measurements'][str(w)]['novel_visible'] for r in outcomes),
                    novel_in_final=sum_by_arm(w,'explained_final_positives',ARMS),
                    novel_on_ballots=sum_by_arm(w,'additional_on_ballots',('small','large','mean_score')),
                    novel_in_grade_only=sum_by_arm(w,'additional_on_pure_grade',('small','large')),
                    standalone=macro(w,'standalone_pure_grade',('small','large')),
                    covered_steps=sum_by_arm(w,'covered_steps',ARMS)) for w in WIDTHS}
    compared = (('large','small'),('mixed','small'),('mean_score','small'),('mixed','mean_score'))
    delta = np.array([[r['measurements']['60']['scores'][a]-r['measurements']['60']['scores'][b] for a,b in compared]
                      for r in outcomes])
    paired = paired_intervals(labels,indices,delta,list(groups),[f'{a}_vs_{b}' for a,b in compared])
    main = paired['estimates']['mixed_vs_small']
    advance = (main['point'] >= .010 and main['shared_support_ci95'][0]>0
               and main['leave_one_collection_out']['genealogy']>0
               and summary['60']['novel_in_final']['mixed'] >= summary['60']['novel_in_final']['small'])
    return dict(widths=summary, paired=paired, advance=advance, rows=outcomes)


def score(args):
    start = perf_counter()
    artifact = load(args.predictions)
    rows = artifact['rows']
    paths = {d:(args.data_root/d/'qrels_train.txt',args.data_root/d/'qrels_steps_train.txt') for d in sorted({r['domain'] for r in rows})}
    report = evaluate(rows, {d:load_qrels(p[0]) for d,p in paths.items()}, {d:read_steps(p[1]) for d,p in paths.items()})
    save(args.output,report | dict(costs=artifact['costs'],prediction_sha256=file_sha(args.predictions),
         labels={f'{d}/{p.name}':file_sha(p) for d,ps in paths.items() for p in ps},score_cpu_seconds=perf_counter()-start,
         replay_model_calls=0, replay_prompt_tokens=0, replay_gpu_seconds=0, paid_api_calls=0))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest='stage',required=True)
    for name,flags in (('freeze',('lock','small-predictions','small-scores','large-scores','large-model-lock')),
                       ('score',('predictions','data-root'))):
        cmd = commands.add_parser(name)
        for flag in (*flags,'output'):
            cmd.add_argument('--'+flag,type=Path,required=True)
    args = cli.parse_args()
    if args.output.exists():
        cli.error('Use a fresh output path')
    (freeze if args.stage=='freeze' else score)(args)


if __name__=='__main__':
    main()
