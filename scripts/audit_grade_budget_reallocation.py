"""Compare four-list rankings under a fixed fourteen-document evidence budget."""

import argparse
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np

from analyze_bright_boundary_transfer import paired_intervals
from audit_swap_step_coverage import coverage
from conditional_residual_retrieval import file_sha, load, save
from coverage_cf_bound import read_steps
from eval_evidence_reasoner import INSTRUCTION
from ir_metrics import ndcg_at_k
from official.scorer import load_qrels
from replay_anchor_edit_scope import z
from replay_consensus_head import head
from replay_evidence_ranking_consensus import reciprocal
from replay_incumbent_evidence import key, read_parts


HOLDOUT = 'holdout-186'
CONFIRM = 'confirmation-155'
CONFIG = {
    HOLDOUT: dict(original=('evidence_reasoner_holdout_scores_20261125',r'scores-only-evidence-reasoner-held-p\d+'),
                  extra=('evidence_reasoner_width22_holdout_scores_20261125',r'scores-only-evidence-reasoner-held22-extra-p\d+'),
                  votes=('evidence_ranking_consensus_20261126','evidence-consensus-extension-holdout'),
                  final=('evidence_consensus_head_20261126','evidence-consensus-head-replay-holdout','verified_0.5')),
    CONFIRM: dict(original=('temporal_conflict_disjoint_confirmation_20261126',r'scores-only-confirm-reasoner-p\d+'),
                  extra=('native-wide-confirm-20261126',r'native-confirmquote-p\d+'),
                  votes=('temporal_conflict_disjoint_confirmation_20261126','confirmation-consensus'),
                  final=('temporal_conflict_disjoint_confirmation_20261126','confirmation-head','verified_0.5'),
                  manifest=('native-wide-confirm-20261126','native-confirm-full-offers')),
}
ARMS = ('original_allocation','reallocate_tail','reallocate_agreement','filter_ungraded_tail')
CONTRASTS = (('reallocate_agreement','original_allocation'),('reallocate_tail','original_allocation'),
             ('reallocate_agreement','reallocate_tail'),('reallocate_tail','filter_ungraded_tail'),
             ('original_allocation','maintained'))


def source(root, descriptor, files, key_name='per_query', grades=False):
    archive, pattern = descriptor
    path = root/f'{archive}.tar.gz'
    files[path.name] = file_sha(path)
    rows = {}
    for section in read_parts(path,pattern):
        if grades and (section['model']!='Qwen3-4B-Instruct-2507' or section['instruction']!=INSTRUCTION
                       or section.get('evidence_mode','dispersed')!='dispersed'):
            raise ValueError(f'Expected the same evidence grader and inputs in {path.name}')
        for row in section[key_name]:
            q = key(row)
            if q in rows:
                raise ValueError(f'Duplicate archived row {q} in {path.name}')
            rows[q] = row
    if not rows:
        raise ValueError(f'No matching archived rows in {path.name}')
    return rows


def value(obs, view):
    return obs['reasoned'] if view=='reasoned' or obs['verified'] else obs['direct']


def verify_original(docs, bank, votes, result):
    current, point = votes['current'],votes['pointwise']
    if len(docs)!=14 or docs[:10]!=current:
        raise ValueError('Original grade order must start with all ten upstream results')
    position = z(1/np.log2(np.arange(14)+2))
    for arm in ('reasoned','verified'):
        score = position+z([value(bank[d],arm) for d in docs])
        reconstructed = [docs[i] for i in np.argsort(-score,kind='stable')[:10]]
        if reconstructed!=votes[arm]:
            raise ValueError('Archived evidence ballot must replay exactly')
    fused = reciprocal([current,votes['reasoned'],votes['verified'],point],60)
    if head(fused,point,bank,True,.5)!=result:
        raise ValueError('Archived maintained order must replay exactly')


def allocate(original, extra, bank, votes, result):
    verify_original(original,{d:bank[d] for d in original},votes,result)
    current, point = votes['current'],votes['pointwise']
    point_rank = {d:i for i,d in enumerate(point,1)}
    earlier = {d:i for i,d in enumerate(current,1)}
    agreed = sorted(current[3:],key=lambda d:(d not in point_rank,abs(earlier[d]-point_rank.get(d,13)),-earlier[d]))[:2]
    tail = current[8:]
    eligible = original+extra
    if len(set(eligible))!=16:
        raise ValueError('The shared evaluation pool must have 16 distinct candidates')
    shared = [d for d in original if d not in set(agreed)|set(tail)]
    position = 1/np.log2(np.arange(len(eligible))+2)
    position = (position-position[:14].mean()) / position[:14].std()
    panels = {'maintained':result}
    graded_sets, ballots = {}, {}
    for name,ungraded in (('original_allocation',extra),('reallocate_tail',tail),('reallocate_agreement',agreed)):
        graded = {d:bank[d] for d in eligible if d not in ungraded}
        if len(graded)!=14 or not set(shared)<=graded.keys():
            raise ValueError('The grade budget or common calibration set differs')
        sources = [current]
        for arm in ('reasoned','verified'):
            calibration = np.asarray([value(graded[d],arm) for d in shared])
            center, std = calibration.mean(),max(float(calibration.std()),1e-8)
            scaled = [(value(graded[d],arm)-center)/std if d in graded else 0. for d in eligible]
            result_scores = position+scaled
            sources.append([eligible[i] for i in np.argsort(-result_scores,kind='stable')[:10]])
        sources.append(point)
        ranked = reciprocal(sources,60,top_k=None)
        panels[name] = head(ranked[:10],point,graded,True,.5)
        graded_sets[name] = list(graded)
        ballots[name] = sources[1:3]
        if name=='reallocate_tail':
            remaining = [d for d in ranked if d not in tail]
            remaining += [d for d in graded if d not in remaining]
            panels['filter_ungraded_tail'] = head(remaining[:10],point,graded,True,.5)
            graded_sets['filter_ungraded_tail'] = list(graded)
    if any(len(set(rank))!=10 for rank in panels.values()):
        raise ValueError('Each policy must return ten distinct documents')
    return {'rankings':panels, 'graded':graded_sets, 'evidence_ballots':ballots,
            'extra_candidates':extra,'ungraded_tail':tail,'ungraded_agreement':agreed,
            'shared_scale_candidates':shared,'eligible':list(dict.fromkeys(eligible+point))}


def freeze(root, output):
    start = perf_counter()
    panels, files = {}, {}
    for name,config in CONFIG.items():
        original = source(root,config['original'],files,grades=True)
        extra = source(root,config['extra'],files,grades=True)
        votes = source(root,config['votes'],files)
        final = source(root,config['final'][:2],files)
        manifest = source(root,config['manifest'],files,'queries') if 'manifest' in config else {}
        if not original.keys()==extra.keys()==votes.keys()==final.keys():
            raise ValueError(f'The archive population differs for {name}')
        rows = []
        for q,row in original.items():
            obs = row['observations']
            more = extra[q]['observations']
            if obs.keys()&more.keys():
                raise ValueError(f'The extra grades must be from new documents for {q}')
            if name==HOLDOUT:
                extra_ids = list(more)
                if len(extra_ids)!=8:
                    raise ValueError(f'Expected four extra grades in each original tier for {q}')
                candidates = [extra_ids[0],extra_ids[4]]
            else:
                extra_ids = manifest[q]['docs']
                if set(extra_ids)!=more.keys() or len(extra_ids)!=4:
                    raise ValueError(f'DiVeR proposals must match the archived grades for {q}')
                candidates = extra_ids[:2]
            rows.append(dict(domain=q[0],qid=q[1],actual_reference=votes[q]['actual_reference']) |
                        allocate(list(obs),candidates,obs|more,votes[q]['rankings'],final[q]['rankings'][config['final'][2]]))
        panels[name] = rows
    ids = [key(row) for r in panels.values() for row in r]
    if len(ids)!=341 or len(set(ids))!=len(ids):
        raise ValueError('Replay requires the full disjoint 186 and 155 TRAIN populations')
    save(output,dict(panels=panels,sources=files,cpu_seconds=perf_counter()-start,scored_docs_per_arm=14))


def cross_source(root, prior, output):
    start = perf_counter()
    reference = load(prior)
    hashes = dict(reference['sources'])
    if any(file_sha(root/n)!=sha for n,sha in hashes.items()):
        raise ValueError('Archive inputs changed after the first experiment')
    config = CONFIG[HOLDOUT]
    grades = source(root,config['original'],hashes,grades=True)
    extras = source(root,config['extra'],hashes,grades=True)
    votes = source(root,config['votes'],hashes)
    archive = 'native-wide-held-20261126'
    narrow = source(root,(archive,r'native-heldquote-p\d+'),hashes,grades=True)
    wide = source(root,(archive,r'native-heldquote-extra-p\d+'),hashes,grades=True)
    offers = source(root,(archive,'native-held-full-offers'),hashes,'queries')
    rows = []
    for old in reference['panels'][HOLDOUT]:
        q = key(old)
        obs = grades[q]['observations']
        candidates = offers[q]['offers']['diver'][:2]
        observed = extras[q]['observations'] | narrow[q]['observations'] | wide[q]['observations']
        if len(set(candidates))!=2 or set(candidates)&obs.keys() or not set(candidates)<=observed.keys():
            raise ValueError(f'Two eligible scored DiVeR offers are required for {q}')
        current = allocate(list(obs),candidates,obs|observed,votes[q]['rankings'],old['rankings']['maintained'])
        if current['ungraded_tail']!=old['ungraded_tail'] or current['shared_scale_candidates']!=old['shared_scale_candidates']:
            raise ValueError(f'The source crossing must preserve the original budget allocation for {q}')
        rows.append(dict(domain=q[0],qid=q[1],tier=old,diver=current))
    save(output,dict(rows=rows,sources=hashes,prior_sha256=file_sha(prior),cpu_seconds=perf_counter()-start))


def measure_crossing(root, data, predictions, output):
    start = perf_counter()
    sample = load(predictions)
    if any(file_sha(root/n)!=sha for n,sha in sample['sources'].items()):
        raise ValueError('Archive inputs changed after source crossing freeze')
    domains = sorted({r['domain'] for r in sample['rows']})
    qpaths = {d:data/d/'qrels_train.txt' for d in domains}
    labels = {d:load_qrels(path) for d,path in qpaths.items()}
    rows,clusters = [],[]
    for row in sample['rows']:
        d,q = key(row)
        gold = labels[d][q]
        first, second = [outcome(row[name] | dict(domain=d,qid=q),gold,{}) for name in ('tier','diver')]
        values = {n: {a:r['outcomes'][a]['score'] for a in ARMS} for n,r in [('tier',first),('diver',second)]}
        effects = [v['reallocate_tail']-v['filter_ungraded_tail'] for v in values.values()]
        counts = {name:sum(doc in gold for doc in row[name]['extra_candidates']) for name in ('tier','diver')}
        rows.append(dict(domain=d,qid=q,scores=values,paired_effects=[*effects,effects[0]-effects[1]],added_positives=counts))
        clusters.append(dict(corpus_sha256=d,positive_ids=['family:'+q.rsplit('_',1)[0],*('doc:'+doc for doc in sorted(gold))]))
    groups = [np.asarray([i for i,r in enumerate(rows) if r['domain']==d]) for d in domains]
    intervals = paired_intervals(clusters,groups,np.asarray([r['paired_effects'] for r in rows]),domains,
                                 ['tier_keep_vs_filter','diver_keep_vs_filter','interaction'])
    summary = {src:{arm:float(np.mean([np.mean([rows[i]['scores'][src][arm] for i in g]) for g in groups])) for arm in ARMS}
               for src in ('tier','diver')}
    save(output,dict(rows=rows,scores=summary,intervals=intervals,prediction_sha256=file_sha(predictions),
                     qrels_sha256={d:file_sha(p) for d,p in qpaths.items()},cpu_seconds=perf_counter()-start,
                     additional_model_calls=0,prompt_tokens=0,gpu_seconds=0,api_cost=0))


def outcome(row, positive, steps):
    start = set(row['rankings']['maintained'])
    previous = coverage(start,steps)
    result = {}
    for name, order in row['rankings'].items():
        found = coverage(order,steps)
        changed = set(order)
        result[name] = dict(score=ndcg_at_k(order,positive), entered=len((changed-start)&positive),
                            departed=len((start-changed)&positive),gained=len(found-previous),lost=len(previous-found))
    optimal = lambda docs: ndcg_at_k(sorted(set(docs)&positive),positive)
    return dict(domain=row['domain'],qid=row['qid'],outcomes=result,
                oracle_graded={name:optimal(pool) for name,pool in row['graded'].items()},oracle_all=optimal(row['eligible']))


def summarize(rows, qrels, steps):
    domains = sorted({r['domain'] for r in rows})
    indices = [np.asarray([i for i,r in enumerate(rows) if r['domain']==d]) for d in domains]
    results,clusters = [],[]
    for row in rows:
        d,q = key(row)
        gold = qrels[d][q]
        results.append(outcome(row,gold,steps[d].get(q,{})))
        clusters.append(dict(corpus_sha256=d,positive_ids=['family:'+q.rsplit('_',1)[0],*('doc:'+doc for doc in sorted(gold))]))

    def macro(values):
        values = np.asarray(values)
        return float(np.mean([values[ix].mean() for ix in indices]))

    arms = ('maintained',*ARMS)
    values = np.array([[r['outcomes'][a]['score']-r['outcomes'][b]['score'] for a,b in CONTRASTS] for r in results])
    stats = {a:dict(score=macro([r['outcomes'][a]['score'] for r in results]),
                    **{k:sum(r['outcomes'][a][k] for r in results) for k in ('entered','departed','gained','lost')}) for a in arms}
    return {'queries':len(rows),'ranks':stats,
            'oracle_graded':{a:macro([r['oracle_graded'][a] for r in results]) for a in ARMS},
            'oracle_all':macro([r['oracle_all'] for r in results]),'rows':results,
            'paired':paired_intervals(clusters,indices,values,domains,[f'{a}_vs_{b}' for a,b in CONTRASTS])}


def evaluate(root, data, predictions, output):
    start = perf_counter()
    locked = load(predictions)
    if any(file_sha(root/n)!=sha for n,sha in locked['sources'].items()):
        raise ValueError('Archive inputs changed after ranking freeze')
    panels = locked['panels']
    domains = {r['domain'] for rows in panels.values() for r in rows}
    paths = {d:(data/d/'qrels_train.txt',data/d/'qrels_steps_train.txt') for d in domains}
    qrels = {d:load_qrels(v[0]) for d,v in paths.items()}
    steps = {d:read_steps(v[1]) for d,v in paths.items()}
    results = {n:summarize(rows,qrels,steps) for n,rows in panels.items()}
    results['reference-65'] = summarize([r for r in panels[HOLDOUT] if r['actual_reference']],qrels,steps)
    primary = 'reallocate_agreement_vs_original_allocation'
    c = [results[n]['paired']['estimates'][primary] for n in (HOLDOUT,CONFIRM)]
    advance = min(x['point'] for x in c)>0 and max(x['point'] for x in c)>=.005 and c[1]['shared_support_ci95'][0]>0
    save(output,dict(panels=results,advance=advance,prediction_sha256=file_sha(predictions),cpu_seconds=perf_counter()-start,
                     qrel_sha256={f'{d}/{p.name}':file_sha(p) for d,ps in paths.items() for p in ps},
                     additional_model_calls=0,prompt_tokens=0,gpu_seconds=0,api_cost=0,graded_budget=14))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('freeze','score','freeze-source-crossing','score-source-crossing'))
    for name in ('archive-dir','output'):
        parser.add_argument(f'--{name}',type=Path,required=True)
    parser.add_argument('--data-root',type=Path)
    parser.add_argument('--predictions',type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Use a fresh output')
    if args.stage == 'freeze':
        freeze(args.archive_dir,args.output)
        return
    if args.stage == 'freeze-source-crossing':
        if not args.predictions:
            parser.error('Source crossing requires the original frozen predictions')
        cross_source(args.archive_dir,args.predictions,args.output)
        return
    if not (args.data_root and args.predictions):
        parser.error('Scoring needs the data root and frozen rankings')
    score = measure_crossing if args.stage == 'score-source-crossing' else evaluate
    score(args.archive_dir,args.data_root,args.predictions,args.output)


if __name__ == '__main__':
    main()
