"""Cross evidence-grade source and position credit at the original fourteen-read budget."""

import argparse
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np

from analyze_bright_boundary_transfer import paired_intervals
from audit_evidence_reading_width import RESERVES, movements
from audit_grade_budget_reallocation import CONFIG, CONFIRM, HOLDOUT, source, value, verify_original
from audit_swap_step_coverage import coverage
from conditional_residual_retrieval import file_sha, load, save
from coverage_cf_bound import read_steps
from ir_metrics import ndcg_at_k
from official.scorer import load_qrels
from replay_anchor_edit_scope import z
from replay_consensus_head import head
from replay_evidence_ranking_consensus import reciprocal
from replay_incumbent_evidence import key


FUSIONS = {'original': ('reasoned_position','verified_position'),
           'reasoned_raw': ('reasoned_raw','verified_position'),
           'verified_raw': ('reasoned_position','verified_raw'),
           'both_raw': ('reasoned_raw','verified_raw'),
           'direct_position': ('direct_position','verified_position'),
           'direct_raw': ('direct_raw','verified_position')}
CONTRASTS = tuple((arm,'original') for arm in FUSIONS if arm!='original') + (
    ('direct_raw','direct_position'),('both_raw','verified_raw'),('both_raw','reasoned_raw'))


def rankings(scores, votes, expected):
    docs = list(scores)
    verify_original(docs,scores,votes,expected)
    prior = z(1/np.log2(np.arange(len(docs))+2))
    ballot = {}
    for mode in ('reasoned','verified','direct'):
        raw = z([scores[d]['direct'] if mode=='direct' else value(scores[d],mode) for d in docs])
        for tag,values in (('raw',raw),('position',raw+prior)):
            ballot[f'{mode}_{tag}'] = [docs[i] for i in np.argsort(-values,kind='stable')[:10]]
    orders = {}
    for name,(first,second) in FUSIONS.items():
        order = reciprocal([votes['current'],ballot[first],ballot[second],votes['pointwise']],60)
        orders[name] = head(order,votes['pointwise'],scores,True,.5)
    if orders['original']!=expected:
        raise ValueError('Frozen original final ranking changed')
    return {'rankings':orders,'ballots':ballot}


def freeze(args):
    started = perf_counter()
    panels,files = {},{}
    for name,config in CONFIG.items():
        grades = source(args.archive,config['original'],files,grades=True)
        votes = source(args.archive,config['votes'],files)
        finish = source(args.archive,config['final'][:2],files)
        if grades.keys()!=votes.keys() or grades.keys()!=finish.keys():
            raise ValueError(f'Unexpected archive coverage for {name}')
        panels[name] = [dict(domain=k[0],qid=k[1],actual_reference=votes[k]['actual_reference']) |
                        rankings(row['observations'],votes[k]['rankings'],finish[k]['rankings'][config['final'][2]])
                        for k,row in grades.items()]
    identities = {key(r) for rows in panels.values() for r in rows}
    if len(identities)!=341 or sum(map(len,panels.values()))!=341:
        raise ValueError('Expected 341 disjoint TRAIN queries')
    for panel,count in RESERVES.items():
        path = args.archive/f'evidence_reading_width_{count}_lock_20261211.json.gz'
        release = load(path)
        other = {key(row) for row in release['rows']}
        if release['panel']!=panel or len(other)!=count or identities&other:
            raise ValueError('The pending confirmation and discovery reserves must stay disjoint')
        files[path.name] = file_sha(path)
    save(args.output,{'panels':panels,'sources':files,'cpu_replay_seconds':perf_counter()-started})


def grade(rows, gold, annotated):
    evaluated,clusters = [],[]
    for row in rows:
        d,q = key(row)
        positive = gold[d][q]
        steps = annotated[d].get(q,{})
        old, before_steps = row['rankings']['original'], coverage(row['rankings']['original'],steps)
        scores,moves = {},{}
        for name,order in row['rankings'].items():
            scores[name] = ndcg_at_k(order,positive)
            move = movements(old,order,positive)
            actual_steps = coverage(order,steps)
            moves[name] = move | {'gained_steps':len(actual_steps-before_steps),'lost_steps':len(before_steps-actual_steps)}
            if abs(sum(move[k] for k in ('admission_ndcg','departure_ndcg','retained_ndcg'))-
                   (scores[name]-scores['original']))>1e-12:
                raise ValueError(f'Difference attribution does not sum for {d}/{q}')
        ballots = {a:ndcg_at_k(order,positive) for a,order in row['ballots'].items()}
        evaluated.append(dict(domain=d,qid=q,scores=scores,moves=moves,ballots=ballots))
        clusters.append(dict(corpus_sha256=d,positive_ids=['family:'+q.rsplit('_',1)[0],*('doc:'+g for g in sorted(positive))]))
    domains = sorted({r['domain'] for r in evaluated})
    index = [np.array([i for i,row in enumerate(evaluated) if row['domain']==d]) for d in domains]

    def aggregate(field,key):
        return mean(mean(evaluated[i][field][key] for i in group) for group in index)

    measures = [f'{a}_vs_{b}' for a,b in CONTRASTS]
    scores = np.array([[r['scores'][a]-r['scores'][b] for a,b in CONTRASTS] for r in evaluated])
    interaction = scores[:,measures.index('both_raw_vs_verified_raw')]-scores[:,measures.index('reasoned_raw_vs_original')]
    intervals = paired_intervals(clusters,index,np.column_stack((scores,interaction)),domains,
                                 measures+['position_choice_interaction'])
    moves = {arm:{name: mean(mean(evaluated[i]['moves'][arm][name] for i in group) for group in index)
                          if name.endswith('_ndcg') else sum(r['moves'][arm][name] for r in evaluated)
                          for name in evaluated[0]['moves'][arm]} for arm in FUSIONS}
    return dict(rows=evaluated,queries=len(evaluated),domains=domains,
                scores={a:aggregate('scores',a) for a in FUSIONS},moves=moves,intervals=intervals,
                ballot_scores={a:aggregate('ballots',a) for a in evaluated[0]['ballots']})


def score(args):
    started = perf_counter()
    frozen = load(args.predictions)
    if any(file_sha(args.archive/name)!=sha for name,sha in frozen['sources'].items()):
        raise ValueError('Inputs changed after freezing the rankings')
    domains = {r['domain'] for rows in frozen['panels'].values() for r in rows}
    paths = {d:(args.data_root/d/'qrels_train.txt',args.data_root/d/'qrels_steps_train.txt') for d in domains}
    docs = {d:load_qrels(p[0]) for d,p in paths.items()}
    steps = {d:read_steps(p[1]) for d,p in paths.items()}
    results = {name:grade(rows,docs,steps) for name,rows in frozen['panels'].items()}
    subset = [r for r in frozen['panels'][HOLDOUT] if r['actual_reference']]
    if len(subset)!=65:
        raise ValueError('Expected the archive exact-reference subset')
    results['exact-reference-65'] = grade(subset,docs,steps)
    first,second = (results[name]['intervals']['estimates']['reasoned_raw_vs_original'] for name in (HOLDOUT,CONFIRM))
    advance = (min(first['point'],second['point'])>0 and max(first['point'],second['point'])>=.005
               and second['shared_support_ci95'][0]>0)
    save(args.output,dict(panels=results,advance=advance,prediction_sha256=file_sha(args.predictions),
                          label_sha256={f'{d}/{p.name}':file_sha(p) for d,ps in paths.items() for p in ps},
                          cpu_score_seconds=perf_counter()-started,model_calls=0,prompt_tokens=0,gpu_seconds=0,api_cost=0))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('freeze','score'))
    cli.add_argument('--archive',type=Path,required=True)
    cli.add_argument('--output',type=Path,required=True)
    cli.add_argument('--data-root',type=Path)
    cli.add_argument('--predictions',type=Path)
    args = cli.parse_args()
    if args.output.exists():
        cli.error('Use a fresh output path')
    if args.stage=='freeze':
        freeze(args)
    else:
        if not (args.data_root and args.predictions):
            cli.error('Scoring needs the data root and frozen predictions')
        score(args)


if __name__=='__main__':
    main()
