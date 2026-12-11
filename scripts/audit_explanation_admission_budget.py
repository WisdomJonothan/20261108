"""Allocate extra explanations to candidates that could improve top-ten membership."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np

from analyze_bright_boundary_transfer import paired_intervals
from audit_evidence_reading_width import RESERVES, indexed, movements
from audit_selective_explanation_replay import discounts, rank_with_explanations
from audit_support_disjoint_width import PANEL
from audit_swap_step_coverage import coverage
from conditional_residual_retrieval import file_sha, load, save
from coverage_cf_bound import read_steps
from eval_evidence_reasoner import shared_prefix_scale
from ir_metrics import ndcg_at_k
from official.scorer import load_qrels
from replay_incumbent_evidence import key


SIZES = RESERVES | {PANEL:183}
FIXED = 14
EXTRA = 8
POLICIES = ('tail_prefix','high_grade','possible_entry','membership_utility')
ARMS = ('direct60','explain14',*POLICIES,'full60')
CONTRASTS = tuple((a,'explain14') for a in (*POLICIES,'full60')) + tuple(
    ('membership_utility',b) for b in (*POLICIES[:-1],'direct60','full60'))


def forecast(base, after, direct):
    prior, result = discounts(base), discounts(after)
    added = sorted(result.keys()-prior.keys())
    removed = sorted(prior.keys()-result.keys())
    entry = sum(result[d] for d in added)
    utility = (sum(result[d]*direct[d] for d in added)-sum(prior[d]*direct[d] for d in removed))/3
    return utility, entry


def plan(docs, before, direct, hypothetical):
    eligible = [d for d in docs[FIXED:] if d not in before]
    impacts = {}
    for d in eligible:
        after = hypothetical(d)
        impacts[d] = forecast(before,after,direct) if d in after else (0., 0.)
    by_doc = {d:i for i,d in enumerate(docs)}
    graded = sorted(eligible,key=lambda d:(-direct[d],by_doc[d]))
    opportunities = sorted(graded,key=lambda d:-impacts[d][1])
    membership = sorted(graded,key=lambda d:-impacts[d][0])
    selected = dict(tail_prefix=eligible[:EXTRA],high_grade=graded[:EXTRA],
                    possible_entry=opportunities[:EXTRA],membership_utility=membership[:EXTRA])
    if any(len(set(docs))!=EXTRA for docs in selected.values()):
        raise ValueError('Every selector must spend the same eight extra explanations')
    return selected, impacts


def replay(row):
    docs, grades = row['docs'], row['grades']
    if len(docs)!=60 or list(grades)!=docs or any(len(x['input_tokens'])!=3 for x in grades.values()):
        raise ValueError(f'Expected a complete physical three-pass score bank for {key(row)}')
    prefix = docs[:FIXED]
    direct = {doc:grades[doc]['direct'] for doc in docs}
    existing = {doc:grades[doc] for doc in prefix}
    prior = shared_prefix_scale(1/np.log2(np.arange(60)+2))
    upstream, specialist = row['original_votes']

    def rank(explained):
        return rank_with_explanations(docs,prior,upstream,specialist,direct,explained)

    base = rank(existing)

    def hypothetical(doc):
        return rank(existing | {doc:{'reasoned':min(3.,direct[doc]+1.),'verified':True}})

    proposed, impacts = plan(docs,base,direct,hypothetical)
    reads = {'direct60':[],'explain14':prefix} | {a:prefix+new for a,new in proposed.items()} | {'full60':docs}
    ranks = {a:rank({doc:grades[doc] for doc in scope}) for a,scope in reads.items()}
    if ranks['full60']!=row['rankings']['consensus_60'] or ranks['explain14']!=base:
        raise ValueError('Full inference and the prefix replay must match their fixed references')
    first = sum(v['input_tokens'][0] for v in grades.values())
    tokens = {a:first+sum(sum(grades[d]['input_tokens'][1:]) for d in scope) for a,scope in reads.items()}
    if tokens['full60']!=row['tokens_by_width']['60']:
        raise ValueError('The full input token ledger does not reproduce')
    return dict(domain=row['domain'],qid=row['qid'],selected=reads,rankings=ranks,tokens=tokens,
                potential={d:{'membership_utility':u,'discounted_admissions':a} for d,(u,a) in impacts.items()})


def freeze(args):
    start = perf_counter()
    archive = load(args.source)
    panel = archive['panel']
    if panel not in SIZES or archive['direct_only'] or len(indexed(archive['rows'])) != SIZES[panel]:
        raise ValueError('Use a complete measured native three-pass panel')
    rows = [replay(row) for row in archive['rows']]
    save(args.output,dict(panel=panel,rows=rows,source_sha256=file_sha(args.source),
                          freeze_cpu_seconds=perf_counter()-start,measured_full_cost=archive['full_cost']))


def evaluate(args):
    start = perf_counter()
    frozen = load(args.predictions)
    rows = frozen['rows']
    if len(indexed(rows))!=SIZES[frozen['panel']]:
        raise ValueError('Expected the full frozen native reading panel')
    domains = sorted({r['domain'] for r in rows})
    references = {d:(args.data_root/d/'qrels_train.txt',args.data_root/d/'qrels_steps_train.txt') for d in domains}
    labels = {d:load_qrels(p[0]) for d,p in references.items()}
    annotated = {d:read_steps(p[1]) for d,p in references.items()}
    groups, cluster, results = defaultdict(list), [], []
    for r in rows:
        d,q = key(r)
        relevance = labels[d][q]
        groups[d].append(len(results))
        cluster.append(dict(corpus_sha256=d,positive_ids=['family:'+q.rsplit('_',1)[0],
                                                         *('doc:'+doc for doc in sorted(relevance))]))
        ranked = r['rankings']
        scores = {a:ndcg_at_k(order,relevance) for a,order in ranked.items()}
        changes = {a:movements(ranked['explain14'],order,relevance) for a,order in ranked.items()}
        for a,m in changes.items():
            value = sum(m[f'{k}_ndcg'] for k in ('admission','departure','retained'))
            if abs(value-(scores[a]-scores['explain14']))>1e-12:
                raise ValueError('The rank attribution does not sum to the measured score change')
        results.append(dict(domain=d,qid=q,scores=scores,moves=changes,
                            explained_new_positives={a:len(set(r['selected'][a][FIXED:])&relevance) for a in ARMS},
                            steps={a:len(coverage(order,annotated[d].get(q,{}))) for a,order in ranked.items()}))
    macro = {a:mean(mean(results[i]['scores'][a] for i in groups[d]) for d in domains) for a in ARMS}
    by_domain = [np.asarray(groups[d]) for d in domains]
    changes = np.asarray([[r['scores'][a]-r['scores'][b] for a,b in CONTRASTS] for r in results])
    intervals = paired_intervals(cluster,by_domain,changes,domains,[f'{a}_vs_{b}' for a,b in CONTRASTS])
    primary = intervals['estimates']['membership_utility_vs_possible_entry']
    recovery = intervals['estimates']['membership_utility_vs_full60']
    costs = {a:dict(input_tokens_per_query=mean(r['tokens'][a] for r in rows),
                    logical_calls_per_query=mean(60+2*len(r['selected'][a]) for r in rows)) for a in ARMS}
    advance = (frozen['panel']==PANEL and primary['point']>=.003 and primary['shared_support_ci95'][0]>0
               and macro['membership_utility']>=max(macro[a] for a in ('direct60','explain14','tail_prefix','high_grade'))
               and recovery['shared_support_ci95'][0]>=-.003)
    save(args.output,dict(panel=frozen['panel'],scores=macro,intervals=intervals,costs=costs,advance=advance,
                          rows=results,score_cpu_seconds=perf_counter()-start,predictions_sha256=file_sha(args.predictions),
                          label_sha256={f'{d}/{p.name}':file_sha(p) for d,paths in references.items() for p in paths},
                          new_model_calls=0,new_gpu_seconds=0,paid_api_calls=0))
    print(frozen['panel'],macro,primary,advance,flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    modes = cli.add_subparsers(dest='mode',required=True)
    for name, flags in (('freeze',('source',)),('score',('predictions','data-root'))):
        p = modes.add_parser(name)
        for flag in (*flags,'output'):
            p.add_argument('--'+flag,type=Path,required=True)
    args = cli.parse_args()
    if args.output.exists():
        cli.error('Use a fresh output path')
    (freeze if args.mode=='freeze' else evaluate)(args)


if __name__=='__main__':
    main()
