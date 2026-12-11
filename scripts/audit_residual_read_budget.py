"""Choose four of sixty shortlists' outsiders conditional on the ten retained reads."""

import argparse
from collections import Counter, defaultdict
from math import log
from pathlib import Path
import re
from statistics import mean
from time import perf_counter

import numpy as np

from analyze_bright_boundary_transfer import paired_intervals
from audit_evidence_reading_width import RESERVES, indexed
from audit_grade_budget_reallocation import value
from audit_pinned_pointwise_models import read
from audit_rejected_swap_evidence import read_documents
from audit_reserve_evidence_slots import old_ballot
from audit_swap_step_coverage import coverage
from benchmark_pairwise_replacement_v2 import terms
from conditional_residual_retrieval import file_sha, load, save
from coverage_cf_bound import read_steps
from ir_metrics import ndcg_at_k
from official.scorer import load_qrels
from replay_consensus_head import head
from replay_evidence_ranking_consensus import reciprocal
from replay_incumbent_evidence import key
from score_specialist_shortlists import evidence


ARMS = ('prefix', 'mean_rank', 'standalone_clause', 'residual_clause')
MODELS = ((r'old-pointwise(?:-p\d)?', '77d193c791ed757ca307ee72715aa132723da912'),
          (r'old-junior', '0101299a7937a016848d8d55b092f6e31cfa312d'))


def choose(docs, question, texts, banks):
    scope = set(docs)
    if len(scope) != 60 or any(scope != b.keys() for b in banks):
        raise ValueError('Expected two complete pointwise banks for each locked sixty')
    orders = [sorted(docs, key=lambda d: -bank[d]) for bank in banks]
    ranks = [{d: i for i,d in enumerate(order)} for order in orders]
    mean_ranks = np.array([mean(r[d] for r in ranks) for d in docs])
    support_prior = (60-mean_ranks)/60
    vocabulary = terms(question)
    clauses = [v for part in re.split(r'(?<=[.?!;])\s+', question) if len(v := terms(part)) >= 3] or [vocabulary]
    windows = [terms(evidence(texts[d], vocabulary, 'dispersed')) & vocabulary for d in docs]
    counts = Counter(term for window in windows for term in window)
    weights = {term: 1+log(61/(1+counts[term])) for term in vocabulary}
    denominators = [sum(weights[t] for t in sorted(clause)) or 1. for clause in clauses]
    hits = np.array([[sum(weights[t] for t in sorted(clause & window))/den
                      for clause,den in zip(clauses,denominators,strict=True)] for window in windows])
    support = hits*support_prior[:,None]
    active = support.max(axis=0) > 0
    normalized = support[:,active] / support[:,active].max(axis=0)

    def grade_order(i):
        return mean_ranks[i], i

    # Within-arm slot positions come from the same two-source order, independently of the lexical selector.
    outsiders = range(10, 60)
    mean_rank = sorted(outsiders, key=grade_order)
    standalone = sorted(outsiders, key=lambda i: (-normalized[i].sum(), *grade_order(i)))[:4]
    picked = []
    covered = normalized[:10].max(axis=0)
    for _ in range(4):
        best = min((i for i in outsiders if i not in picked),
                   key=lambda i: (-np.maximum(normalized[i]-covered,0).sum(), *grade_order(i)))
        picked.append(best)
        covered = np.maximum(covered,normalized[best])
    selections = {'prefix': docs[:14]}
    for arm, pool in (('mean_rank',mean_rank[:4]), ('standalone_clause',standalone), ('residual_clause',picked)):
        selections[arm] = [*docs[:10], *(docs[i] for i in sorted(pool,key=grade_order))]
    return selections


def freeze(args):
    start = perf_counter()
    lock = load(args.lock)
    manifest = args.work/'width-60.json'
    queries = indexed(read(manifest)['queries'])
    rows = indexed(lock['rows'])
    source = args.archive_dir/lock['archive']
    if (file_sha(manifest) != lock['manifests']['60'] or file_sha(source) != lock['archive_sha256']
            or len(rows) != RESERVES[lock['panel']] or rows.keys() != queries.keys()):
        raise ValueError('Use the original locked reader inputs')
    banks = [old_ballot(source,*model) for model in MODELS]
    by_domain = defaultdict(list)
    for q,row in rows.items():
        by_domain[q[0]].append(row)
    outputs = []
    for d, items in sorted(by_domain.items()):
        path = args.work/'corpus'/d/'documents.jsonl'
        if file_sha(path) != lock['sources'][d]['corpus_subset_sha256']:
            raise ValueError('The excerpt source differs from the scored texts')
        texts = read_documents(path,{doc for r in items for doc in r['docs']})
        for row in items:
            q = key(row)
            if row['docs'] != queries[q]['docs']:
                raise ValueError(f'Locked candidate order differs for {q}')
            selected = choose(row['docs'],queries[q]['query'],texts,[bank[q] for bank in banks])
            outputs.append(dict(domain=d,qid=q[1],read=selected,source_order=row['docs']))
    save(args.output, dict(panel=lock['panel'],rows=outputs,lock_sha256=file_sha(args.lock),
                           nomination_seconds=perf_counter()-start))


def scaled(values):
    reference = values[:10]
    return (values-reference.mean())/max(float(reference.std()),1e-8)


def replay(row, selected, direct_only):
    results, budgets = {}, {}
    first, second = row['original_votes']
    prior = scaled(1/np.log2(np.arange(14)+2))
    for arm, docs in selected.items():
        if len(set(docs)) != 14 or docs[:10] != row['docs'][:10]:
            raise ValueError('The same protected ten and four distinct outsiders are required')
        measures = {doc:row['grades'][doc] for doc in docs}
        ballots = []
        for view in ('reasoned','verified'):
            grades = np.array([g['direct'] if direct_only else value(g,view) for g in measures.values()])
            scores = scaled(grades)+prior
            ballots.append([docs[i] for i in np.argsort(-scores,kind='stable')[:10]])
        order = reciprocal([first,*ballots,second],60)
        results[arm] = order if direct_only else head(order,second,measures,True,.5)
        budgets[arm] = sum(sum(g['input_tokens']) for g in measures.values())
    return results, budgets


def predict(args):
    start = perf_counter()
    selection, grades = load(args.nominations), load(args.grades)
    observed, chosen = indexed(grades['rows']), indexed(selection['rows'])
    if selection['lock_sha256'] != grades['lock_sha256'] or observed.keys() != chosen.keys():
        raise ValueError('Candidate selection and grades must use the same frozen rows')
    rows = []
    for q, choice in chosen.items():
        observed_row = observed[q]
        if choice['source_order'] != observed_row['docs']:
            raise ValueError(f'Candidate order differs for {q}')
        ranks, tokens = replay(observed_row,choice['read'],grades['direct_only'])
        rows.append(dict(domain=q[0],qid=q[1],read=choice['read'],rankings=ranks,tokens=tokens))
    save(args.output, dict(panel=selection['panel'],rows=rows,direct_only=grades['direct_only'],
                           nominations_sha256=file_sha(args.nominations), grades_sha256=file_sha(args.grades),
                           rank_seconds=perf_counter()-start))


def score(args):
    start = perf_counter()
    frozen = load(args.predictions)
    domains = sorted({r['domain'] for r in frozen['rows']})
    paths = {d:(args.data_root/d/'qrels_train.txt',args.data_root/d/'qrels_steps_train.txt') for d in domains}
    labels = {d:load_qrels(parts[0]) for d,parts in paths.items()}
    steps = {d:read_steps(parts[1]) for d,parts in paths.items()}
    groups, support_ids, rows = defaultdict(list), [], []
    for row in frozen['rows']:
        d,q = key(row)
        judged, annotated = labels[d][q], steps[d].get(q,{})
        groups[d].append(len(rows))
        support_ids.append(dict(corpus_sha256=d,positive_ids=['family:'+q.rsplit('_',1)[0],
                                                             *('doc:'+doc for doc in sorted(judged))]))
        metrics = {}
        for arm, order in row['rankings'].items():
            readers = row['read'][arm]
            metrics[arm] = dict(ndcg=ndcg_at_k(order,judged), oracle=ndcg_at_k(sorted(set(readers)&judged),judged),
                                outsider_positives=len(judged&set(readers[10:])),
                                introduced_positives=len(judged&(set(order)-set(row['rankings']['prefix']))),
                                displaced_positives=len(judged&(set(row['rankings']['prefix'])-set(order))),
                                read_steps=len(coverage(readers,annotated)), final_steps=len(coverage(order,annotated)))
        rows.append(dict(domain=d,qid=q,metrics=metrics))
    comparisons = [(a,'prefix',m) for a in ARMS[1:] for m in ('ndcg','oracle')]
    comparisons += [('residual_clause',b,'ndcg') for b in ('mean_rank','standalone_clause')]
    diffs = np.array([[r['metrics'][a][m]-r['metrics'][b][m] for a,b,m in comparisons] for r in rows])
    intervals = paired_intervals(support_ids,[np.array(groups[d]) for d in domains],diffs,domains,
                                 [f'{a}_vs_{b}_{m}' for a,b,m in comparisons])
    macro = {a:{m:mean(mean(rows[i]['metrics'][a][m] for i in groups[d]) for d in domains)
                for m in rows[0]['metrics'][a]} for a in ARMS}
    totals = {a:{m:sum(r['metrics'][a][m] for r in rows) for m in rows[0]['metrics'][a] if m not in ('ndcg','oracle')}
              for a in ARMS}
    effect = intervals['estimates']['residual_clause_vs_prefix_ndcg']
    advance = (frozen['panel']=='reserve-242' and not frozen['direct_only']
               and effect['point']>=.005 and effect['shared_support_ci95'][0]>0
               and macro['residual_clause']['ndcg']>max(macro[a]['ndcg'] for a in ARMS[1:-1]))
    save(args.output, dict(panel=frozen['panel'],direct_only=frozen['direct_only'],macro=macro,totals=totals,rows=rows,
                           intervals=intervals,advance=advance,prediction_sha256=file_sha(args.predictions),
                           tokens_per_query={a:mean(r['tokens'][a] for r in frozen['rows']) for a in ARMS},
                           label_sha256={f'{d}/{p.name}':file_sha(p) for d,parts in paths.items() for p in parts},
                           logical_calls=14 if frozen['direct_only'] else 42,score_seconds=perf_counter()-start,
                           model_calls=0,prompt_tokens=0,gpu_seconds=0,paid_api_calls=0))
    print({a:macro[a]['ndcg'] for a in ARMS}, totals, effect, flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    modes = cli.add_subparsers(dest='mode',required=True)
    for mode, flags in (('freeze',('archive-dir','work','lock')),('predict',('nominations','grades')),
                        ('score',('predictions','data-root'))):
        cmd = modes.add_parser(mode)
        for flag in (*flags,'output'):
            cmd.add_argument('--'+flag,type=Path,required=True)
    args = cli.parse_args()
    if args.output.exists():
        cli.error('Use a fresh output path')
    {'freeze':freeze,'predict':predict,'score':score}[args.mode](args)


if __name__=='__main__':
    main()
