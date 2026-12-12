"""Cross top-ten membership and ordering for fixed-pool source-rank fusion."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean
from time import perf_counter, process_time

import numpy as np

from analyze_bright_boundary_transfer import paired_intervals
from audit_vacated_rank_placement import place_in_vacated_ranks
from conditional_residual_retrieval import file_sha, load, save
from eval_source_rank_fusion import PRIMARY, order_pool
from ir_metrics import ndcg_at_k
from official.scorer import load_qrels
from score_query_fusion_ce import digest


BASE = 'slot_rrf'
CHALLENGERS = ('half_slot_rrf', 'all_source_rrf', PRIMARY)
ARMS = ('members_only', 'order_only', 'full')


def key(row):
    return row['domain'], str(row['qid'])


def full_ranks(row, measured, source_ranks):
    pool, original = row['candidates'], row['original']
    if key(row) != key(measured) or not set(pool) <= set(measured['docs']):
        raise ValueError('Measured CE scores do not match the candidate pool')
    logits = {d:x['score'] for d,x in zip(measured['docs'],measured['documents'],strict=True)}
    ranks = order_pool(pool,logits,source_ranks,original,limit=100)
    existing = row['ranks']
    if any(ranks[a][:10] != existing[a] for a in (BASE, *CHALLENGERS)):
        raise ValueError('An original top ten failed replay')
    return ranks


def cross(row, measured, source_ranks):
    ranks = full_ranks(row, measured, source_ranks)
    existing = row['ranks']
    baseline = existing[BASE]
    crossing = {}
    for arm in CHALLENGERS:
        challenger = existing[arm]
        positions = {d:i for i,d in enumerate(ranks[arm])}
        memberships = place_in_vacated_ranks(baseline,challenger)
        ordering = sorted(baseline,key=positions.__getitem__)
        retained = set(baseline) & set(challenger)
        if set(memberships) != set(challenger) or set(ordering) != set(baseline) or any(
                memberships[i] != doc for i,doc in enumerate(baseline) if doc in retained):
            raise ValueError('Membership and ordering intervention invariants failed')
        crossing[arm] = dict(members_only=memberships,order_only=ordering,full=challenger)
    return dict(domain=row['domain'],qid=str(row['qid']),baseline=baseline,crossing=crossing)


def native(args, source, transform=cross):
    rows = []
    for fold, bank in source['runs'].items():
        path = args.work/f'{fold}-measured.private.json.gz'
        if file_sha(path) != bank['measurement_sha256']:
            raise ValueError(f'The native score export changed for {fold}')
        observed = load(path)['rows']
        for r,x in zip(bank['rows'],observed,strict=True):
            rows.append(transform(r,x,r['source_ranks']) | {'component':r['component']})
    if len(rows) not in (183,1022):
        raise ValueError('Run the role audit on the complete discovery or complete confirmation roster')
    return rows


def bright(args, source, transform=cross):
    groups = defaultdict(list)
    for row in source['rows']:
        groups[row['domain']].append(row)
    rows = []
    for domain, members in groups.items():
        folder = args.work/domain
        retrieval, observed = (load(folder/name) for name in ('retrieval.json.gz','ce-tuned.private.json.gz'))
        archived = source['lineage'][domain]
        if observed['row_sha256'] != archived['scores'] or digest(observed['rows']) != archived['scores']:
            raise ValueError(f'The BRIGHT score bank changed for {domain}')
        for r, retr, x in zip(members,retrieval['rows'],observed['rows'],strict=True):
            first, alternative = retr['pools']['frozen'], retr['pools']['adapted']
            source_ranks = {d:i for i,d in enumerate(alternative,1)}
            pool = [*first[:80], *[d for d in alternative if d not in first[:80]][:20]]
            if key(retr) != key(r) or first != r['original'] or pool != r['candidates']:
                raise ValueError('The cached BRIGHT retrieval positions changed')
            rows.append(transform(r,x,source_ranks) | {'corpus_sha256':archived['corpus_sha256']})
    if len(rows) != 1384:
        raise ValueError('Run the role audit on the complete BRIGHT cohort')
    return rows


def freeze(args):
    started, cpu = perf_counter(), process_time()
    source = load(args.source)
    rows = (native if args.dataset=='reteco' else bright)(args,source)
    if len({key(r) for r in rows}) != len(rows):
        raise ValueError('Repeated role-audit question')
    save(args.output,dict(dataset=args.dataset,rows=rows,source_sha256=file_sha(args.source),cost=dict(
        wall_seconds=perf_counter()-started,cpu_seconds=process_time()-cpu,model_calls=0,
        prompt_tokens=0,gpu_seconds=0,paid_api_calls=0)))


def bright_labels(work, archive, domains):
    import pyarrow.parquet as pq

    reference = json.loads((archive/'bright_full_pipeline_sources_20261202.json').read_text(encoding='utf-8'))
    hashes = {r['domain']:r['sha256'] for r in reference['sources'] if r['kind']=='examples'}
    labels = {}
    exclusions = {}
    for domain in domains:
        path = work/domain/'examples.private.parquet'
        if file_sha(path) != hashes[domain]:
            raise ValueError('The BRIGHT judgment source changed')
        rows = pq.read_table(path,columns=['id','gold_ids','excluded_ids']).to_pylist()
        labels[domain] = {str(r['id']):set(r['gold_ids']) for r in rows}
        exclusions[domain] = {str(r['id']):set(r['excluded_ids'] or []) for r in rows}
    flags = json.loads((archive/'bright_query_shingle_overlap_20261202.json').read_text(encoding='utf-8'))
    return labels, exclusions, {(r['bright_domain'],r['bright_qid']) for r in flags['matches']}


def report(rows, native_task):
    domains = list(dict.fromkeys(r['domain'] for r in rows))
    by_domain = [np.asarray([i for i,r in enumerate(rows) if r['domain']==d]) for d in domains]
    fields = ('members_only_gain','order_only_gain','full_gain','interaction','members_share','order_share')
    values = np.asarray([[r['effects'][a][m] for a in CHALLENGERS for m in fields] for r in rows])
    names = [f'{a}/{m}' for a in CHALLENGERS for m in fields]
    if native_task and len(rows)==1022:
        index = names.index('all_source_rrf/order_only_gain')
        group_size = {d:len(indices) for d,indices in zip(domains,by_domain,strict=True)}
        scale = np.asarray([len(domains)*group_size[r['domain']]/len(rows) for r in rows])
        target = values[:,index]
        values = np.column_stack((values,target*scale,target*(1-scale)))
        names.extend(('all_source_rrf/order_only_query_weighted',
                      'all_source_rrf/order_only_domain_minus_query'))
    groups = [r['component'] for r in rows] if native_task else None
    intervals = paired_intervals(rows,by_domain,values,domains,names,cluster_labels=groups)
    return dict(n=len(rows),baseline=mean(mean(rows[i]['baseline'] for i in d) for d in by_domain),
                paired=intervals)


def score(args):
    frozen = load(args.predictions)
    native_task = frozen['dataset']=='reteco'
    domains = {r['domain'] for r in frozen['rows']}
    if native_task:
        labels = {d:load_qrels(args.data_root/d/'qrels_train.txt') for d in domains}
        exclusions, flags = {}, set()
    else:
        labels, exclusions, flags = bright_labels(args.data_root,args.archive,domains)
    scored = []
    for r in frozen['rows']:
        d,q = key(r)
        gold = labels[d][q]
        if not native_task:
            used = set(r['baseline']).union(*(rank for arm in r['crossing'].values() for rank in arm.values()))
            if exclusions[d][q] & used:
                raise ValueError('Excluded BRIGHT document in ranked output')
        base = ndcg_at_k(r['baseline'],gold)
        effects = {}
        for name, a in r['crossing'].items():
            members, order, full = (ndcg_at_k(a[k],gold)-base for k in ARMS)
            interaction = full-members-order
            effects[name] = dict(members_only_gain=members,order_only_gain=order,full_gain=full,
                                 interaction=interaction,members_share=members+interaction/2,
                                 order_share=order+interaction/2)
        cluster = {'component':r['component']} if native_task else {
            'corpus_sha256':r['corpus_sha256'],'positive_ids':sorted(gold)}
        scored.append(dict(domain=d,qid=q,baseline=base,effects=effects,overlap=(d,q) in flags)|cluster)
    full = report(scored,native_task)
    omitted = None if native_task else report([r for r in scored if not r['overlap']],False)
    if omitted is not None and omitted['n'] != 1377:
        raise ValueError('The locked BRIGHT overlap screen has changed')
    primary = full['paired']['estimates']['all_source_rrf/order_only_gain']
    comparator = full['paired']['estimates']['all_source_rrf/full_gain']
    decision = {}
    if native_task and full['n']==1022:
        decision['confirmation_gate'] = (
            primary['point'] >= .005 and primary['shared_support_ci95'][0] > 0
            and min(primary['leave_one_collection_out'].values()) > 0
            and primary['point'] >= comparator['point']-.001)
    save(args.output,dict(dataset=frozen['dataset'],full=full,overlap_removed=omitted,
                          prediction_sha256=file_sha(args.predictions),cost=frozen['cost'],
                          rows=[{k:v for k,v in r.items() if k!='positive_ids'} for r in scored]) | decision)
    print(frozen['dataset'],full['n'],{a:full['paired']['estimates'][a]['point'] for a in (
        'half_slot_rrf/order_only_gain','half_slot_rrf/members_only_gain',
        'all_source_rrf/order_only_gain','all_source_rrf/members_only_gain')},flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest='mode',required=True)
    for name,fn,flags in (('freeze',freeze,('source','work')),('score',score,('predictions','data-root','archive'))):
        p = sub.add_parser(name)
        for flag in (*flags,'output'):
            p.add_argument('--'+flag,type=Path,required=True)
        if name=='freeze':
            p.add_argument('--dataset',choices=('reteco','bright'),required=True)
        p.set_defaults(run=fn)
    args = cli.parse_args()
    if args.output.exists():
        cli.error('Use a fresh path for output')
    args.run(args)


if __name__=='__main__':
    main()
