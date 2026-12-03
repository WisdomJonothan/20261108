"""Track annotated evidence steps from first-stage admission to the returned top ten."""
from collections import Counter
from pathlib import Path

import numpy as np

from analyze_bright_boundary_transfer import paired_intervals
from conditional_residual_retrieval import load,save
from evaluate_fixed_pool_cutoff import PUBLIC,frozen_path
from score_query_fusion_ce import digest


def held_sets(steps, order):
    return {i for i,s in enumerate(steps) if s.intersection(order)}


def compare(steps, old, new):
    pool0, pool1 = (held_sets(steps, rank) for rank in (old,new))
    head0, head1 = (held_sets(steps, rank[:10]) for rank in (old,new))
    assert head0 <= pool0 and head1 <= pool1
    new_reachable = pool1-pool0
    lost_reachable = pool0-pool1
    shared = pool0 & pool1
    gained = head1-head0
    lost = head0-head1
    gains = {'new_pool':sorted(gained & new_reachable), 'common_pool':sorted(gained & shared)}
    losses = {'lost_pool':sorted(lost & lost_reachable),'common_pool':sorted(lost & shared)}
    assert sum(len(x) for x in gains.values()) == len(gained)
    assert sum(len(x) for x in losses.values()) == len(lost)
    return dict(old_pool=sorted(pool0),new_pool=sorted(pool1),old_head=sorted(head0),new_head=sorted(head1),
                pool_admissions=sorted(new_reachable),pool_removals=sorted(lost_reachable),head_gains=gains,head_losses=losses)


def query_values(row,arm):
    result = row['outcomes'][arm]
    n = row['steps']
    values = {key:len(result[key])/n for key in ('old_pool','new_pool','old_head','new_head')}
    values.update({key+'_complete':float(len(result[key])==n) for key in ('old_pool','new_pool','old_head','new_head')})
    values['pool_change'] = values['new_pool']-values['old_pool']
    values['head_change'] = values['new_head']-values['old_head']
    values['pool_complete_change'] = values['new_pool_complete']-values['old_pool_complete']
    values['head_complete_change'] = values['new_head_complete']-values['old_head_complete']
    values['head_from_pool_change'] = (len(result['head_gains']['new_pool'])-len(result['head_losses']['lost_pool']))/n
    values['head_from_shared'] = (len(result['head_gains']['common_pool'])-len(result['head_losses']['common_pool']))/n
    assert abs(values['head_change']-values['head_from_pool_change']-values['head_from_shared'])<1e-12
    return values


def summarize(rows, arm):
    domains = sorted({r['domain'] for r in rows})
    groups = [np.array([i for i,r in enumerate(rows) if r['domain']==d]) for d in domains]
    values = [query_values(r,arm) for r in rows]
    names = list(values[0])
    a = np.array([[v[k] for k in names] for v in values])
    effects = ['pool_change','head_change','pool_complete_change','head_complete_change',
               'head_from_pool_change','head_from_shared']
    inference = paired_intervals(rows,groups,a[:,[names.index(k) for k in effects]],domains,effects,[r['component'] for r in rows])
    counts = Counter()
    for row in rows:
        r = row['outcomes'][arm]
        for k in ('pool_admissions','pool_removals'):
            counts[k] += len(r[k])
        for k in ('head_gains','head_losses'):
            for cause,steps in r[k].items():
                counts[k+'_'+cause] += len(steps)
        for budget in ('pool','head'):
            before,after=(len(r[t+'_'+budget]) == row['steps'] for t in ('old','new'))
            counts[budget+'_newly_complete_queries'] += after and not before
            counts[budget+'_no_longer_complete_queries'] += before and not after
            if after and not before:
                counts[budget+'_newly_complete_with_some_old_support'] += bool(r['old_'+budget])
        counts['new_support_docs'] += sum(x['supports_any_step'] for x in row['new_docs'])
        counts['new_docs_with_unavailable_step'] += sum(bool(x['novel_steps']) for x in row['new_docs'])
    return dict(queries=len(rows),n_steps=sum(r['steps'] for r in rows),domain_sizes=dict(zip(domains,map(len,groups))),
                totals=dict(counts),macro=dict(zip(names,np.mean([a[g].mean(0) for g in groups],axis=0).tolist())),
                per_domain={d:dict(zip(names,a[g].mean(0).tolist())) for d,g in zip(domains,groups)}, inference=inference)


def main():
    inventory = load(PUBLIC/'native_minimum_evidence_inventory_20261203.json.gz')
    bank = load(PUBLIC/'native_second_retriever_order_rankings_20261203.json.gz')
    depth = load(frozen_path('native'))
    assert digest(inventory['rows']) == inventory['rows_sha256'] and digest(bank['rows'])==bank['sha256']
    assert digest(depth['rows'])==depth['sha256']
    design={(r['domain'],r['qid']):r for r in inventory['rows']}
    extended={(r['domain'],r['qid']):r for r in depth['rows']}
    rows=[]
    for r in bank['rows']:
        key=r['domain'],r['qid']
        if key not in design:continue
        source=design[key]
        steps=[set(s) for s in source['steps']]
        old,shallow=r['ranks']['base'],r['ranks']['rrf']
        other=extended[key]
        assert other['ranks']['shallow']==shallow and other['component']==r['component']==source['component']
        assert len(set(old))==len(set(shallow))==100
        new_docs=[]
        for doc in sorted(set(shallow)-set(old)):
            supports=[i for i,s in enumerate(steps) if doc in s]
            if supports:
                novel=[i for i in supports if not steps[i].intersection(old)]
                new_docs.append(dict(docid=doc,supports_any_step=True,novel_steps=novel))
        rows.append(dict(domain=key[0],qid=key[1],steps=len(steps),component=r['component'],
                         multiple=all(steps) and not set.intersection(*steps),new_docs=new_docs,
                         outcomes={a:compare(steps,old,rank) for a,rank in [('shallow',shallow),('deep',other['ranks']['deep'])]}))
    reports={s:{arm:summarize(sub,arm) for arm in ('shallow','deep')} for s,sub in
             [('all_annotated',rows),('requires_multiple_documents',[r for r in rows if r['multiple']])]}
    result=dict(reports=reports,rows=rows,missing_step_queries=len(bank['rows'])-len(rows),
                source_sha256=[inventory['rows_sha256'],bank['sha256'],depth['sha256']])
    save(PUBLIC/'native_second_source_step_flow_20261203.json.gz',result)
    for s,arms in reports.items():
        rec=arms['shallow']
        print(s,rec['queries'],rec['n_steps'],rec['totals'],{k:round(rec['macro'][k],5) for k in ('old_pool','new_pool','old_head','new_head')},flush=True)


if __name__ == '__main__':
    main()
