"""Grade protected-head list context against matched decoy content and the original ranking."""
import argparse
from pathlib import Path

import numpy as np

from analyze_bright_boundary_transfer import paired_intervals
from check_head_release import label_bank
from conditional_residual_retrieval import DOMAINS,load,save
from evaluate_fixed_pool_cutoff import PUBLIC
from ir_metrics import ndcg_at_k
from score_query_fusion_ce import digest


LOCK=PUBLIC/'native_context_slate_lock_20261203.json.gz'
FROZEN=PUBLIC/'native_context_order_scores_20261203.json.gz'


def freeze(work):
    scores=load(work/'scores.json.gz');reference=load(LOCK)
    assert len(reference['rows'])==len(scores['rows'])==767
    assert digest(reference['rows'])==reference['sha256'] and digest(scores['rows'])==scores['sha256']
    assert scores['inputs_sha256']==reference['input_sha256']
    for row,base in zip(scores['rows'],reference['rows'],strict=True):
        assert (row['domain'],row['qid'])==(base['domain'],base['qid'])
        assert row['cost']['true']['input_tokens']==row['cost']['donor']['input_tokens']
        for rank in row['ranks'].values():
            assert rank[:3]==base['anchors'] and set(rank[3:10])<=set(base['slate']) and set(rank)==set(base['original'])
    save(FROZEN,scores)


def grade(root):
    lock=load(LOCK);packet=load(FROZEN)
    assert digest(lock['rows'])==lock['sha256'] and digest(packet['rows'])==packet['sha256'] and len(packet['rows'])==767
    labels=label_bank(lock['rows'],root/'data/track1_tempo',None,'reteco')
    inventory=load(PUBLIC/'native_minimum_evidence_inventory_20261203.json.gz')
    assert digest(inventory['rows'])==inventory['rows_sha256']
    steps={(r['domain'],r['qid']):r['steps'] for r in inventory['rows']}
    original_pools=load(PUBLIC/'native_second_retriever_order_rankings_20261203.json.gz')
    assert digest(original_pools['rows'])==original_pools['sha256']
    original={(r['domain'],r['qid']):r['ranks']['base'] for r in original_pools['rows']}
    names=('baseline','true','donor','none'); rows=[]
    for base,r in zip(lock['rows'],packet['rows'],strict=True):
        d,q=r['domain'],r['qid']
        assert (d,q)==(base['domain'],base['qid'])
        relevant=labels[d,q]
        ranks={'baseline':base['original'],**r['ranks']}
        prior=set(ranks['baseline'][:10])&relevant
        offered=set(base['slate'][7:]); anchor=set(base['anchors'])
        discounts=1/np.log2(np.arange(10)+2)
        labels_sorted=sorted([doc in relevant for doc in base['slate']],reverse=True)[:7]
        ideal=discounts[:min(10,len(relevant))].sum()
        ceiling=(sum(discounts[i] for i,doc in enumerate(base['anchors']) if doc in relevant)+discounts[3:]@labels_sorted)/ideal
        metrics={};state={};step_sets=steps.get((d,q),[])
        original_step_ids={i for i,s in enumerate(step_sets) if set(s)&set(original[d,q])}
        for arm in names:
            rank=ranks[arm];metrics[arm]=ndcg_at_k(rank,relevant)
            assert metrics[arm]<=ceiling+1e-12
            head=set(rank[:10])&relevant
            seen={i for i,s in enumerate(step_sets) if set(s)&head}
            state[arm]=dict(added=len(head-prior),lost=len(prior-head),admitted_challenger_positives=len(head&offered),
                coverage=len(seen)/len(step_sets) if step_sets else None,
                newly_reachable_steps_delivered=len(seen-original_step_ids))
        rows.append(dict(domain=d,qid=q,component=base['component'],metrics=metrics,state=state,oracle=float(ceiling)))
    domains=list(DOMAINS);groups=[np.array([i for i,r in enumerate(rows) if r['domain']==d]) for d in domains]
    matrix=np.array([[r['metrics'][k] for k in names]+[r['oracle']] for r in rows])
    macro=np.mean([matrix[idx].mean(0) for idx in groups],0)
    contrasts=['vs_donor','vs_baseline','vs_no_anchor']
    effects=matrix[:,[1]]-matrix[:,[2,0,3]]
    estimates=paired_intervals(rows,groups,effects,domains,contrasts,[r['component'] for r in rows])
    primary=estimates['estimates']
    advance=primary['vs_donor']['shared_support_ci95'][0]>0 and primary['vs_baseline']['point']>=.01
    annotated=[r for r in rows if r['state']['true']['coverage'] is not None]
    coverage={arm:np.mean([np.mean([r['state'][arm]['coverage'] for r in annotated if r['domain']==d]) for d in domains]) for arm in names}
    totals={arm:{m:sum(r['state'][arm][m] for r in rows) for m in
                 ('added','lost','admitted_challenger_positives','newly_reachable_steps_delivered')} for arm in names}
    cost={}
    for arm in names[1:]:
        tokens=sum(sum(r['cost'][arm]['input_tokens']) for r in packet['rows'])
        seconds=sum(sum(r['cost'][arm]['model_seconds']) for r in packet['rows'])
        cost[arm]=dict(forwards_per_query=2,input_tokens_per_query=tokens/len(rows),seconds_per_query=seconds/len(rows),
             queries_per_second=len(rows)/seconds,device_hours_per_thousand=seconds/len(rows)/3.6,
             peak_reserved_mib=max(r['peak_reserved_mib'] for r in packet['rows']),paid_api_calls=0,generated_tokens=0)
    save(PUBLIC/'native_context_order_results_20261203.json.gz',dict(rows=rows,macro=dict(zip([*names,'oracle'],macro.tolist())),per_domain={
        d:dict(zip([*names,'oracle'],matrix[idx].mean(0).tolist())) for d,idx in zip(domains,groups)},
        inference=estimates,coverage=coverage,head_totals=totals,incremental_cost=cost,advance=advance,
        scored_sha256=packet['sha256'],loading_seconds=packet['loading_seconds'],gpu=packet['gpu']))
    print('Context results',dict(zip([*names,'oracle'],macro.tolist())),advance)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('freeze','grade'));cli.add_argument('--root',type=Path,default=Path('D:/RETECO'))
    cli.add_argument('--work',type=Path,default=Path('D:/RETECO/experiments/contextual-evidence-20261203'))
    a=cli.parse_args()
    if a.stage=='freeze':freeze(a.work)
    else:grade(a.root)
