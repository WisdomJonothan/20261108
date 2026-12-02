"""Attribute missing annotated steps to candidates, relevant slots and positive identities."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

from conditional_residual_retrieval import DOMAINS, file_sha, load, save
from coverage_cf_bound import best_union, ndcg10, read_qrels
from score_query_fusion_ce import digest


def score_headroom(domain,qid,rank,gold):
    assert len(rank)==len(set(rank))==100 and gold
    slots=[d for d in rank[:10] if d in gold]
    negatives=[d for d in rank[:10] if d not in gold]
    available=[d for d in rank[10:] if d in gold]
    discount=np.cumsum([0.]+[1/np.log2(i+2) for i in range(10)])
    ideal=discount[min(10,len(gold))]
    actual=ndcg10(rank,gold)
    curve,in_place={},{}
    negative_positions=[i for i,d in enumerate(rank[:10]) if d not in gold]
    for budget in (0,1,2,3,10):
        extra=available[:min(budget,len(negatives))]
        selected=slots+extra+negatives[:len(negatives)-len(extra)]
        upper=float(discount[len(slots)+len(extra)]/ideal)
        assert len(selected)==len(set(selected))==10 and len(set(selected)-set(rank[:10]))<=budget
        assert np.isclose(upper,ndcg10(selected,gold),atol=1e-12,rtol=0)
        curve[str(budget)]=upper
        # At fixed positions the earliest negative slots have the largest discounts.
        unchanged_order=rank[:10].copy()
        for i,doc in zip(negative_positions[:len(extra)],extra,strict=True):
            unchanged_order[i]=doc
        same_position=actual+sum(1/np.log2(i+2) for i in negative_positions[:len(extra)])/ideal
        assert np.isclose(same_position,ndcg10(unchanged_order,gold),atol=1e-12,rtol=0)
        assert same_position<=upper+1e-12
        in_place[str(budget)]=float(same_position)
    gaps=dict(order=curve['0']-actual,admissions=curve['10']-curve['0'],candidates=1-curve['10'])
    assert min(gaps.values())>=-1e-12 and abs(sum(gaps.values())-(1-actual))<1e-12
    return dict(domain=domain,qid=qid,actual=actual,curve=curve,in_place=in_place,gaps=gaps,
                relevant_all=len(gold),relevant_pool=len(slots)+len(available),relevant_head=len(slots))


def summarize_headroom(rows):
    def average(group):
        return dict(observed=float(np.mean([r['actual'] for r in group])),
                    **{f'oracle_{m}':float(np.mean([r['curve'][str(m)] for r in group])) for m in (0,1,2,3,10)},
                    **{f'in_place_{m}':float(np.mean([r['in_place'][str(m)] for r in group])) for m in (0,1,2,3,10)},
                    **{k:float(np.mean([r['gaps'][k] for r in group])) for k in ('candidates','admissions','order')})
    per_domain={d:average([r for r in rows if r['domain']==d]) for d in DOMAINS}
    macro={k:float(np.mean([a[k] for a in per_domain.values()])) for k in per_domain[DOMAINS[0]]}
    return dict(domain_macro=macro,domains=per_domain,queries=len(rows),
                first_examined_oracle_budget_at_060=next((m for m in (0,1,2,3,10) if macro[f'oracle_{m}']>=.6),None))


def account(item, ranking, gold):
    assert len(set(ranking))==len(ranking)==100
    pool,head=set(ranking),ranking[:10]
    steps=[set(x) for x in item['steps']]
    positions=[i for i,d in enumerate(head) if d in gold]
    hits=len(positions)
    doc_steps=defaultdict(set)
    for i,step in enumerate(steps):
        for doc in step:
            doc_steps[doc].add(i)
    used=sum(bool(set(head)&step) for step in steps)
    reachable=item['pool']['steps']
    maximum=best_union(sorted(pool&gold),doc_steps,hits)
    assert 0<=used<=maximum<=reachable<=len(steps)
    complete_at_fixed_slots=item['pool']['complete'] and hits>=item['pool']['minimum']
    assert (maximum==len(steps))==complete_at_fixed_slots
    replacement={}
    if used==len(steps):
        state='already_complete'
    elif reachable<len(steps):
        state='missing_in_pool'
    elif not complete_at_fixed_slots:
        state='too_few_positives'
    else:
        state='positive_identity'
        selected=item['pool']['docs'].copy()
        assert len(set(selected))==item['pool']['minimum'] and set(selected)<=pool&gold
        selected += [head[i] for i in positions if head[i] not in selected][:hits-len(selected)]
        assert len(selected)==hits
        counterfactual=head.copy()
        for i,doc in zip(positions,selected,strict=True):
            counterfactual[i]=doc
        assert len(set(counterfactual))==10 and set(counterfactual)<=pool
        assert [d in gold for d in counterfactual]==[d in gold for d in head]
        assert all(set(counterfactual)&step for step in steps) and ndcg10(counterfactual,gold)==ndcg10(head,gold)
        replacement={str(i+1):doc for i,doc in enumerate(counterfactual) if head[i]!=doc}
    gaps={'unreachable':(len(steps)-reachable)/len(steps),
          'insufficient_slots':(reachable-maximum)/len(steps),'positive_choice':(maximum-used)/len(steps)}
    assert np.isclose(sum(gaps.values()),1-used/len(steps),rtol=0,atol=1e-12)
    return dict(domain=item['domain'],qid=item['qid'],minimum=item['corpus']['minimum'],state=state,
                hit_slots=hits,observed_steps=used,steps=len(steps),fixed_slots_max_steps=maximum,
                reachable_steps=reachable,gaps=gaps,example_replacement_by_rank=replacement)


def describe(rows, domains=DOMAINS):
    bins={d:[r for r in rows if r['domain']==d] for d in domains}
    bins={d:rs for d,rs in bins.items() if rs}
    by_domain={}
    for d,group in bins.items():
        by_domain[d]=dict(queries=len(group),states=dict(Counter(r['state'] for r in group)),
            average_gap={k:float(np.mean([r['gaps'][k] for r in group])) for k in group[0]['gaps']})
    states=('already_complete','missing_in_pool','too_few_positives','positive_identity')
    return dict(queries=len(rows),counts={s:sum(r['state']==s for r in rows) for s in states},
                domain_macro_state_fraction={s:float(np.mean([v['states'].get(s,0)/v['queries'] for v in by_domain.values()])) for s in states},
                domain_macro_gap={k:float(np.mean([v['average_gap'][k] for v in by_domain.values()])) for k in rows[0]['gaps']},
                by_domain=by_domain)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('dense','crossfit'))
    cli.add_argument('--metric',choices=('steps','ndcg'),default='steps')
    cli.add_argument('--root',type=Path,default=Path('D:/RETECO'))
    cli.add_argument('--public',type=Path,default=Path(__file__).resolve().parents[1]/'results/analysis')
    a=cli.parse_args()
    public=a.public
    primary=public/'native_crossfit_results_20261203.json.gz'
    if a.stage=='crossfit' and not primary.exists():
        raise SystemExit('Awaiting joint grading of all three frozen folds.')
    completed=load(primary) if a.stage=='crossfit' else None
    inv=load(public/'native_minimum_evidence_inventory_20261203.json.gz')
    assert digest(inv['rows'])==inv['rows_sha256']
    design={(r['domain'],r['qid']):r for r in inv['rows']}
    qrels={}
    for d in DOMAINS:
        p=a.root/'data/track1_tempo'/d/'qrels_train.txt'
        assert inv['source_sha256'][d][p.name]==file_sha(p)
        assert all(int(line.split()[3]) in (0,1) for line in p.read_text().splitlines())
        qrels[d]=read_qrels(p)
    arms=defaultdict(list)
    hashes={}
    for fold in range(3):
        folder=a.root/f'experiments/native-crossfit-20261203/fold{fold}'
        prep=json.loads((public/f'native_crossfit_fold{fold}_preparation_20261203.json').read_text())
        if a.stage=='dense':
            bank=load(folder/'held-retrieval.json.gz')
            assert digest(bank['rows'])==bank['sha256']==prep['held_retrieval_sha256']
        else:
            p=public/f'native_crossfit_fold{fold}_rankings_20261203.json.gz'
            assert file_sha(p)==completed['fold_costs'][str(fold)]['rank_file_sha256']
            bank=load(p)
            assert bank['sha256']==digest(bank['rows']) and bank['raw_retrieval_sha256']==prep['held_retrieval_sha256']
        hashes[str(fold)]=bank['sha256']
        for r in bank['rows']:
            key=(r['domain'],r['qid'])
            if a.metric=='steps' and key not in design:
                continue
            ranks={'dense':r['docs']} if a.stage=='dense' else {k:r['ranks'][k] for k in ('zero/fusion','tuned/fusion')}
            for name,ranking in ranks.items():
                gold=qrels[key[0]][key[1]]
                if a.metric=='ndcg':
                    arms[name].append(score_headroom(*key,ranking,gold))
                else:
                    item=design[key]
                    assert item['fold']==fold
                    arms[name].append(account(item,ranking,gold))
    if a.metric=='ndcg':
        expected={(d,q) for d,gold in qrels.items() for q in gold}
        for rows in arms.values():
            assert len(rows)==len(expected)==1211 and {(r['domain'],r['qid']) for r in rows}==expected
        summaries={arm:summarize_headroom(rows) for arm,rows in arms.items()}
        save(public/f'native_ndcg_headroom_{a.stage}_20261203.json.gz',
             dict(rank_sha256=hashes,source_sha256=inv['source_sha256'],summaries=summaries,rows=arms))
        for arm,summary in summaries.items():
            print(arm,'1,211 native TRAIN queries',summary['domain_macro'])
        return
    summaries={}
    for arm,rows in arms.items():
        assert len(rows)==len(design)==1121 and {(r['domain'],r['qid']) for r in rows}==design.keys()
        summaries[arm]={name:describe(subset) for name,subset in [('all',rows),('single',[r for r in rows if r['minimum']==1]),
                                                                  ('multiple',[r for r in rows if r['minimum']>=2])]}
    result=dict(scope='Official TRAIN; judgments used exclusively for accounting',inventory_sha256=inv['rows_sha256'],
                rank_sha256=hashes,summaries=summaries,rows=arms)
    save(public/f'native_step_bottlenecks_{a.stage}_20261203.json.gz',result)
    for arm,groups in summaries.items():
        print(arm,'multi-document question counts',groups['multiple']['counts'],'macro uncovered-step fractions',groups['multiple']['domain_macro_gap'])


if __name__=='__main__':
    main()
