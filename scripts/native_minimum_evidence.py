"""Audit minimum annotated witnesses and attribute out-of-fold step coverage."""
import argparse
from collections import Counter, defaultdict
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from analyze_bright_boundary_transfer import paired_intervals
from conditional_residual_retrieval import DOMAINS, file_sha, load, save
from score_query_fusion_ce import digest


def witness(steps, candidates):
    """Return an exact shortest document cover of all reachable steps."""
    masks = defaultdict(int)
    for i, support in enumerate(steps):
        for doc in support:
            if candidates is None or doc in candidates:
                masks[doc] |= 1 << i
    reachable = 0
    best = {0: ()}
    for doc, mask in sorted(masks.items()):
        reachable |= mask
        for covered, selected in list(best.items()):
            expanded = covered | mask
            if expanded not in best or len(selected)+1 < len(best[expanded]):
                best[expanded] = (*selected,doc)
    selected = best[reachable]
    assert sum(bool(set(selected)&s) for s in steps)==reachable.bit_count()
    # Independent enumeration of smaller candidate sets checks optimality
    # on these small released per-question positive-document inventories.
    for k in range(len(selected)):
        assert all(any(s.isdisjoint(subset) for i,s in enumerate(steps) if reachable & (1<<i))
                   for subset in combinations(masks,k))
    return dict(steps=reachable.bit_count(), complete=reachable==(1<<len(steps))-1,
                minimum=len(selected), docs=list(selected))


def inventory(root, public):
    assignment = json.loads((public/'native_crossfit_assignment_20261203.json').read_text())
    assert digest(assignment['rows'])==assignment['sha256']
    tasks = {(r['domain'],r['qid']):r for r in assignment['rows']}
    pools = {}
    for fold in range(3):
        bank = load(root/f'experiments/native-crossfit-20261203/fold{fold}/held-retrieval.json.gz')
        prep = json.loads((public/f'native_crossfit_fold{fold}_preparation_20261203.json').read_text())
        assert bank['sha256']==digest(bank['rows'])==prep['held_retrieval_sha256']
        for r in bank['rows']:
            key = (r['domain'],r['qid'])
            assert key not in pools and tasks[key]['fold']==fold and len(set(r['docs']))==len(r['docs'])==100
            assert all(a>=b for a,b in zip(r['dense'],r['dense'][1:]))
            pools[key]=r['docs']
    assert pools.keys()==tasks.keys()
    rows, sources = [], {}
    for domain in DOMAINS:
        folder=root/'data/track1_tempo'/domain
        paths=[folder/n for n in ('steps_train.jsonl','qrels_steps_train.txt','qrels_train.txt')]
        sources[domain]={p.name:file_sha(p) for p in paths}
        assert sources[domain]['qrels_train.txt']==assignment['sources'][domain]['qrels_train.txt']
        def positive_map(path):
            mapping=defaultdict(set)
            for line in path.read_text(encoding='utf8').splitlines():
                q,_,doc,y=line.split()
                if float(y)>0:
                    mapping[q].add(doc)
            return mapping
        step_gold, doc_gold = positive_map(paths[1]), positive_map(paths[2])
        used=set()
        for obj in map(json.loads,paths[0].read_text(encoding='utf8').splitlines()):
            qid=obj['id']
            steps=[]
            for s in obj['steps']:
                sid=s['step_id']
                support=set(s['gold_ids'])
                assert sid not in used and support and support==step_gold[sid] and support<=doc_gold[qid]
                used.add(sid)
                steps.append(support)
            key=(domain,qid)
            assert steps
            dense=pools[key]
            rows.append(dict(domain=domain,qid=qid,fold=tasks[key]['fold'],component=tasks[key]['component'],
                steps=[sorted(s) for s in steps], multiple_step_doc=sum(map(len,steps))>len(set.union(*steps)),
                corpus=witness(steps,None), pool=witness(steps,set(dense)), head=witness(steps,set(dense[:10]))))
        assert used==step_gold.keys()
    assert len(rows)==len({(r['domain'],r['qid']) for r in rows})==1121 and sum(len(r['steps']) for r in rows)==2762
    def describe(subset):
        histogram=lambda values:dict(sorted(Counter(values).items()))
        achievable=[r for r in subset if r['pool']['complete']]
        return dict(queries=len(subset), step_count=histogram(len(r['steps']) for r in subset),
            min_distinct_docs=histogram(r['corpus']['minimum'] for r in subset),
            single_doc_multi_step=sum(r['corpus']['minimum']==1 and len(r['steps'])>1 for r in subset),
            shared_step_doc=sum(r['multiple_step_doc'] for r in subset), all_reachable100=len(achievable),
            all_reachable10=sum(r['head']['complete'] for r in subset),
            required_more_within_pool=sum(r['pool']['minimum']>r['corpus']['minimum'] for r in achievable))
    per_domain={d:describe([r for r in rows if r['domain']==d]) for d in DOMAINS}
    histogram={}
    for count in sorted({len(r['steps']) for r in rows}):
        histogram[count]=describe([r for r in rows if len(r['steps'])==count])
    indicators={'single_document':lambda r:r['corpus']['minimum']==1,
                'multiple_document':lambda r:r['corpus']['minimum']>=2,
                'complete_top100':lambda r:r['pool']['complete'],'complete_top10':lambda r:r['head']['complete']}
    macro={name:float(np.mean([np.mean([predicate(r) for r in rows if r['domain']==d]) for d in DOMAINS]))
           for name,predicate in indicators.items()}
    strata={}
    for name,subset in [('single',[r for r in rows if r['corpus']['minimum']==1]),
                        ('single_multi_step',[r for r in rows if r['corpus']['minimum']==1 and len(r['steps'])>1]),
                        ('multiple',[r for r in rows if r['corpus']['minimum']>1])]:
        by_domain=defaultdict(list)
        for row in subset:
            by_domain[row['domain']].append(row)
        stats=dict(queries=len(subset),domain_counts={d:len(rs) for d,rs in by_domain.items()},
                   complete_only_in_pool=sum(r['pool']['complete'] and not r['head']['complete'] for r in subset))
        for depth in ('head','pool'):
            statuses=Counter('all' if r[depth]['complete'] else 'partial' if r[depth]['steps'] else 'none' for r in subset)
            stats[depth]=dict(counts=dict(statuses),domain_macro_complete=float(np.mean([
                np.mean([r[depth]['complete'] for r in rs]) for rs in by_domain.values()])))
        strata[name]=stats
    result=dict(source_sha256=sources,assignment_sha256=assignment['sha256'],rows_sha256=digest(rows),
        overall=describe(rows),per_domain=per_domain,by_step_count=histogram,macro_proportion=macro,strata=strata,rows=rows)
    save(public/'native_minimum_evidence_inventory_20261203.json.gz',result)
    print('All TRAIN',result['overall'],'domain macro',macro)


def transitions(steps, dense, old, new):
    head=set(dense[:10])
    before,after=set(old[:10]),set(new[:10])
    counts=Counter()
    for s in steps:
        a,b=s&before,s&after
        if a and b:
            counts['preserved_witness' if a&b else 'changed_witness']+=1
        elif a or b:
            docs=a or b
            action='lost' if a else 'gained'
            counts[action]+=1
            counts[action+'_head']+=len(docs&head)/len(docs)
            counts[action+'_deep']+=len(docs-head)/len(docs)
        else:
            counts['uncovered_both']+=1
    count=len(steps)
    old_hits=sum(bool(s&before) for s in steps)
    new_hits=sum(bool(s&after) for s in steps)
    assert counts['preserved_witness']+counts['changed_witness']+counts['gained']+counts['lost']+counts['uncovered_both']==count
    assert new_hits-old_hits==counts['gained']-counts['lost']
    head_change=(counts['gained_head']-counts['lost_head'])/count
    deep_change=(counts['gained_deep']-counts['lost_deep'])/count
    assert np.isclose((new_hits-old_hits)/count,head_change+deep_change,atol=1e-12)
    return dict(counts=dict(counts),before=old_hits/count,after=new_hits/count,head=head_change,deep=deep_change,
                complete_before=int(old_hits==count),complete_after=int(new_hits==count))


def grade(public):
    source=public/'native_crossfit_results_20261203.json.gz'
    if not source.is_file():
        raise SystemExit('Awaiting frozen predictions and primary grading for all three folds.')
    evaluated=load(source)
    design=load(public/'native_minimum_evidence_inventory_20261203.json.gz')
    assert design['assignment_sha256']==evaluated['assignment_sha256'] and digest(design['rows'])==design['rows_sha256']
    metrics={(r['domain'],r['qid']):r for r in evaluated['per_query']}
    assert len(metrics)==len(evaluated['per_query'])==1211
    rankings={}
    for fold in range(3):
        p=public/f'native_crossfit_fold{fold}_rankings_20261203.json.gz'
        assert file_sha(p)==evaluated['fold_costs'][str(fold)]['rank_file_sha256']
        rankings.update({(r['domain'],r['qid']):r for r in load(p)['rows']})
    assert rankings.keys()==metrics.keys()
    rows=[]
    for item in design['rows']:
        key=(item['domain'],item['qid'])
        r=rankings[key]
        scored=metrics[key]
        assert scored['fold']==item['fold']==r['fold'] and scored['component']==item['component']
        steps=[set(s) for s in item['steps']]
        delta=transitions(steps,r['dense'],r['ranks']['zero/fusion'],r['ranks']['tuned/fusion'])
        rows.append(dict(domain=key[0],qid=key[1],component=item['component'],minimum=item['corpus']['minimum'],
            steps=len(steps),ndcg_old=scored['scores']['zero/fusion'],ndcg_new=scored['scores']['tuned/fusion'],**delta))
    names=['complete_change','coverage_change','ndcg_change','head_contribution','deep_contribution']
    def values(r):
        return [r['complete_after']-r['complete_before'],r['after']-r['before'],
                r['ndcg_new']-r['ndcg_old'],r['head'],r['deep']]
    def report(subset):
        domains=[d for d in DOMAINS if any(r['domain']==d for r in subset)]
        indices=[np.array([i for i,r in enumerate(subset) if r['domain']==d]) for d in domains]
        matrix=np.array([values(r) for r in subset])
        base={k:float(np.mean([np.mean([subset[i][k] for i in g]) for g in indices]))
              for k in ('complete_before','complete_after','before','after','ndcg_old','ndcg_new')}
        domain_effects={d:dict(zip(names,matrix[g].mean(axis=0).tolist(),strict=True)) for d,g in zip(domains,indices,strict=True)}
        return dict(queries=len(subset),by_domain={d:len(g) for d,g in zip(domains,indices,strict=True)},
            domain_effects=domain_effects,macro=base,
            inference=paired_intervals(subset,indices,matrix,domains,names,[r['component'] for r in subset]))
    cohorts={'multiple':report([r for r in rows if r['minimum']>=2]),
             'single':report([r for r in rows if r['minimum']==1]),
             'single_multi_step':report([r for r in rows if r['minimum']==1 and r['steps']>1])}
    common=sorted(set(cohorts['single']['by_domain']) & set(cohorts['multiple']['by_domain']))
    contrast={k:float(np.mean([cohorts['multiple']['domain_effects'][d][k]-cohorts['single']['domain_effects'][d][k]
                               for d in common])) for k in names}
    save(public/'native_minimum_evidence_results_20261203.json.gz',dict(cohorts=cohorts,rows=rows,
         primary_bank_sha256=file_sha(source),inventory_sha256=design['rows_sha256'],
         common_domains=common,multiple_minus_single_on_common_domains=contrast))
    print('Multiple distinct documents, all-step coverage',cohorts['multiple']['inference']['estimates']['complete_change'])


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('inventory','grade'))
    cli.add_argument('--root',type=Path,default=Path('D:/RETECO'))
    cli.add_argument('--public',type=Path,default=Path(__file__).resolve().parents[1]/'results/analysis')
    args=cli.parse_args()
    if args.stage=='inventory':
        inventory(args.root,args.public)
    else:
        grade(args.public)
