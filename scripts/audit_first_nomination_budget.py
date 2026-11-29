"""Split fixed-budget headroom between activating queries and nominating documents."""

import argparse
from collections import Counter, defaultdict
import gzip
import json
import math
from pathlib import Path
from statistics import mean

from check_head_release import fingerprint, label_bank, ndcg


EPS = 1e-12


def highest(values, k):
    return sum(sorted(values,reverse=True)[:k])


def audit(rows, labels):
    grouped = defaultdict(list)
    for r in rows:
        grouped[r['domain']].append(r)
    breakdown = {}
    total = Counter()
    agreement = Counter()
    arms = sorted(rows[0]['nominations'])
    for district, cases in sorted(grouped.items()):
        base = []
        mask = []
        oracle = []
        initial = Counter()
        proposed = {a:[] for a in arms}
        count = sum(r['proposed_by_original'] for r in cases)
        for r in cases:
            docs = r['current']
            gold = labels[district,r['qid']]
            active = r['proposed_by_original']
            idcg = sum(1/math.log2(i+2) for i in range(min(10,len(gold)))) or 1.
            delta = [(1-1/math.log2(j+2))*(int(docs[j] in gold)-int(docs[0] in gold))/idcg
                     for j in range(1,10)]
            available = max(0.,*delta)
            base.append(ndcg(docs,gold))
            oracle.append(available)
            mask.append(available if active else 0.)
            initial.update(good_outside_mask=available>EPS and not active,
                           good_inside_mask=available>EPS and active,
                           old_useful_choice_inside_mask=active and delta[r['nominations']['uniform']-1]>EPS)
            for a,j in r['nominations'].items():
                proposed[a].append(max(0.,delta[j-1]))
            same = r['nominations']['conditional']==r['nominations']['marginal']
            agreement.update(cases=1,conditional_equals_marginal=same,
                             active_cases=active,conditional_equals_marginal_active=active and same,
                             allocation_overlap=r['same_count']['conditional'] and r['same_count']['marginal'])
        n = len(cases)
        breakdown[district] = {'queries':n,'budget':count,'original':mean(base),
                               'best_swap_fixed_queries':mean(base)+mean(mask),
                               'best_swap_equal_budget':mean(base)+highest(oracle,count)/n,
                               'best_swap_any_budget':mean(base)+mean(oracle),
                               'choose_queries_with_fixed_nominee':{
                                   a:mean(base)+highest(v,count)/n for a,v in proposed.items()},
                               'counts':dict(initial)}
        total.update(initial)
    values = list(breakdown.values())
    scores = {a:mean(r[a] for r in values) for a in ('original','best_swap_fixed_queries',
                                                   'best_swap_equal_budget','best_swap_any_budget')}
    return {'counts':dict(total),'agreement':dict(agreement),'macro_oracle_scores':scores,
            'macro_best_queries_given_nominee':{a:mean(r['choose_queries_with_fixed_nominee'][a] for r in values)
                                               for a in arms},
            'domain_or_stratum':breakdown}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('ranks','output'):
        p.add_argument('--'+name,type=Path,required=True)
    side = p.add_mutually_exclusive_group(required=True)
    side.add_argument('--data',type=Path)
    side.add_argument('--external',type=Path)
    args = p.parse_args()
    with gzip.open(args.ranks,'rt',encoding='utf-8') as s:
        packet = json.load(s)
    panels = packet['rows']
    if fingerprint(panels,compact=True)!=packet['rank_sha256']:
        raise ValueError('Frozen nominations changed')
    gold = label_bank([r for rows in panels.values() for r in rows],args.data,args.external,packet.get('dataset'))
    results = {k:audit(v,gold) for k,v in panels.items()}
    args.output.write_text(json.dumps({'rank_sha256':packet['rank_sha256'],'panels':results},
                                      indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps({k:{'counts':v['counts'],'overlap':v['agreement'],
                        'ceilings':v['macro_oracle_scores'],
                        'best_query_selection_for_old_nominee':v['macro_best_queries_given_nominee']['uniform']}
                      for k,v in results.items()}),flush=True)


if __name__=='__main__':
    main()
