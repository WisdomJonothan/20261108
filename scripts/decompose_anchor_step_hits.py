"""Compare repeated-step and missing-step hits on identical questions and slates."""
import argparse
from pathlib import Path

from audit_candidate_evidence_flow import read
from check_head_release import label_bank
from coverage_cf_bound import read_steps
from test_deep_nominations import save
from test_support_anchors import bootstrap


def main(root, work, output):
    data=root/'data/track1_tempo'
    anchor=read(work/'anchors.json.gz')
    pools={(r['domain'],r['qid']):r['top100'][10:100] for r in read(work/'inputs.private.json.gz')['rows']}
    gold=label_bank(anchor['rows'],data,None,'reteco')
    annotations={d:read_steps(data/d/'qrels_steps_train.txt') for d in {r['domain'] for r in anchor['rows']}}
    by_panel={}
    records=[]
    for r in anchor['rows']:
        d,q,h=r['domain'],r['qid'],r['head']
        g=gold[d,q]
        step_sets=annotations[d].get(q,{})
        pairs=[(i,j) for i,x in enumerate(h) if x in g for j,y in enumerate(h) if y not in g]
        if not pairs or not step_sets:
            continue
        a,b=min(pairs,key=lambda p:(abs(p[0]-p[1]),sum(p),p[0]))
        seen=set().union(*(s for s in step_sets.values() if not s.isdisjoint(h)))
        missing=set().union(*(s for s in step_sets.values() if s.isdisjoint(h)))
        if not seen or not missing:
            continue
        reachable=set(pools[d,q])-set(h)
        common_opportunity=bool(reachable & seen and reachable & missing)
        matched=[set(r['nominations']['raw'][i]) for i in (a,b)]
        def hit(target):
            return [int(bool(s & target)) for s in matched]
        both=seen & missing
        metrics={name:hit(s) for name,s in [('judged',g),('covered',seen),('missing',missing),
                                            ('only_covered',seen-missing),('only_missing',missing-seen),
                                            ('both',both)]}
        paired={k:v[0]-v[1] for k,v in metrics.items()}
        paired['covered_minus_missing']=paired['covered']-paired['missing']
        paired['exclusive_difference']=paired['only_covered']-paired['only_missing']
        for subset in ['all']+(['both_reachable'] if common_opportunity else []):
            panel=by_panel.setdefault(str(r['size'])+'/'+subset,{})
            for k,v in paired.items():
                panel.setdefault(k,[]).append((d,q,v))
        records.append(dict(size=r['size'],domain=d,qid=q,anchor_positions=[a+1,b+1],
                            both_reachable=common_opportunity,hits=metrics))
    save(output,dict(role='post-hoc same-question paired diagnostic; anchor labels used only in grading',
                     panels={k:{m:bootstrap(items) for m,items in v.items()} for k,v in by_panel.items()},
                     rows=records,anchor_sha256=anchor['sha256']))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for flag in ('root','work','output'):
        parser.add_argument('--'+flag,type=Path,required=True)
    args=parser.parse_args()
    main(args.root,args.work,args.output)
