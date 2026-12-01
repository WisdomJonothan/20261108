"""Assess the frozen held-domain nomination policies, with a separate step denominator."""
import argparse
from collections import defaultdict
from pathlib import Path

from audit_candidate_evidence_flow import read
from check_head_release import label_bank
from coverage_cf_bound import read_steps
from score_query_fusion_ce import digest
from test_deep_nominations import save
from test_support_anchors import bootstrap


def run(root, work, output):
    packet=read(work/'conditional-frozen.json.gz')
    assert digest(packet['rows'])==packet['sha256']
    head={(r['domain'],r['qid']):r['head'] for r in read(work/'inputs.private.json.gz')['rows']}
    data=root/'data/track1_tempo'
    gold=label_bank(packet['rows'],data,None,'reteco')
    steps={d:read_steps(data/d/'qrels_steps_train.txt') for d in {r['domain'] for r in packet['rows']}}
    groups=defaultdict(lambda:defaultdict(list))
    for r in packet['rows']:
        d,q=r['domain'],r['qid']
        h=head[d,q]
        missing=[s for s in steps[d].get(q,{}).values() if s.isdisjoint(h)]
        values={}
        for arm,slate in r['arms'].items():
            candidate=set(slate)
            assert len(candidate)==4 and candidate.isdisjoint(h)
            values[arm]=dict(hit=int(bool(candidate&gold[d,q])),count=len(candidate&gold[d,q]))
            if missing:
                values[arm]['new_step_hit']=int(any(s & candidate for s in missing))
        for arm,measures in values.items():
            for k,v in measures.items():
                groups[str(r['size'])][arm+'/'+k].append((d,q,v))
                groups[str(r['size'])]['aligned_minus_'+arm+'/'+k].append((d,q,values['aligned'][k]-v))
    stats={n:{k:bootstrap(v) for k,v in group.items()} for n,group in groups.items()}
    gate=all(m['aligned_minus_relevance/hit']['point']>0 and m['aligned_minus_relevance/new_step_hit']['point']>0
             and m['aligned_minus_shifted/new_step_hit']['point']>0 and m['aligned_minus_shallow/hit']['point']>=0
             for m in stats.values())
    save(output,dict({k:v for k,v in packet.items() if k!='rows'},panels=stats,eligible=gate))
    for n,m in stats.items():
        print(n,{k:round(m[k]['point'],5) for k in ('aligned/hit','relevance/hit','shallow/hit',
                  'aligned/new_step_hit','relevance/new_step_hit','shifted/new_step_hit','shallow/new_step_hit')})
    print('gate',gate,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for flag in ('root','work','output'):
        parser.add_argument('--'+flag,type=Path,required=True)
    args=parser.parse_args()
    run(args.root,args.work,args.output)
