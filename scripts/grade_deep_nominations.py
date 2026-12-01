"""Grade locked native nominations with exact one-swap opportunity accounting."""
import argparse
from collections import Counter, defaultdict
import gzip
import json
from math import log2
from pathlib import Path

import numpy as np

from audit_candidate_evidence_flow import read
from check_head_release import label_bank
from ir_metrics import ndcg_at_k
from score_query_fusion_ce import digest


def grade_one(row, gold):
    head=row['head']
    current=ndcg_at_k(head,gold,10)
    idcg=sum(1/log2(i+2) for i in range(min(10,len(gold))))
    def delta(entrant,pos):
        return (int(entrant in gold)-int(head[pos] in gold))/(log2(pos+2)*idcg)
    def best(entrants,positions):
        return max([0.]+[delta(e,i) for e in entrants for i in positions])
    outside=set(row['top100'])-set(head)
    metrics={'current':current,'pool_oracle_gain':best(outside,range(7,10))}
    flags={}
    for arm,choice in row['decisions'].items():
        slate=row['arms']['movers' if arm=='deployment' else arm]
        e,pos=choice['entrant'],choice['pos']
        raw=delta(e,pos)
        metrics[arm+'/slate_oracle']=best(slate,range(7,10))
        metrics[arm+'/entrant_fixed']=best([e],range(7,10))
        metrics[arm+'/pair_fixed']=max(0.,raw)
        for gate,accept in choice['gate'].items():
            change=raw if accept else 0.
            key=arm+'/'+gate
            ranking=head.copy()
            if accept:
                ranking[pos]=e
            assert abs(ndcg_at_k(ranking,gold,10)-current-change)<1e-12
            metrics[key]=current+change
            flags[key]=dict(edit=accept,help=change>0,harm=change<0,unscored_change=accept and change==0)
        flags[arm+'/slate']=dict(has_positive=bool(set(slate)&gold),winner_positive=e in gold)
    return metrics,flags


def summarize(rows):
    groups=defaultdict(lambda:defaultdict(list))
    names=list(rows[0]['metrics'])
    counts=defaultdict(Counter)
    for row in rows:
        groups[row['domain']][row['qid'].rsplit('_',1)[0]].append([row['metrics'][k] for k in names])
        for k,flags in row['flags'].items():
            counts[k].update(flags)
    rng=np.random.default_rng(431)
    boot=np.zeros((10000,len(names)))
    means=[]
    per_domain={}
    for domain,families in sorted(groups.items()):
        sets=[np.array(a) for _,a in sorted(families.items())]
        totals=np.stack([a.sum(axis=0) for a in sets])
        sizes=np.array([len(a) for a in sets])
        mean=totals.sum(axis=0)/sizes.sum()
        means.append(mean)
        per_domain[domain]=dict(zip(names,mean))
        # Keep draws small in memory for the largest native domain.
        for j in range(0,len(boot),128):
            take=min(128,len(boot)-j)
            ix=rng.integers(0,len(sets),(take,len(sets)))
            boot[j:j+take]+=totals[ix].sum(axis=1)/sizes[ix].sum(axis=1)[:,None]/len(groups)
    values=np.array(means).mean(axis=0)
    contrasts={}
    for arm in ('movers','matched','shallow','deployment'):
        idx=names.index(arm+'/median')
        for control in ('current','matched/median','shallow/median'):
            c=names.index(control)
            diff=np.array(means)[:,idx]-np.array(means)[:,c]
            contrasts[arm+'_minus_'+control]=dict(point=float(diff.mean()),
                ci95=np.quantile(boot[:,idx]-boot[:,c],[.025,.975]).tolist(),
                minimum_leave_one_domain_out=float(((diff.sum()-diff)/(len(diff)-1)).min()))
    return dict(n=len(rows),domains=len(groups),metrics=dict(zip(names,values)),counts=counts,
                contrasts=contrasts,per_domain=per_domain)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('work','root','output'):
        parser.add_argument('--'+key,type=Path,required=True)
    args=parser.parse_args()
    packet=read(args.work/'predictions.json.gz')
    raw=packet['rows']
    assert packet['prediction_sha256']==digest(raw)
    gold=label_bank(raw,args.root/'data/track1_tempo',None,'reteco')
    groups=defaultdict(list)
    all_rows=[]
    for row in raw:
        metrics,flags=grade_one(row,gold[row['domain'],row['qid']])
        r={k:row[k] for k in ('domain','qid','size')}|dict(metrics=metrics,flags=flags)
        all_rows.append(r)
        groups[row['size']].append(r)
    panels={str(k):summarize(v) for k,v in sorted(groups.items())}
    controls=('current','matched/median','shallow/median')
    eligible=all(panels[n]['contrasts']['movers_minus_'+c]['point']>0 for n in ('191','242') for c in controls)
    mismatches=sum(r['decisions']['movers'] != r['decisions']['deployment'] for r in raw)
    result=dict(role='retrospective RETECO train; no new dev or test assessment',panels=panels,
                prediction_sha256=packet['prediction_sha256'],eligible=eligible,
                archive_vs_separate_pass_decision_mismatches=mismatches,
                cost=packet['costs'],preparation=json.loads((args.work/'preparation.json').read_text()),rows=all_rows)
    with gzip.open(args.output,'wt',encoding='utf-8',compresslevel=6) as f:
        json.dump(result,f,separators=(',',':'),allow_nan=False)
    for k,v in panels.items():
        print(k,{a:round(v['metrics'][a],6) for a in ('current','movers/median','matched/median','shallow/median','movers/slate_oracle','pool_oracle_gain')})
    print('gate',eligible,'separate-pass mismatches',mismatches,flush=True)


if __name__=='__main__':
    main()
