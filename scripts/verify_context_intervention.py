"""Verify context and order sensitivity from frozen logits without opening judgments."""
from collections import Counter

import numpy as np

from conditional_residual_retrieval import load, save
from grade_contextual_evidence import FROZEN, LOCK, PUBLIC
from native_fixed_budget_nomination import z
from score_query_fusion_ce import digest


def main():
    scores, design = load(FROZEN), load(LOCK)
    assert digest(scores['rows'])==scores['sha256'] and digest(design['rows'])==design['sha256']
    rows = []
    for r,b in zip(scores['rows'],design['rows'],strict=True):
        assert (r['domain'],r['qid']) == (b['domain'],b['qid'])
        slate, original = b['slate'],b['original']
        prior = z(np.array([1/np.log2(2+original.index(d)) for d in slate]))
        standardized = {}
        for arm,s in r['raw_scores'].items():
            logits=np.asarray(s)
            assert logits.shape==(2,14) and np.isfinite(logits).all()
            standardized[arm]=np.stack([z(row) for row in logits])
            ordered = np.argsort(-(prior+z(standardized[arm].mean(0))),kind='stable')[:7]
            head = b['anchors']+[slate[i] for i in ordered]
            assert head+[d for d in original if d not in head] == r['ranks'][arm]
        delta = standardized['true']-standardized['donor']
        norm=np.linalg.norm(delta,axis=1)
        cosine = float(delta[0]@delta[1]/np.prod(norm)) if min(norm)>0 else None
        actual, donor = r['ranks']['true'][3:10],r['ranks']['donor'][3:10]
        rows.append(dict(domain=r['domain'],qid=r['qid'],changed_members=len(set(actual)-set(donor)),
                         ordered_seven_changed=actual!=donor,context_shift_cosine=cosine,
                         context_rms=float(np.sqrt(np.mean(delta**2))),
                         order_rms=float(np.sqrt(np.mean([(p[0]-p[1])**2 for p in
                                                         (standardized['true'],standardized['donor'])])))))
    summary={}
    for field in ('context_shift_cosine','context_rms','order_rms','changed_members'):
        x=[r[field] for r in rows if r[field] is not None]
        summary[field]=dict(defined=len(x),mean=float(np.mean(x)),median=float(np.median(x)),
                            quartiles=np.quantile(x,[.25,.75]).tolist())
    summary['member_changes']=dict(sorted(Counter(r['changed_members'] for r in rows).items()))
    summary['ordered_seven_changed']=sum(r['ordered_seven_changed'] for r in rows)
    summary['positive_order_replications']=sum((r['context_shift_cosine'] or 0)>0 for r in rows)
    save(PUBLIC/'native_context_order_intervention_20261203.json.gz',
         dict(rows=rows,summary=summary,prediction_sha256=scores['sha256'],unit='one held TRAIN question'))
    print('Context intervention',summary)


if __name__=='__main__':
    main()
