"""Reconstruct ranks and compare agreement-only context updates with equally sized updates."""
import argparse
from pathlib import Path

import numpy as np

from conditional_residual_retrieval import load,save
from grade_contextual_evidence import FROZEN,LOCK,PUBLIC
from native_fixed_budget_nomination import z
from prepare_godot_context_evidence import GODOT_LOCK
from score_query_fusion_ce import digest


def rank_updates(d):
    same=(d[0]*d[1])>0
    stable=np.where(same,np.sign(d[0])*np.minimum(abs(d[0]),abs(d[1])),0.)
    ordinary=d.mean(0)
    normal=np.linalg.norm(ordinary)
    matched=ordinary*(np.linalg.norm(stable)/normal) if normal else np.zeros_like(ordinary)
    np.testing.assert_allclose(np.linalg.norm(stable),np.linalg.norm(matched),rtol=1e-12,atol=1e-12)
    return stable,matched


def replay(name,work):
    manifest=load(LOCK if name=='native' else GODOT_LOCK)
    bank=load(FROZEN if name=='native' else work/'scores.json.gz')
    assert manifest['sha256']==digest(manifest['rows']) and bank['sha256']==digest(bank['rows'])
    assert manifest['input_sha256']==bank['inputs_sha256']
    rows=[]
    for base,r in zip(manifest['rows'],bank['rows'],strict=True):
        assert (base['domain'],base['qid'])==(r['domain'],r['qid'])
        slate=base['slate'];original=base['original']
        raw={a:np.stack([z(np.asarray(x,dtype=np.float32)) for x in s]) for a,s in r['raw_scores'].items()}
        assert all(x.shape==(2,14) for x in raw.values())
        assert r['cost']['true']['input_tokens']==r['cost']['donor']['input_tokens']
        b=raw['none'].mean(0).astype(np.float64)
        d=raw['true'].astype(np.float64)-raw['none']
        stable,matched=rank_updates(d)
        prior=z(np.array([1/np.log2(2+original.index(doc)) for doc in slate]))
        def reorder(scores):
            chosen=np.argsort(-(z(scores)+prior),kind='stable')[:7]
            head=base['anchors']+[slate[i] for i in chosen]
            rank=head+[doc for doc in original if doc not in head]
            assert len(rank)==len(set(rank))==100
            return rank
        for arm,x in raw.items():
            assert reorder(x.mean(0))==r['ranks'][arm]
        ranks=dict(baseline=original,**r['ranks'],stable=reorder(b+stable),norm_matched=reorder(b+matched))
        budget=[r['cost'][k] for k in ('true','none')]
        rows.append(dict(domain=base['domain'],qid=base['qid'],component=base.get('component'),ranks=ranks,
                         agreement_coordinates=int(np.count_nonzero(stable)),
                         effect_norm=float(np.linalg.norm(stable)),
                         stable_and_matched_changed=ranks['stable'][:10]!=ranks['norm_matched'][:10],
                         policy_tokens=sum(sum(x['input_tokens']) for x in budget),
                         policy_seconds=sum(sum(x['model_seconds']) for x in budget),
                         trial_input_tokens=sum(sum(x['input_tokens']) for x in r['cost'].values()),
                         trial_seconds=r['resident_seconds'],
                         peak_reserved_mib=r['peak_reserved_mib']))
    output=PUBLIC/f'{name}_order_stable_context_rankings_20261203.json.gz'
    save(output,dict(rows=rows,sha256=digest(rows),slate_sha256=manifest['sha256'],raw_scores_sha256=bank['sha256'],
                     gpu=bank['gpu'],loading_seconds=bank['loading_seconds'],
                     trial_forwards_per_question=6,policy_forwards_per_question=4))
    print('Frozen order agreement comparison',name,len(rows),flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('dataset',choices=('native','godot'))
    cli.add_argument('--work',type=Path,default=Path('D:/RETECO/experiments/freshstack-context-20261203'))
    a=cli.parse_args();replay(a.dataset,a.work)
