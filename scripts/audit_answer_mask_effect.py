"""Decompose the training teacher's copy-masking gain on identical candidates."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from check_head_release import label_bank
from score_query_fusion_ce import digest
from test_training_answer_signal import load,write,zscore
from test_support_anchors import bootstrap
from ir_metrics import ndcg_at_k


def audit(root,frozen,output):
    p=load(frozen)
    assert digest(p['rows'])==p['prediction_sha256']
    bank=label_bank(p['rows'],root/'data/track1_tempo',None,'reteco')
    stats=defaultdict(list)
    for r in p['rows']:
        d,q=r['domain'],r['qid']
        docs=r['rankings']['adapted']
        g=bank[d,q]
        raw,mask=(np.array(r['lexical_scores'][k]) for k in ('answer','masked'))
        base=zscore(1/np.log2(np.arange(2,102)))
        cells={}
        for shape,x in [('raw',raw),('masked',mask)]:
            for scale,ref in [('raw',raw),('masked',mask)]:
                fused=base+(x-x.mean())/ref.std() if ref.std()>1e-12 else base
                order=[docs[i] for i in np.argsort(-fused,kind='stable')]
                if shape==scale:
                    assert order==r['rankings']['answer' if shape=='raw' else 'masked']
                cells[shape+'/'+scale]=ndcg_at_k(order,g,10)
        shape_first=cells['masked/raw']-cells['raw/raw']
        scale_second=cells['masked/masked']-cells['masked/raw']
        scale_first=cells['raw/masked']-cells['raw/raw']
        shape_second=cells['masked/masked']-cells['raw/masked']
        total=cells['masked/masked']-cells['raw/raw']
        assert abs(total-shape_first-scale_second)<1e-12
        positive=np.array([doc in g for doc in docs])
        changes=np.abs(raw-mask)>1e-12
        vals=dict(cells,total=total,shape_first=shape_first,scale_second=scale_second,
                  mean_shape_contribution=(shape_first+shape_second)/2,
                  mean_scale_contribution=(scale_first+scale_second)/2,
                  any_scores_changed=float(changes.any()),changed_fraction=float(changes.mean()),
                  harmful=float(total < -1e-12),helpful=float(total>1e-12))
        if positive.any():
            vals['mean_raw_minus_masked_for_judged']=float((raw-mask)[positive].mean())
        if (~positive).any():
            vals['mean_raw_minus_masked_for_other']=float((raw-mask)[~positive].mean())
        for k,v in vals.items():
            stats[k].append((d,q,v))
    result={k:bootstrap(v) for k,v in stats.items()}
    write(output,dict(role='post-hoc training-teacher intervention; no fresh deployment score',
                      artifact_sha256=p['prediction_sha256'],metrics=result,new_model_calls=0))
    print({k:round(result[k]['point'],6) for k in ('total','mean_shape_contribution','mean_scale_contribution','helpful','harmful')})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for flag in ('root','frozen','output'):
        parser.add_argument('--'+flag,type=Path,required=True)
    args=parser.parse_args()
    audit(args.root,args.frozen,args.output)
