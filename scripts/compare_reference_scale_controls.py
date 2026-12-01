"""Post-confirmation comparisons with constant weights and RRF on identical candidates."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from check_head_release import label_bank
from confirm_reference_scale import load, write
from ir_metrics import ndcg_at_k
from lib_reteco import load_corpus
from replay_reference_sample import ranking


def compare(root, new, output):
    prior = root / 'experiments/query-data-coverage-20261130'
    source = root / 'data/external_evidence_20261129'
    rows = [r for r in load(prior/'fusion-inputs.private.json.gz')['rows'] if r['dataset'] == 'musique']
    cache = {r['qid']: r for r in load(prior/'fusion-ce.json.gz')['rows'] if r['dataset'] == 'musique'}
    gold = label_bank(rows, None, source, 'musique')
    calibration, ratios = [], []
    for row in rows:
        arm = 'large_e8_s431'
        frozen = row['candidate_sets']['frozen']
        head = row['candidate_sets'][arm][:90]
        rest = set(frozen) - set(head)
        def salt(doc):
            return sha256(json.dumps(['reference-sample-v1','musique',row['qid'],doc]).encode()).digest()
        pool = head + sorted(rest, key=salt)[:10]
        ce = dict(zip(cache[row['qid']]['docs'], [v['score'] for v in cache[row['qid']]['documents']]))
        dense = dict(zip(row['docs'], row['dense_scores'][arm]))
        ratios.append(np.std([dense[d] for d in frozen])/np.std([ce[d] for d in frozen]))
        calibration.append((pool, dense, ce, gold[row['domain'],row['qid']]))
    median = float(np.median(ratios))
    # The prespecified grid within this post-hoc control is centered on the unlabeled median.
    grid = [(median*2**(i/4), i) for i in range(-8,9)]
    scores = {i:np.mean([ndcg_at_k(ranking(pool,d,c,1.,1/weight), g,10)
                          for pool,d,c,g in calibration]) for weight,i in grid}
    best = min(grid,key=lambda pair:(-scores[pair[1]],abs(pair[1]),pair[1]))[0]
    base = prior/'confirmation/musique'
    ids,_ = load_corpus(base/'data/track1_tempo/musique')
    id_to_idx = {d:i for i,d in enumerate(ids)}
    matrix = np.load(new/'encoder/vectors-adapted.npy') @ np.load(base/'emb/doc_emb_mxbai_21100.npy',mmap_mode='r').T
    live = load(new/'timing-ce.json.gz')['rows']
    lock = load(new/'predictions.json')['predictions']
    assert len(calibration)==96 and len(live)==len(lock)==64 and not ({r['qid'] for r in rows}&{r['qid'] for r in live})
    labels = label_bank(live,None,source,'musique')
    outcomes=[]
    for i,(r,p) in enumerate(zip(live,lock)):
        assert r['qid']==p['qid']
        pool=r['docs']
        d={doc:float(matrix[i,id_to_idx[doc]]) for doc in pool}
        c={doc:v['score'] for doc,v in zip(pool,r['documents'])}
        ordered=[sorted(pool,key=m.get,reverse=True) for m in (d,c)]
        rr=[{doc:1/(61+j) for j,doc in enumerate(seq)} for seq in ordered]
        arms = dict(sampled=p['rankings']['sampled_reference'], global_median=ranking(pool,d,c,1.,1/median),
                    global_fitted=ranking(pool,d,c,1.,1/best), rrf=sorted(pool,key=lambda doc:-(rr[0][doc]+rr[1][doc])))
        g=labels[r['domain'],r['qid']]
        outcomes.append({name:ndcg_at_k(rank,g,10) for name,rank in arms.items()})
    rng=np.random.default_rng(431)
    draws=np.concatenate([rng.integers(0,32,(10000,32)),32+rng.integers(0,32,(10000,32))],axis=1)
    results={}
    for name in outcomes[0]:
        values=np.array([r[name] for r in outcomes])
        delta=np.array([r['sampled'] for r in outcomes])-values
        results[name]=dict(mean=float(values.mean()),sampled_minus=float(delta.mean()),
                           ci95=np.quantile(delta[draws].mean(axis=1),[.025,.975]).tolist())
    write(output,dict(role='post-confirmation controls; all coefficients fitted on earlier 96 only',fit_n=96,
                      eval_n=64,unlabeled_median=median,supervised_weight=best,
                      fit_grid=[dict(weight=w,ndcg=float(scores[i])) for w,i in grid],results=results))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for flag in ('root','study','output'):
        parser.add_argument('--'+flag,type=Path,required=True)
    args=parser.parse_args()
    compare(args.root,args.study,args.output)
