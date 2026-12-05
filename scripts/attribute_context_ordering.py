"""Attribute fixed-pool context gains to members selected and their ordering."""
import argparse
import json
from pathlib import Path

import numpy as np

from analyze_bright_boundary_transfer import paired_intervals
from check_head_release import label_bank
from conditional_residual_retrieval import DOMAINS,load,save
from evaluate_bright_full_pipeline import components
from grade_contextual_evidence import FROZEN,LOCK,PUBLIC
from grade_freshstack_godot import load_nugget_judgments
from ir_metrics import ndcg_at_k
from native_fixed_budget_nomination import z
from prepare_godot_context_evidence import GODOT_LOCK
from score_query_fusion_ce import digest


CONTRASTS=(('baseline','none'),('none','true'))
CELLS=('old','new_members','new_priority','new')


def path(dataset,stage):
    return PUBLIC/f'{dataset}_context_membership_{stage}_20261205.json.gz'


def predict(dataset,root):
    native=dataset=='native'
    prior=load(PUBLIC/f'{dataset}_order_stable_context_rankings_20261203.json.gz')
    design=load(LOCK if native else GODOT_LOCK)
    score=load(FROZEN if native else root/'experiments/freshstack-context-20261203/scores.json.gz')
    assert digest(prior['rows'])==prior['sha256']
    assert digest(design['rows'])==design['sha256']==prior['slate_sha256']
    assert digest(score['rows'])==score['sha256']==prior['raw_scores_sha256']
    out=[]
    for a,b,c in zip(design['rows'],score['rows'],prior['rows'],strict=True):
        assert (a['domain'],a['qid'])==(b['domain'],b['qid'])==(c['domain'],c['qid'])
        slate=a['slate']
        prior_score=z(np.array([1/np.log2(2+a['original'].index(doc)) for doc in slate]))
        priorities={'baseline':a['original']}
        for arm in ('none','true'):
            values=np.asarray(b['raw_scores'][arm],dtype=np.float32)
            contextual=z(.5*(z(values[0])+z(values[1])))
            priorities[arm]=[slate[i] for i in np.argsort(-(contextual+prior_score),kind='stable')]
        ranks={}
        for old,new in CONTRASTS:
            settings=((old,old),(new,old),(old,new),(new,new))
            four={}
            for cell,(member,priority) in zip(CELLS,settings,strict=True):
                sample=set(c['ranks'][member][3:10])
                tail=[doc for doc in priorities[priority] if doc in sample]
                assert len(tail)==len(sample)==7
                four[cell]=a['anchors']+tail
            assert four['old']==c['ranks'][old][:10] and four['new']==c['ranks'][new][:10]
            ranks[f'{new}_minus_{old}']=four
        out.append(dict(domain=a['domain'],qid=a['qid'],component=a.get('component'),ranks=ranks))
    save(path(dataset,'rankings'),dict(rows=out,sha256=digest(out),raw_sha256=score['sha256'],prior_sha256=prior['sha256']))


def grade(dataset,root):
    bank=load(path(dataset,'rankings'))
    assert digest(bank['rows'])==bank['sha256']
    rows=bank['rows']
    if dataset=='native':
        labels=label_bank(rows,root/'data/track1_tempo',None,'reteco')
        def metric(row,rank):
            return ndcg_at_k(rank,labels[row['domain'],row['qid']])
        clusters=[r['component'] for r in rows]
        domains=DOMAINS
    else:
        import pyndeval
        work=root/'experiments/freshstack-godot-20261203'
        identity=json.loads((work/'lock.json').read_text(encoding='utf8'))
        rel,mapping,gold=load_nugget_judgments(work/'raw/queries.parquet',identity['source']['queries']['archive_sha256'])
        refs=[pyndeval.SubtopicQrel(q,n,d,v) for q in sorted(gold) for n in mapping[q] for d,v in rel[n].items()]
        evaluator=pyndeval.RelevanceEvaluator(refs,measures=['alpha-nDCG@10'])
        def metric(row,rank):
            q=row['qid']
            values=evaluator.evaluate([pyndeval.ScoredDoc(q,d,10-i) for i,d in enumerate(rank)])
            return values[q].get('alpha-nDCG@10',0.)
        rows=[r for r in rows if r['qid'] in gold]
        clusters=components([dict(positive_ids=[d for d,v in gold[r['qid']].items() if v>0],
                                  corpus_sha256=identity['corpus_sha256']) for r in rows])
        domains=('godot',)
    values=[]
    for r in rows:
        outcomes=[]
        for four in r['ranks'].values():
            old,members,priority,new=(metric(r,four[c]) for c in CELLS)
            a=.5*((members-old)+(new-priority))
            b=.5*((priority-old)+(new-members))
            assert abs(a+b-(new-old))<1e-13
            outcomes.extend([a,b,new-old])
        values.append(outcomes)
    groups=[np.array([i for i,r in enumerate(rows) if r['domain']==d]) for d in domains]
    names=[f'{b}_minus_{a}/{m}' for a,b in CONTRASTS for m in ('membership','order','total')]
    contrasts=paired_intervals(rows,groups,np.asarray(values),domains,names,clusters)
    save(path(dataset,'results'),dict(queries=len(rows),contrasts=contrasts,
         by_query=[dict(qid=r['qid'],domain=r['domain'],effects=v) for r,v in zip(rows,values,strict=True)],
         rank_sha256=bank['sha256']))
    print(dataset,{k:v['point'] for k,v in contrasts['estimates'].items()},flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('predict','grade'))
    cli.add_argument('dataset',choices=('native','godot'))
    cli.add_argument('--root',type=Path,default=Path('D:/RETECO'))
    a=cli.parse_args()
    (predict if a.stage=='predict' else grade)(a.dataset,a.root)
