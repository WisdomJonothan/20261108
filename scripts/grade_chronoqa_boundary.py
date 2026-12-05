"""Freeze or evaluate the complete ChronoQA transfer matrix."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import shutil

import numpy as np

from analyze_bright_boundary_transfer import paired_intervals
from conditional_residual_retrieval import DOMAINS,file_sha,load,save
from evaluate_bright_full_pipeline import components
from grade_chronoqa_years import LOCK,PREDICTIONS,PUBLIC
from ir_metrics import ndcg_at_k
from score_query_fusion_ce import digest


RANKS=PUBLIC/'chronoqa_boundary_ranks_20261205.npz'
MANIFEST=PUBLIC/'chronoqa_boundary_manifest_20261205.json'
VIEWS=('original','resolved')
ARMS=('frozen','query_weighted','query_fixed_boundary','query_dynamic_boundary')


def verify(work,array_path,manifest_path):
    docs=load(work/'article-ids.json.gz')
    manifest=json.loads(manifest_path.read_text(encoding='utf8'))
    old=load(PREDICTIONS)
    reference=json.loads(LOCK.read_text(encoding='utf8'))
    assert digest(old['rows'])==old['sha256']
    assert manifest['article_order_sha256']==digest(docs) and len(docs)==len(set(docs))==292673
    assert manifest['corpus_sha256']==old['source_hashes']['corpus']
    assert manifest['rows']==[r['qid']+'-'+v for r in reference['rows'] for v in VIEWS]
    expected={f'fold{d}-{arm}' for d in DOMAINS for arm in ARMS[1:]}
    assert set(manifest['models'])==expected and set(manifest['cost'])==expected|{'frozen'}
    assert file_sha(array_path)==manifest['results_sha256']
    return docs,manifest,old


def freeze(work):
    array=work/'boundary-predictions.npz'
    manifest=work/'boundary-manifest.json'
    _,metadata,_=verify(work,array,manifest)
    with np.load(array) as data:
        assert set(data.files)==set(metadata['cost'])
        for k in data.files:
            ranks=data[k]
            assert ranks.shape==(460,100) and ranks.dtype==np.int32
            assert ranks.min()>=0 and ranks.max()<292673
            assert all(len(np.unique(row))==100 for row in ranks)
    shutil.copyfile(array,RANKS)
    shutil.copyfile(manifest,MANIFEST)
    print('ChronoQA compact ranking freeze',metadata['results_sha256'],flush=True)


def grade(work):
    docs,manifest,prior=verify(work,RANKS,MANIFEST)
    truth=load(PUBLIC/'chronoqa_year_results_20261203.json.gz')
    assert truth['prediction_sha256']==prior['sha256']
    qrels={r['qid']:r for r in truth['rows']}
    old={r['qid']:r for r in prior['rows']}
    elements=[]
    with np.load(RANKS) as packet:
        data={k:packet[k] for k in packet.files}
    views=defaultdict(list)
    controls={v:dict(exact_top10=0,exact_top100=0,same_top100_members=0) for v in VIEWS}
    for i,item in enumerate(manifest['rows']):
        q,view=item.rsplit('-',1)
        relevant=set(qrels[q]['positive_ids'])
        assert relevant
        row={}
        for a in ARMS:
            tags=[a] if a=='frozen' else [f'fold{d}-{a}' for d in DOMAINS]
            effects=[]
            for k in tags:
                ranked=[docs[ix] for ix in data[k][i]]
                effects.append([ndcg_at_k(ranked,relevant),len(set(ranked)&relevant)/len(relevant)])
                if a=='frozen':
                    before=old[q]['views'][view]['full_dense']
                    controls[view]['exact_top10']+=ranked[:10]==before[:10]
                    controls[view]['exact_top100']+=ranked==before
                    controls[view]['same_top100_members']+=set(ranked)==set(before)
            row[a]=effects
        views[view].append(dict(qid=q,metrics=row,positive_ids=sorted(relevant),corpus_sha256=manifest['corpus_sha256']))
    fields=('ndcg10','recall100')
    measures=[f'dynamic_minus_{c}/{m}' for c in ARMS[:-1] for m in fields]
    reports={};all_effects={}
    for view in VIEWS:
        cohort=views[view]
        assert len(cohort)==230
        values={a:np.array([r['metrics'][a] for r in cohort]).mean(axis=1) for a in ARMS}
        realized=values['query_dynamic_boundary']
        deltas=np.column_stack([realized-values[c] for c in ARMS[:-1]])
        all_effects[view]=deltas
        reports[view]=dict(macro={a:dict(zip(fields,x.mean(0).tolist())) for a,x in values.items()},
             paired=paired_intervals(cohort,[np.arange(230)],deltas,[view],measures,components(cohort)),
             checkpoint_means={a:np.array([r['metrics'][a] for r in cohort]).mean(axis=0).tolist() for a in ARMS})
        elements.extend(dict(qid=r['qid'],view=view,metrics=r['metrics']) for r in cohort)
    assert [r['qid'] for r in views['original']]==[r['qid'] for r in views['resolved']]
    interaction=paired_intervals(views['original'],[np.arange(230)],all_effects['resolved']-all_effects['original'],
                                 ['resolved_minus_original'],measures,components(views['original']))
    output=dict(rows=elements,metrics=fields,reports=reports,query_view_interaction=interaction,
                baseline_numerical_replay=controls,rank_file_sha256=manifest['results_sha256'])
    save(PUBLIC/'chronoqa_boundary_results_20261205.json.gz',output)
    print('Independent Chinese temporal transfer',{v:r['macro'] for v,r in reports.items()},flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('freeze','grade'))
    cli.add_argument('--work',type=Path,default=Path('D:/RETECO/experiments/chronoqa-temporal-20261203'))
    a=cli.parse_args();(freeze if a.stage=='freeze' else grade)(a.work)
