"""Refit the original 186-TRAIN-query reference and check its deployable parameters."""
import argparse
import json
from pathlib import Path

from audit_official_consensus_compute import archived, identity
from build_rerank_headroom_study import build
from conditional_residual_retrieval import file_sha
from lib_reteco import read_trec_run
from predict_maintained_consensus import archived_dev, compute_reference, predict
from replay_evidence_document_repair import fit, label, reference_features
from score_query_fusion_ce import digest


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--root',type=Path,default=Path('D:/RETECO'))
    cli.add_argument('--repo',type=Path,default=Path(__file__).resolve().parents[1])
    cli.add_argument('--output',type=Path,required=True)
    a=cli.parse_args()
    public=a.repo/'results/analysis'
    data=a.root/'data/track1_tempo'
    rows,_=build(a.repo,a.root/'runs',data,10,include_audit=False)
    views={'train':{},'dev':{}}
    hashes={}
    source_train='rerank_headroom_training_scores_20261125.tar.gz'
    for source in [source_train,'rerank_headroom_temporal_scores_20261125.tar.gz','rerank_headroom_dispersed_scores_20261125.tar.gz']:
        split='train' if source==source_train else 'dev'
        hashes[source]=file_sha(public/source)
        for packet in archived(public/source).values():
            mode=packet['evidence_mode']
            if mode not in ('temporal','dispersed'):
                continue
            for r in packet['per_query']:
                key=identity(r)
                per=views[split].setdefault(key,{})
                assert mode not in per and r['split']==split
                per[mode]=r['scores']
    original=json.loads((public/'evidence_document_repair_20261125.json').read_text())
    assert original['selected']=='restore_0'
    reference={identity(r):r['rankings']['restore_0'] for r in original['dev_per_query']}
    train=[r for r in rows if r['split']=='train']
    dev=[r for r in rows if r['split']=='dev']
    assert len(train)==len(views['train'])==186 and {identity(r) for r in train}==views['train'].keys()
    assert len(dev)==len(views['dev'])==519 and {identity(r) for r in dev}==views['dev'].keys()==reference.keys()
    assert set(views['train']).isdisjoint(views['dev'])
    prepared=[r|reference_features(r['docs'],views['train'][identity(r)]) for r in train]
    model=fit(label(prepared,'train',data))
    assert model.classes_.tolist()==[False,True]
    spec=dict(schema='reteco-restore-0-v1',coefficients=model.coef_[0].tolist(),intercept=float(model.intercept_[0]),
              train_queries=186,ordered_train_candidates_sha256=digest([[*identity(r),r['docs']] for r in train]),
              train_score_archive_sha256=hashes[source_train],
              train_qrels_sha256={d:file_sha(data/d/'qrels_train.txt') for d in sorted({r['domain'] for r in train})})
    spec=json.loads(json.dumps(spec,allow_nan=False))
    head={identity(r):r for r in archived_dev(public)}
    frozen={d:read_trec_run(a.repo/f'runs/maintained_consensus_dev/{d}.trec') for d in sorted({r['domain'] for r in dev})}
    for r in dev:
        policy=compute_reference(r['docs'],views['dev'][identity(r)],spec)
        assert policy==reference[identity(r)],identity(r)
        exported=head[identity(r)].copy()
        del exported['reference']
        exported['reference_inputs']=dict(docs=r['docs'],scores=views['dev'][identity(r)])
        expected=[doc for _,_,doc in frozen[r['domain']][r['qid']]]
        assert predict(exported,spec)==expected,identity(r)
    a.output.write_text(json.dumps(spec,indent=2)+'\n',encoding='utf8')
    print('Verified all 5,190 reference and all 5,190 final TREC positions from TRAIN-only parameters')


if __name__=='__main__':
    main()
