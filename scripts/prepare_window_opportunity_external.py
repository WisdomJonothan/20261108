"""Lock existing external pools for the native window-opportunity protocol."""
import argparse
import gzip
import json
from pathlib import Path
import shutil

import numpy as np
from threadpoolctl import threadpool_limits
from lib_reteco import load_corpus
from score_query_fusion_ce import digest


def load(path):
    with gzip.open(path,'rt',encoding='utf8') as f:
        return json.load(f)


def save(path,value):
    with gzip.open(path,'wt',encoding='utf8') as f:
        json.dump(value,f,ensure_ascii=False,allow_nan=False)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--root',type=Path,required=True)
    cli.add_argument('--work',type=Path,required=True)
    cli.add_argument('--manifest',type=Path,required=True)
    args=cli.parse_args()
    summary={}
    for dataset in ('musique','multihop_news'):
        source=args.root/'experiments/ordinary-nomination-confirmation-20261201'/dataset
        study=args.root/'experiments/query-data-coverage-20261130/confirmation'/dataset
        inputs=load(source/'input.private.json.gz')
        assert digest(inputs['rows'])==inputs['input_sha256']
        previous=load(source/'ce.private.json.gz')
        assert digest(previous['rows'])==previous['row_sha256']
        reference=load(source/'predictions.json.gz')
        assert digest(reference['rows'])==reference['sha256']
        profile=json.loads((source/'encoder/summary.json').read_text(encoding='utf8'))
        assert profile['query_sha256']==inputs['query_sha256']
        ids,_=load_corpus(study/'data/track1_tempo'/dataset)
        mat=np.load(study/f'emb/doc_emb_mxbai_{len(ids)}.npy',mmap_mode='r')
        queries=np.load(source/'encoder/vectors-adapted.npy')
        scores=queries@mat.T
        lookup={doc:i for i,doc in enumerate(ids)}
        rows=[]
        for given,ce,ref,sc in zip(inputs['rows'],previous['rows'],reference['rows'],scores,strict=True):
            assert given['qid']==ce['qid']==ref['qid']
            assert given['domain']==ce['domain']==ref['domain']
            assert given['docs']==ce['docs']
            pool=given['docs']
            dense=np.array([sc[lookup[d]] for d in pool],dtype=float)
            logits=np.array([d['score'] for d in ce['documents']])
            values=(dense-dense.mean())/dense.std()+(logits-logits.mean())/logits.std()
            head=[pool[i] for i in np.argsort(-values,kind='stable')[:10]]
            assert head==ref['ranks']['current'], 'External matched baseline changed'
            rows.append(dict(qid=given['qid'],domain=given['domain'],cohort=dataset+str(len(inputs['rows'])),
                             docs=pool,pools={'original':pool},scores={'original':dense.tolist()}))
        work=args.work/dataset
        work.mkdir(parents=True,exist_ok=True)
        for old,new in (('input.private.json.gz','ce-inputs.private.json.gz'),('ce.private.json.gz','ce.private.json.gz')):
            destination=work/new
            if destination.exists():
                assert destination.read_bytes()==(source/old).read_bytes()
            else:
                shutil.copyfile(source/old,destination)
        packet=dict(rows=rows,sha256=digest(rows),encoder=profile,
                    source_rankings_sha256=reference['sha256'],dataset=dataset,
                    source_documents=str(study/'data/track1_tempo'))
        save(work/'retrieval.json.gz',packet)
        summary[dataset]=dict(n=len(rows),domain_counts={d:sum(r['domain']==d for r in rows) for d in sorted({r['domain'] for r in rows})},
                              input_sha256=inputs['input_sha256'],retrieval_sha256=packet['sha256'],
                              reference_sha256=reference['sha256'],matched_heads=True,
                              qids=[r['qid'] for r in rows],role='Previously used exploratory transfer panel')
        print(dataset,len(rows),'original heads all reproduced',flush=True)
    args.manifest.write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf8')


if __name__=='__main__':
    with threadpool_limits(limits=2):
        main()
