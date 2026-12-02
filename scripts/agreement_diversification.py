"""Freeze matched text-diversification rankings before grading a complete study."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from conditional_residual_retrieval import file_sha, load, save
from score_query_fusion_ce import digest


def policies(dense, ce, fusion, texts):
    n=len(fusion)
    assert n==len(set(fusion))==100 and set(fusion)==set(dense)==set(ce)
    # Indices now follow the original fused order, including the tie-break.
    dense_pos={d:i for i,d in enumerate(dense)}
    ce_pos={d:i for i,d in enumerate(ce)}
    a=np.array([dense_pos[d] for d in fusion])
    b=np.array([ce_pos[d] for d in fusion])
    precedes=(a[:,None]<a[None,:]) & (b[:,None]<b[None,:])
    assert not np.any(np.tril(precedes))
    encoder=TfidfVectorizer(ngram_range=(1,2),sublinear_tf=True,stop_words='english')
    try:
        x=encoder.fit_transform([texts[d] for d in fusion])
        similarity=(x @ x.T).toarray()
    except ValueError as err:
        if 'empty vocabulary' not in str(err):
            raise
        similarity=np.zeros((n,n))
    relevance=(n-1-np.arange(n))/(n-1)
    ranks={'baseline':fusion}
    inversions={}
    for arm in ('mmr','restricted'):
        remain=np.ones(n,dtype=bool)
        redundancy=np.zeros(n)
        chosen=[]
        for _ in range(20):
            allowed=remain if arm=='mmr' else remain & ~precedes[remain].any(axis=0)
            assert allowed.any()
            pick=int(np.argmax(np.where(allowed,relevance-redundancy,-np.inf)))
            chosen.append(pick)
            remain[pick]=False
            np.maximum(redundancy,similarity[pick],out=redundancy)
        order=chosen+np.flatnonzero(remain).tolist()
        pos=np.argsort(order)
        inversions[arm]=int((precedes & (pos[:,None]>pos[None,:])).sum())
        ranks[arm]=[fusion[i] for i in order]
    assert inversions['restricted']==0 and all(len(set(s))==n for s in ranks.values())
    return ranks,inversions,int(precedes.sum())


def sources(public,root,study):
    if study=='native':
        pathlist=[public/f'native_crossfit_fold{i}_rankings_20261203.json.gz' for i in range(3)]
        if not all(p.exists() for p in pathlist):
            raise SystemExit('Awaiting all three held folds.')
        plan=json.loads((public/'native_crossfit_assignment_20261203.json').read_text())
        assert digest(plan['rows'])==plan['sha256']
        assignment={(r['domain'],r['qid']):r['fold'] for r in plan['rows']}
        ranks,corpora,hashes=[],{},{}
        for i,p in enumerate(pathlist):
            bank=load(p)
            assert digest(bank['rows'])==bank['sha256'] and bank['assignment_sha256']==plan['sha256']
            for r in bank['rows']:
                assert assignment[r['domain'],r['qid']]==i
                ranks.append((r['domain'],r))
                corpora[r['domain']]=root/'data/track1_tempo'/r['domain']/'documents.jsonl'
            hashes[p.name]=file_sha(p)
        assert len(ranks)==1211 and {(d,r['qid']) for d,r in ranks}==assignment.keys()
        text_lock=json.loads((public/'native_token_match_lock_20261203.json').read_text())
        assert text_lock['assignment_sha256']==plan['sha256']
        corpus_hashes=text_lock['source_corpora']
    else:
        prefix='coveragebench_crux' if study=='crux' else 'freshstack_godot'
        rank_path=public/f'{prefix}_rankings_20261203.json.gz'
        if not rank_path.is_file():
            raise SystemExit('Awaiting the complete original predictions.')
        bank=load(rank_path)
        lock=json.loads((public/f'{prefix}_lock_20261203.json').read_text())
        assert digest(bank['rows'])==bank['sha256'] and [r['qid'] for r in bank['rows']]==list(lock['query_text_hashes'])
        ret=load(public/f'{prefix}_retrieval_20261203.json.gz')
        assert digest(ret['rows'])==ret['sha256']==bank['retrieval_sha256']
        ranks=[]
        for s,r in zip(ret['rows'],bank['rows'],strict=True):
            assert r['qid']==s['qid'] and r['dense']==s['docs']
            ranks.append((s.get('domain','Godot4'),r))
        src=root/'experiments'/f"{prefix.replace('_','-')}-20261203"/'data'/study/'documents.jsonl'
        corpora={d:src for d,_ in ranks}
        corpus_hashes={d:lock['corpus_sha256'] for d in corpora}
        hashes={rank_path.name:file_sha(rank_path)}
    return ranks,corpora,corpus_hashes,hashes


def freeze(public,root,study):
    began,cpu=perf_counter(),process_time()
    inputs,corpora,corpus_hashes,hashes=sources(public,root,study)
    sets=defaultdict(set)
    for d,r in inputs:
        sets[corpora[d]].update(r['dense'])
    documents={}
    for path,wanted in sets.items():
        expected={corpus_hashes[d] for d in corpora if corpora[d]==path}
        assert expected=={file_sha(path)}
        keep={}
        with path.open(encoding='utf8') as stream:
            for line in stream:
                d=json.loads(line)
                if d['id'] in wanted:
                    keep[d['id']]=d['content']
        assert keep.keys()==wanted
        documents[path]=keep
    source_seconds=perf_counter()-began
    rows=[]
    for domain,r in inputs:
        tick=perf_counter()
        ranked,inversions,total=policies(r['dense'],r['ranks']['tuned/ce'],r['ranks']['tuned/fusion'],documents[corpora[domain]])
        rows.append(dict(domain=domain,qid=r['qid'],ranks=ranked,unanimous_pairs=total,
                         inverted_unanimous_pairs=inversions,policy_seconds=perf_counter()-tick))
    cost=dict(source_and_preparation_seconds=source_seconds,wall_seconds=perf_counter()-began,
              process_cpu_seconds=process_time()-cpu,neural_forwards=0,prompt_tokens=0,model_input_tokens=0,gpu_seconds=0)
    save(public/f'agreement_diversification_{study}_rankings_20261203.json.gz',
         dict(rows=rows,sha256=digest(rows),sources=hashes,corpus_sha256=corpus_hashes,actual_cost=cost))
    print(study,len(rows),'queries; seconds',cost['wall_seconds'],flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('study',choices=('native','crux','godot'))
    cli.add_argument('--public',type=Path,default=Path(__file__).resolve().parents[1]/'results/analysis')
    cli.add_argument('--root',type=Path,default=Path('D:/RETECO'))
    a=cli.parse_args()
    freeze(a.public,a.root,a.study)
