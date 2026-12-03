"""Prepare fixed candidate-vector groups for joint query and document adaptation."""
import argparse
import json
from pathlib import Path

import numpy as np

from check_head_release import label_bank
from conditional_residual_retrieval import DOMAINS,file_sha,load,save
from evaluate_fixed_pool_cutoff import PUBLIC
from score_query_fusion_ce import digest


def prepare(root,work,queries):
    work.mkdir(exist_ok=True,parents=True)
    split=json.loads((PUBLIC/'native_crossfit_assignment_20261203.json').read_text(encoding='utf8'))
    assert digest(split['rows'])==split['sha256']
    full=split['rows'];labels=label_bank(full,root/'data/track1_tempo',None,'reteco')
    with np.load(queries) as data:
        assert data['split'].item()=='train'
        keys=[tuple(pair) for pair in data['keys'].tolist()]
        vectors=data['vectors'];qvectors=dict(zip(keys,vectors,strict=True))
    assert len(qvectors)==len(full)==1211
    teacher={};teacher_sha=set();checks={}
    for fold in range(3):
        source=load(root/f'experiments/native-crossfit-20261203/fold{fold}/zero-scores.json.gz')
        assert digest(source['rows'])==source['row_sha256']
        checks[str(fold)]=source['row_sha256'];teacher_sha.add(source['model_sha256'])
        for r in source['rows']:
            k=r['domain'],r['qid'];assert k not in teacher
            teacher[k]=(fold,r['docs'],[v['score'] for v in r['documents']])
    assert len(teacher_sha)==1 and len(teacher)==len(full)
    provenance=load(root/'experiments/query-data-coverage-20261130/prepared/prepared.json.gz')['document_cache_provenance']
    rows=[];ce=[];queries_out=[]
    for record in full:
        key=record['domain'],record['qid']
        fold,docs,logits=teacher[key]
        assert fold==record['fold'] and len(docs)==len(set(docs))==len(logits)==100
        gold=labels[key]
        group=docs+sorted(gold-set(docs))
        rows.append(dict(**record,group=group,gold=[doc in gold for doc in group],n_positive=len(gold)))
        ce.append(logits);queries_out.append(qvectors[key])
    width=max(len(r['group']) for r in rows)
    target=work/'group-vectors.npy'
    out=np.lib.format.open_memmap(target,mode='w+',shape=(len(rows),width,1024),dtype=np.float32)
    index_files={}
    for d in DOMAINS:
        with (root/'data/track1_tempo'/d/'documents.jsonl').open(encoding='utf8') as stream:
            ids=[json.loads(l)['id'] for l in stream]
        idx={doc:i for i,doc in enumerate(ids)}
        p=root/'emb'/f'doc_emb_mxbai_{len(ids)}.npy'
        expected=provenance[d]['embedding_fingerprint']['legacy_cache_sha256']
        assert digest(ids)==provenance[d]['ordered_ids_sha256'] and file_sha(p)==expected and len(idx)==len(ids)
        bank=np.load(p,mmap_mode='r');assert bank.shape==(len(ids),1024)
        for i,r in enumerate(rows):
            if r['domain']==d:
                out[i,:len(r['group'])]=bank[[idx[x] for x in r['group']]]
        index_files[d]=dict(documents=len(ids),ids_sha256=digest(ids),vector_sha256=expected)
    out.flush();del out
    q=np.asarray(queries_out);assert np.all(np.abs(np.linalg.norm(q,axis=1)-1)<.002)
    np.save(work/'query-vectors.npy',q)
    np.save(work/'teacher.npy',np.array(ce,np.float32))
    save(work/'groups.private.json.gz',dict(rows=rows,sha256=digest(rows)))
    manifest=dict(queries=len(rows),width=width,fold_sha256=split['sha256'],row_sha256=digest(rows),
        feature_sha256={n:file_sha(work/n) for n in ('group-vectors.npy','query-vectors.npy','teacher.npy')},
        original_query_cache_sha256=file_sha(queries),teacher_weight_sha256=teacher_sha.pop(),teacher_scores_sha256=checks,
        corpus=index_files,domain_count=len(DOMAINS),total_docs=sum(x['documents'] for x in index_files.values()),
        queries_with_positive=sum(r['n_positive']>0 for r in rows))
    assert manifest['total_docs']==1167159
    (work/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf8')
    (PUBLIC/'two_sided_dense_input_lock_20261203.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf8')
    print('Prepared',len(rows),'groups, width',width,'and',manifest['total_docs'],'corpus documents')


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--root',type=Path,default=Path('D:/RETECO'));cli.add_argument('--work',type=Path,required=True)
    cli.add_argument('--query-cache',type=Path,required=True)
    a=cli.parse_args();prepare(a.root,a.work,a.query_cache)
