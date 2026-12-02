"""Prepare explicitly privileged positive-only tail windows for a TRAIN diagnostic."""
import collections
import hashlib
import json
from pathlib import Path
from time import perf_counter
import numpy as np

from conditional_residual_retrieval import load,save,file_sha
from lib_reteco import load_qrels
from score_query_fusion_ce import digest


def main():
    from transformers import AutoTokenizer
    root=Path('D:/RETECO')
    work=root/'experiments/dense-prefix-screen-20261202'
    work.mkdir(exist_ok=True)
    if (work/'prepared.private.json.gz').exists():
        raise ValueError('Preserve the locked existing diagnostic')
    start=perf_counter()
    old=load(root/'experiments/adapted-probe-bge-20261202/retrieval.json.gz')
    assert digest(old['rows'])==old['sha256']
    source=root/'experiments/query-data-coverage-20261130'
    metadata=json.loads((source/'merged-vectors/summary.json').read_text(encoding='utf8'))
    vector_path=source/'seed431/vectors-large_e8.npy'
    source_vectors=np.load(vector_path)
    lookup={(r['domain'],r['qid'],str(r['size'])):i for i,r in enumerate(metadata['queries'])}
    assert len(lookup)==len(source_vectors)==len(metadata['queries'])
    vectors=np.array([source_vectors[lookup[r['domain'],r['qid'],r['cohort']]] for r in old['rows']])
    np.save(work/'query-vectors.npy',vectors)
    provenance=load(root/'experiments/conditional-residual-retrieval-20261202/prepared.json.gz')['document_provenance']
    tokenizer=AutoTokenizer.from_pretrained(root/'models/mxbai-embed-large-v1',local_files_only=True)
    selected=collections.defaultdict(list)
    for i,r in enumerate(old['rows']):
        selected[r['domain']].append((i,r))
    documents,rows,identities=[],[],{}
    counts=collections.Counter()
    for domain,queries in sorted(selected.items()):
        labels=load_qrels(root/'data/track1_tempo'/domain,'train')
        wanted={doc for _,r in queries for doc,rel in labels[r['qid']].items() if rel>0}
        ids,content=[],{}
        corpus=root/f'data/track1_tempo/{domain}/documents.jsonl'
        h=hashlib.sha256()
        with corpus.open('rb') as stream:
            for line in stream:
                h.update(line)
                doc=json.loads(line)
                ids.append(doc['id'])
                if doc['id'] in wanted:
                    content[doc['id']]=doc['content']
        assert wanted<=set(content)
        assert digest(ids)==provenance[domain]['ordered_ids_sha256']
        path=root/'emb'/f'doc_emb_mxbai_{len(ids)}.npy'
        assert file_sha(path)==provenance[domain]['embedding_sha256']
        matrix=np.load(path,mmap_mode='r')
        index={doc:i for i,doc in enumerate(ids)}
        for doc in sorted(wanted,key=index.__getitem__):
            raw=content[doc]
            clipped=raw[:51200]
            ids0=tokenizer(clipped,add_special_tokens=False,truncation=True,max_length=6270)['input_ids']
            windows=[]
            for offset in range(0,max(1,len(ids0)),384):
                windows.append(dict(start=offset,content_ids=ids0[offset:offset+510]))
                if offset+510>=len(ids0):
                    break
            assert len(windows)<=16
            documents.append(dict(domain=domain,docid=doc,file_order=index[doc],windows=windows,
                                  character_cap_binds=len(raw)>51200,token_cap_reached=len(ids0)==6270))
            counts['positive_documents']+=1
            counts['windows']+=len(windows)
            counts['tail_windows']+=len(windows)-1
            counts['character_cap_binds']+=len(raw)>51200
            counts['token_cap_reached']+=len(ids0)==6270
        for i,r in queries:
            positives={d for d,rel in labels[r['qid']].items() if rel>0}
            union=list(dict.fromkeys([*r['pools']['original'],*sorted(positives,key=index.__getitem__) ]))
            archived=dict(zip(r['docs'],r['dense'],strict=True))
            head=[archived[d] if d in archived else float(vectors[i]@matrix[index[d]]) for d in union]
            rows.append(dict(domain=domain,qid=r['qid'],cohort=r['cohort'],query_vector_index=i,
                             original=r['pools']['original'],positives=sorted(positives),docs=union,
                             original_scores=head,file_orders=[index[d] for d in union]))
        identities[domain]=dict(corpus_sha256=h.hexdigest(),embedding_sha256=provenance[domain]['embedding_sha256'],
                                train_qrels_sha256=file_sha(root/f'data/track1_tempo/{domain}/qrels_train.txt'))
        print('Privileged TRAIN positive tail preparation',domain,len(queries),len(wanted),flush=True)
    model=root/'models/mxbai-embed-large-v1'
    payload=dict(rows=rows,documents=documents,sha256=digest([rows,documents]),
                 query_vectors_sha256=file_sha(work/'query-vectors.npy'),source_query_vectors_sha256=file_sha(vector_path),
                 model_sha256=file_sha(model/'model.safetensors'),tokenizer_sha256=file_sha(model/'tokenizer.json'),
                 counts=dict(counts),source_identities=identities,seconds=perf_counter()-start,
                 scope='Privileged optimistic TRAIN screening, positive tails only; never a deployable retrieval run')
    save(work/'prepared.private.json.gz',payload)
    public={k:v for k,v in payload.items() if k not in ('rows','documents')}
    public['queries']=[{k:r[k] for k in ('domain','qid','cohort')} for r in rows]
    public['document_windows']=[dict(domain=d['domain'],docid=d['docid'],windows=len(d['windows'])) for d in documents]
    save(root/'github_repo/results/analysis/dense_prefix_screen_preparation_20261202.json.gz',public)
    print('Dense prefix screening prepared',dict(counts),flush=True)


if __name__=='__main__':
    main()
