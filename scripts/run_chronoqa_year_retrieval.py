"""Build a native-model full-corpus retrieval and fixed-pool temporal regrading job."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from prepare_chronoqa_years import checksum
from prepare_scifact_cutoff import mxbai
from run_longmemeval_date_binding import read,write
from search_locked_native_index import digest,exact


def pack(work):
    manifest=json.loads((work/'corpus-manifest.json').read_text(encoding='utf8'))
    lock=json.loads((work/'topics-lock.json').read_text(encoding='utf8'))
    topics=json.loads((work/'topics.private.json').read_text(encoding='utf8'))
    assert checksum(work/'topics.private.json')==lock['input_sha256']
    assert [r['qid'] for r in topics]==[r['qid'] for r in lock['rows']]
    rows=[dict(qid=r['qid']+'-'+view,query=text) for r in topics for view,text in r['views'].items()]
    assert len(rows)==920
    write(work/'queries.private.json.gz',dict(rows=rows,sha256=digest(rows)))
    weights=json.loads((work/'weights.json').read_text(encoding='utf8'))
    (work/'lock.json').write_text(json.dumps(dict(dataset='chronoqa',corpus_sha256=manifest['corpus_sha256'],
        model_sha256=weights['model_sha256'],query_sha256=digest(rows)),indent=2)+'\n',encoding='utf8')


def search(work):
    config=json.loads((work/'lock.json').read_text(encoding='utf8'))
    docs=work/'data/chronoqa/documents.jsonl'
    assert checksum(docs)==config['corpus_sha256']
    with docs.open(encoding='utf8') as f:
        ids=[json.loads(l)['id'] for l in f]
    enc=json.loads((work/'mxbai-cost.json').read_text(encoding='utf8'))
    assert checksum(work/'mxbai-docs.npy')==enc['document_sha256'] and checksum(work/'mxbai-queries.npy')==enc['vector_sha256']
    bank=read(work/'queries.private.json.gz')
    assert bank['sha256']==digest(bank['rows'])==config['query_sha256']
    vectors=np.load(work/'mxbai-docs.npy',mmap_mode='r');queries=np.load(work/'mxbai-queries.npy')
    assert len(vectors)==len(ids)==len(set(ids)) and len(queries)==len(bank['rows'])
    rows=[];ce=[];pools={};clocks=[]
    with threadpool_limits(limits=4):
        for i in range(0,len(queries),8):
            tick=perf_counter()
            block=queries[i:i+8]@vectors.T
            for j,scores in enumerate(block):
                src=bank['rows'][i+j];qid,view=src['qid'].rsplit('-',1)
                order=exact(scores,1000)
                ranking=[ids[k] for k in order]
                rows.append(dict(qid=qid,view=view,docs=ranking,scores=scores[order].tolist()))
                if view=='original':pools[qid]=ranking[:100]
                ce.append(dict(dataset='chronoqa',domain='chronoqa',qid=src['qid'],query=src['query'],docs=pools[qid]))
            clocks.append(perf_counter()-tick)
    write(work/'retrieval.json.gz',dict(rows=rows,sha256=digest(rows),corpus_sha256=config['corpus_sha256'],
          encoder=enc,search_seconds=sum(clocks),batch=8,query_sha256=bank['sha256']))
    write(work/'ce-inputs.private.json.gz',dict(rows=ce,input_sha256=digest(ce),query_sha256=bank['sha256']))
    print('Locked',len(rows),'searches in',sum(clocks),'s',flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('pack','encode','search'))
    cli.add_argument('--work',type=Path,required=True)
    cli.add_argument('--model',type=Path)
    a=cli.parse_args()
    if a.stage=='pack':pack(a.work)
    elif a.stage=='encode':mxbai(a.work,a.model)
    else:search(a.work)
