"""Acquire pinned releases and create an inference package with projected fields."""
import argparse
import hashlib
import json
from pathlib import Path

import pyarrow.parquet as pq
import requests

from score_query_fusion_ce import digest


FILES={
    'corpus':('069f66dc323e163b48b10d08408d282733d4393b','train',33422376,
              '2e3f700c033c3f5dc6cdc4dd05c7e402baca1b7c4f9ed87a274ce73f4b6ffa41'),
    'queries':('023ac3a14caf9d6ebb13d01adcfb8fa05e5a9630','test',291414,
                '04bda2c8693969729c28e77b675837692f915f459a1848e6337a1801707f1e38')}


def checksum(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def acquire(work,name,proxy):
    revision,split,size,expected=FILES[name]
    path=work/'raw'/(name+'.parquet')
    path.parent.mkdir(parents=True,exist_ok=True)
    if not path.exists():
        url=f'https://huggingface.co/datasets/freshstack/{name}-oct-2024/resolve/{revision}/godot/{split}-00000-of-00001.parquet'
        partial=path.with_suffix('.download')
        with requests.get(url,params={'download':'true'},proxies={'https':proxy} if proxy else None,
                          stream=True,timeout=(20,90)) as response:
            response.raise_for_status()
            with partial.open('wb') as stream:
                for chunk in response.iter_content(1024*1024):
                    stream.write(chunk)
        assert partial.stat().st_size==size and checksum(partial)==expected
        partial.replace(path)
    assert path.stat().st_size==size and checksum(path)==expected
    return path


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--work',type=Path,default=Path('D:/RETECO/experiments/freshstack-godot-20261203'))
    cli.add_argument('--public',type=Path,default=Path(__file__).resolve().parents[1]/'results/analysis')
    cli.add_argument('--proxy')
    a=cli.parse_args()
    corpus=acquire(a.work,'corpus',a.proxy)
    queries=acquire(a.work,'queries',a.proxy)
    docs=a.work/'data/godot/documents.jsonl'
    docs.parent.mkdir(parents=True,exist_ok=True)
    release={}
    repeated={}
    count=0
    for batch in pq.ParquetFile(corpus).iter_batches(columns=['_id','text'],batch_size=512):
        for record in batch.to_pylist():
            doc=str(record['_id'])
            text=record['text']
            assert isinstance(text,str)
            if doc in release:
                repeated.setdefault(doc,[digest(release[doc])]).append(digest(text))
            release[doc]=text
            count+=1
    assert (count,len(release),len(repeated))==(25482,25477,4)
    tmp=docs.with_suffix('.partial')
    with tmp.open('w',encoding='utf8',newline='\n') as f:
        for doc,text in release.items():
            f.write(json.dumps(dict(id=doc,content=text),ensure_ascii=False)+'\n')
    if docs.exists():
        assert checksum(docs)==checksum(tmp)
    tmp.replace(docs)
    texts=[]
    for r in pq.read_table(queries,columns=['query_id','query_title','query_text']).to_pylist():
        texts.append(dict(qid=str(r['query_id']),query=r['query_title']+' '+r['query_text']))
    assert len({r['qid'] for r in texts})==len(texts)==99
    target=a.work/'queries.private.json'
    target.write_text(json.dumps(texts,ensure_ascii=False),encoding='utf8')
    model_lock=json.loads((a.public/'bright_full_pipeline_query_lock_20261202.json').read_text())
    plan=dict(source={k:dict(revision=x[0],archive_sha256=x[3]) for k,x in FILES.items()},domain='godot',
              corpus_sha256=checksum(docs),documents=len(release),source_rows=count,duplicate_text_hashes=repeated,
              queries=len(texts),query_rows_sha256=digest(texts),
              query_text_hashes={r['qid']:digest(r['query']) for r in texts},
              dense_sha256='36bfa45da00eb762ef9feebe4cff315ec779efadd08da11846bef5ba5b59b8f8',
              tokenizer_sha256='d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66',
              zero_sha256=model_lock['zero_ce_sha256'],tuned_sha256=model_lock['canonical_ce_sha256'])
    for out in (a.work/'lock.json',a.public/'freshstack_godot_lock_20261203.json'):
        if out.exists():
            assert json.loads(out.read_text())==plan
        out.write_text(json.dumps(plan,indent=2)+'\n',encoding='utf8')
    print('Projected source inputs',len(release),len(texts),plan['query_rows_sha256'])


if __name__=='__main__':
    main()
