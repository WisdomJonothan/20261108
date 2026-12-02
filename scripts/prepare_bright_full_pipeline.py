"""Download pinned BRIGHT corpora; expose only legal query inputs, never gold."""
import hashlib
import json
import re
from pathlib import Path
from time import perf_counter
import requests

REVISION='8c3fa985016abc6b0e914d82dd01950e0669c0b7'
DOMAINS=('biology','earth_science','economics','psychology','robotics','stackoverflow',
         'sustainable_living','pony','leetcode','aops','theoremqa_questions','theoremqa_theorems')


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def download_ranges(session,relative,target,expected):
    """A mirror is transport only; validate against pinned official LFS bytes."""
    part=target.with_suffix('.download')
    offset=part.stat().st_size if part.exists() else 0
    size=expected['size']
    if offset>size:
        raise ValueError('Partial download exceeds pinned source size')
    with part.open('ab') as stream:
        while offset<size:
            end=min(offset+4*1024*1024,size)-1
            for attempt in range(6):
                host='hf-mirror.com' if attempt%2==0 else 'huggingface.co'
                url=f'https://{host}/datasets/xlangai/BRIGHT/resolve/{REVISION}/{relative}?download=true&part={offset}&attempt={attempt}'
                try:
                    response=session.get(url,headers={'Range':f'bytes={offset}-{end}'},timeout=(15,30))
                    response.raise_for_status()
                    break
                except requests.RequestException:
                    print('Retry pinned range',relative,offset,'attempt',attempt+1,flush=True)
                    if attempt==5:
                        raise
            content_range=response.headers.get('Content-Range','')
            if response.status_code!=206 or not content_range.startswith(f'bytes {offset}-'):
                raise ValueError('Transport did not honor the requested pinned byte range')
            data=response.content
            if len(data)!=end-offset+1:
                raise ValueError('Incomplete source byte range')
            stream.write(data)
            stream.flush()
            offset+=len(data)
            print('Pinned byte range',relative,offset,'/',size,flush=True)
    assert sha(part)==expected['lfs']['oid'], 'Pinned official LFS checksum mismatch'
    part.replace(target)


def main():
    import pyarrow.parquet as pq
    started=perf_counter()
    work=Path('D:/RETECO/experiments/bright-full-pipeline-20261202')
    work.mkdir(exist_ok=True)
    session=requests.Session()
    session.proxies.update({'https':'http://127.0.0.1:12334'})
    metadata={}
    for kind in ('documents','examples'):
        response=session.get(f'https://huggingface.co/api/datasets/xlangai/BRIGHT/tree/{REVISION}/{kind}',timeout=30)
        response.raise_for_status()
        metadata.update({r['path']:r for r in response.json()})
    sources=[]
    for domain in DOMAINS:
        folder=work/domain
        folder.mkdir(exist_ok=True)
        for kind in ('documents','examples'):
            relative=f'{kind}/{domain}-00000-of-00001.parquet'
            target=folder/(kind+'.private.parquet')
            expected=metadata[relative]
            if not target.exists() and expected['size']>8*1024*1024:
                download_ranges(session,relative,target,expected)
            if not target.exists():
                part=target.with_suffix('.download')
                url=f'https://huggingface.co/datasets/xlangai/BRIGHT/resolve/{REVISION}/{relative}'
                with session.get(url,stream=True,timeout=(30,120)) as response:
                    response.raise_for_status()
                    with part.open('wb') as output:
                        for data in response.iter_content(1024*1024):
                            output.write(data)
                part.replace(target)
            assert target.stat().st_size==expected['size']
            if expected.get('lfs'):
                assert sha(target)==expected['lfs']['oid']
            sources.append(dict(domain=domain,kind=kind,path=relative,bytes=target.stat().st_size,sha256=sha(target)))
        corpus=folder/'data/track1_tempo'/domain
        corpus.mkdir(parents=True,exist_ok=True)
        documents=pq.read_table(folder/'documents.private.parquet',columns=['id','content'])
        destination=corpus/'documents.jsonl'
        if not destination.exists():
            with destination.open('w',encoding='utf8') as stream:
                for row in documents.to_pylist():
                    stream.write(json.dumps(row,ensure_ascii=False)+'\n')
        # Column projection prevents reasoning, answers and relevance fields entering preparation.
        examples=pq.read_table(folder/'examples.private.parquet',columns=['id','query','excluded_ids']).to_pylist()
        query_file=folder/'queries.private.json'
        query_file.write_text(json.dumps(examples,ensure_ascii=False),encoding='utf8')
        sources.append(dict(domain=domain,kind='prepared',documents=len(documents),queries=len(examples),
                            corpus_sha256=sha(destination),legal_query_sha256=sha(query_file)))
        print('BRIGHT corpus and legal query inputs',domain,len(documents),len(examples),flush=True)
    result=dict(dataset='xlangai/BRIGHT',revision=REVISION,sources=sources,seconds=perf_counter()-started,
                no_gold_read=True,scope='All official short-document corpora, no generated reasoning or answer inputs')
    destination=Path(__file__).resolve().parents[1]/'results/analysis/bright_full_pipeline_sources_20261202.json'
    destination.write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')


if __name__=='__main__':
    main()
