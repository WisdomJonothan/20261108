"""Prepare or rerank the complete two-task CoverageBench CRUX transfer without gold."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

from conditional_residual_retrieval import file_sha, save
from score_query_fusion_ce import digest


BENCH = ('hltcoe/coveragebench','56425842954514a1c8df207f899e8fe8e383dcb3')
CORPUS = ('DylanJHJ/crux-mds-corpus','7c5015616b0527e0707f776bac8c7310b4e5b989')
TASKS = {'duc04': ('CRUX-DUC04','duc04_topics.tsv',50),
         'multinews': ('CRUX-MultiNews','crux_multinews_topics.tsv',100)}
CORPUS_FILES = ('duc04-test-docs.jsonl','multi_news-test-docs.jsonl','multi_news-train-docs.jsonl')


def download(work,source,paths):
    import requests
    from concurrent.futures import ThreadPoolExecutor
    repo,version=source
    url='https://huggingface.co'
    reply=requests.get(f'{url}/api/datasets/{repo}/revision/{version}',params={'blobs':'true'},timeout=40)
    reply.raise_for_status()
    meta=reply.json()
    assert meta['sha']==version
    manifest={entry['rfilename']:entry for entry in meta['siblings']}
    def fetch(name):
        spec=manifest[name]
        # The released MultiNews nugget filename has a final period. Keep the
        # original name in source receipts and use a portable local basename.
        dest=work/'raw'/name.rstrip('.')
        dest.parent.mkdir(exist_ok=True,parents=True)
        temp=dest.with_name(dest.name+'.partial')
        candidate=dest if dest.is_file() else temp
        if not dest.exists():
            with requests.get(f'{url}/datasets/{repo}/resolve/{version}/{name}',stream=True,timeout=(20,100)) as response:
                response.raise_for_status()
                with temp.open('wb') as out:
                    for chunk in response.iter_content(1<<20):
                        out.write(chunk)
        assert candidate.stat().st_size==spec['size'],name
        sig=file_sha(candidate)
        if spec.get('lfs'):
            assert sig==spec['lfs']['sha256'],name
        else:
            blob=hashlib.sha1(f"blob {spec['size']}\0".encode())
            with candidate.open('rb') as stream:
                for block in iter(lambda:stream.read(1<<20),b''):
                    blob.update(block)
            assert blob.hexdigest()==spec['blobId'],name
        if candidate!=dest:
            candidate.replace(dest)
        print('verified',name,spec['size'],flush=True)
        return name,dict(sha256=sig,bytes=spec['size'],revision=version,repository=repo)
    with ThreadPoolExecutor(max_workers=3) as pool:
        return dict(pool.map(fetch,paths))


def prepare(work,public):
    names=[]
    for task,topic,_ in TASKS.values():
        names.extend(['topics/'+topic, f'ranking/{task}/Initial-Retrieval/initial_qwen3.run'])
    sources=download(work,BENCH,names)
    sources.update(download(work,CORPUS,['collections/'+f for f in CORPUS_FILES]))
    inputs,rows,queries=[],[],[]
    for domain,(task,topic,n) in TASKS.items():
        questions={}
        for line in (work/'raw/topics'/topic).read_text(encoding='utf8').splitlines():
            q,text=line.split('\t',1)
            assert q not in questions and text.strip()
            questions[q]=text
        ranking=defaultdict(list)
        for line in (work/f'raw/ranking/{task}/Initial-Retrieval/initial_qwen3.run').read_text().splitlines():
            q,_,d,pos,value,_=line.split()
            if int(pos)<=100:
                ranking[q].append((int(pos),d,float(value)))
        assert set(questions)==ranking.keys() and len(questions)==n
        for q,text in questions.items():
            ranked=sorted(ranking[q])
            pos,docs,values=map(list,zip(*ranked,strict=True))
            assert pos==list(range(1,101)) and len(set(docs))==100
            assert all(a>=b for a,b in zip(values,values[1:]))
            inputs.append(dict(dataset='crux',domain=domain,qid=q,query=text,docs=docs))
            rows.append(dict(qid=q,domain=domain,docs=docs,dense=values))
            queries.append(dict(qid=q,query=text))
    assert len({r['qid'] for r in rows})==150
    needed={d for r in rows for d in r['docs']}
    found={}
    corpus_rows={}
    for filename in CORPUS_FILES:
        count=0
        with (work/'raw/collections'/filename).open(encoding='utf8') as f:
            for line in f:
                item=json.loads(line)
                count+=1
                if item['id'] in needed:
                    content=item['contents']
                    assert item['id'] not in found or found[item['id']]==content
                    found[item['id']]=content
        corpus_rows[filename]=count
    assert needed==found.keys(),sorted(needed-found.keys())[:10]
    folder=work/'data/crux'
    folder.mkdir(parents=True,exist_ok=True)
    corpus=folder/'documents.jsonl'
    with corpus.open('w',encoding='utf8',newline='\n') as f:
        for d,text in sorted(found.items()):
            f.write(json.dumps(dict(id=d,content=text),ensure_ascii=False)+'\n')
    pinned=json.loads((public/'freshstack_godot_lock_20261203.json').read_text())
    lock=dict(source=sources,source_corpus_rows=corpus_rows,candidate_documents=len(found),queries=len(rows),
              corpus_sha256=file_sha(corpus),query_rows_sha256=digest(queries),input_sha256=digest(inputs),
              query_text_hashes={r['qid']:digest(r['query']) for r in queries},
              zero_sha256=pinned['zero_sha256'],tuned_sha256=pinned['tuned_sha256'],
              ranking_scope='External CoverageBench CRUX published dense top 100, matched original and RETECO-tuned CE')
    save(work/'retrieval.json.gz',dict(rows=rows,sha256=digest(rows),query_rows_sha256=lock['query_rows_sha256'],
                                      corpus_sha256=lock['corpus_sha256']))
    save(work/'ce-inputs.private.json.gz',dict(rows=inputs,input_sha256=digest(inputs),
         query_sha256=digest([{k:r[k] for k in ('dataset','domain','qid','query')} for r in inputs])))
    payload=json.dumps(lock,indent=2)+'\n'
    (work/'lock.json').write_text(payload,encoding='utf8')
    (public/'coveragebench_crux_lock_20261203.json').write_text(payload,encoding='utf8')
    print('Prepared',len(rows),'queries /',len(found),'unique candidate passages',flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('prepare','rank'))
    cli.add_argument('--work',type=Path,required=True)
    cli.add_argument('--public',type=Path,default=Path(__file__).resolve().parents[1]/'results/analysis')
    cli.add_argument('--zero',type=Path)
    cli.add_argument('--tuned',type=Path)
    cli.add_argument('--gpu-fraction',type=float,default=.12)
    a=cli.parse_args()
    if a.stage=='prepare':
        prepare(a.work,a.public)
    else:
        from run_freshstack_godot import rerank
        lock=json.loads((a.work/'lock.json').read_text())
        assert file_sha(a.work/'data/crux/documents.jsonl')==lock['corpus_sha256']
        rerank(a.work,a.zero,a.tuned,lock,device='cuda',gpu_fraction=a.gpu_fraction)
