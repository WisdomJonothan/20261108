"""Prepare a language-specific reference-year intervention on independent ChronoQA."""
import argparse
import csv
from datetime import date
import hashlib
import gzip
import io
import json
from pathlib import Path
import re
from urllib.parse import urlsplit, urlunsplit
import zipfile


YEARS = {'前年':-2, '去年':-1, '今年':0, '明年':1, '后年':2}
PATTERN = re.compile('|'.join(YEARS))
RAW_MD5 = '36ba176069568f32cb96d69c66117698'
QA_MD5 = '63029d6c5cdb24b0a3e1c5731d2d99b3'


def sha(text):
    return hashlib.sha256(text.encode('utf8')).hexdigest()


def checksum(path, algorithm='sha256'):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,algorithm).hexdigest()


def article_id(url):
    parsed = urlsplit(url.strip())
    if parsed.scheme.lower() not in ('https','http') or not parsed.netloc:
        return None
    canonical = urlunsplit(('https',parsed.netloc.lower(),parsed.path,parsed.query,''))
    return sha(canonical)


def questions(work, public):
    source = work/'chronoqa.jsonl'
    assert checksum(source,'md5') == QA_MD5
    rows, seen = [], set()
    for line in source.open(encoding='utf8'):
        obj = json.loads(line)
        question, stamp = obj['question'].strip(), obj['question_date']
        hits = list(PATTERN.finditer(question))
        if len(hits) != 1 or (question,stamp) in seen:
            continue
        seen.add((question,stamp))
        anchor = date.fromisoformat(stamp)
        match = hits[0]
        year = anchor.year + YEARS[match.group()]
        qid = sha(question+'|'+stamp)
        shift = (-1,1)[int(qid[:2],16)%2]
        suffix = question[match.end():]
        form = '{}' if suffix.startswith('年') else '{}年'
        def substitute(y):
            return question[:match.start()] + form.format(y) + suffix
        views = dict(original=question, resolved=substitute(year), wrong=substitute(year+shift),
                     appended=question + '（'+str(year)+'年）')
        rows.append(dict(qid=qid, views=views, date=stamp, cue=match.group(), year=year, shift=shift))
    assert len(rows) == len({r['qid'] for r in rows})
    (work/'topics.private.json').write_text(json.dumps(rows,ensure_ascii=False),encoding='utf8')
    lock = dict(qa_md5=QA_MD5,qa_sha256=checksum(source),raw_archive_md5=RAW_MD5,
                input_sha256=checksum(work/'topics.private.json'),rows=[{k:r[k] for k in ('qid','date','cue','year','shift')} for r in rows])
    path=public/'chronoqa_year_query_lock_20261203.json'
    path.write_text(json.dumps(lock,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    print('Reserved',len(rows),'queries')


def corpus(work):
    import sqlite3
    archive=work/'original_crops.zip'
    assert checksum(archive,'md5') == RAW_MD5
    db=sqlite3.connect(':memory:')
    db.execute('CREATE TABLE article (id TEXT PRIMARY KEY, body TEXT NOT NULL, n INTEGER NOT NULL, ordinal INTEGER NOT NULL)')
    counts=dict(rows=0,missing=0)
    csv.field_size_limit(40_000_000)
    with zipfile.ZipFile(archive) as z, z.open('sina_news_original_data.csv') as f:
        for i,r in enumerate(csv.DictReader(io.TextIOWrapper(f,encoding='utf-8-sig',newline=''))):
            counts['rows']+=1
            key=article_id(r['url'] or '')
            body=(r['text'] or '').strip()
            if not key or not body:
                counts['missing']+=1
                continue
            text=((r['title'] or '').strip()+' '+body).strip()
            db.execute('INSERT INTO article VALUES(?,?,?,?) ON CONFLICT(id) DO UPDATE SET body=excluded.body,n=excluded.n WHERE excluded.n>article.n',(key,text,len(body),i))
    folder=work/'data/chronoqa'
    folder.mkdir(parents=True,exist_ok=True)
    path=folder/'documents.jsonl'
    temp=path.with_suffix('.part')
    with temp.open('w',encoding='utf8',newline='\n') as f:
        for key,text in db.execute('SELECT id,body FROM article ORDER BY ordinal'):
            f.write(json.dumps(dict(id=key,content=text),ensure_ascii=False)+'\n')
    temp.replace(path)
    counts['documents']=db.execute('SELECT COUNT(*) FROM article').fetchone()[0]
    counts['corpus_sha256']=checksum(path)
    (work/'corpus-manifest.json').write_text(json.dumps(counts,indent=2)+'\n',encoding='utf8')
    article_inventory(work)
    print(counts,flush=True)


def article_inventory(work):
    manifest=json.loads((work/'corpus-manifest.json').read_text(encoding='utf8'))
    corpus=work/'data/chronoqa/documents.jsonl'
    assert checksum(corpus)==manifest['corpus_sha256']
    with corpus.open(encoding='utf8') as stream:
        ids=[json.loads(line)['id'] for line in stream]
    assert len(ids)==len(set(ids))==manifest['documents']
    target=work/'article-ids.json.gz'
    partial=target.with_suffix('.part')
    with gzip.open(partial,'wt',encoding='utf8') as out:
        json.dump(ids,out)
    partial.replace(target)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('questions','corpus','inventory'))
    cli.add_argument('--work',type=Path,required=True)
    cli.add_argument('--public',type=Path,default=Path(__file__).resolve().parents[1]/'results/analysis')
    a=cli.parse_args()
    if a.stage=='questions':questions(a.work,a.public)
    elif a.stage=='corpus':corpus(a.work)
    else:article_inventory(a.work)
