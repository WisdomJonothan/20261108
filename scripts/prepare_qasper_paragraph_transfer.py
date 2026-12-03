"""Project QASPER test into legal paper, question and text-paragraph inputs."""
import argparse
import hashlib
import json
from pathlib import Path
import tarfile

from conditional_residual_retrieval import file_sha, save
from score_query_fusion_ce import digest
from search_two_sided_dense import PUBLIC


ARCHIVE='qasper-test-and-evaluator-v0.3.tgz'
SHA='72a52a41193e2838b8074f80ac074b94f956b84886c36a61c58a7df4171bdd72'
WORK=Path('D:/RETECO/experiments/qasper-residual-20261203')


def paragraphs_id(text):
    return hashlib.sha256(' '.join(text.split()).encode()).hexdigest()


def read_release(work):
    path=work/ARCHIVE
    assert file_sha(path)==SHA
    with tarfile.open(path) as f:
        return json.load(f.extractfile('qasper-test-v0.3.json'))


def prepare(work):
    corpus, topics=[],[]
    sizes={}
    for paper,record in read_release(work).items():
        texts=[record['abstract']]+[p for section in record['full_text'] for p in section['paragraphs']]
        unique={}
        for s in texts:
            text=' '.join(s.split())
            if text and 'FLOAT SELECTED' not in text:
                unique.setdefault(paragraphs_id(text),text)
        assert unique
        corpus.extend(dict(paper=paper,doc=doc,text=text) for doc,text in unique.items())
        sizes[paper]=len(unique)
        for q in record['qas']:
            topics.append(dict(paper=paper,qid=q['question_id'],query=q['question']))
    assert len(sizes)==416 and len(topics)==len({r['qid'] for r in topics})==1451
    save(work/'legal-inputs.private.json.gz',dict(corpus=corpus,topics=topics))
    lock=dict(source_sha256=SHA,corpus_rows_sha256=digest(corpus),queries_sha256=digest(topics),
              documents=len(corpus),questions=len(topics),papers=len(sizes),paper_sizes=sizes)
    (PUBLIC/'qasper_paragraph_input_lock_20261203.json').write_text(json.dumps(lock,indent=2)+'\n',encoding='utf8')
    print('QASPER masked inputs',len(topics),'questions',len(corpus),'paragraphs',len(sizes),'papers',flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--work',type=Path,default=WORK)
    prepare(cli.parse_args().work)
