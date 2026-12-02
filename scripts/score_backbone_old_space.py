"""Score new candidate unions in the archived old embedding space, without gold."""
import argparse
import json
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from conditional_residual_retrieval import load, save, file_sha
from score_query_fusion_ce import digest


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--root', type=Path, default=Path('D:/RETECO'))
    cli.add_argument('--domain', required=True)
    a = cli.parse_args()
    work = a.root / 'experiments/strong-dense-backbone-20261202'
    folder = work / a.domain
    retrieval = load(folder / 'retrieval.json.gz')
    assert digest(retrieval['rows']) == retrieval['sha256']
    baseline = load(a.root / 'experiments/adapted-probe-bge-20261202/retrieval.json.gz')
    assert digest(baseline['rows']) == baseline['sha256'] == retrieval['baseline_sha256']
    old = {(r['domain'], r['qid']): r for r in baseline['rows']}
    source = a.root / 'experiments/query-data-coverage-20261130'
    qfile = source / 'seed431/vectors-large_e8.npy'
    metadata = source / 'merged-vectors/summary.json'
    assert file_sha(qfile) == baseline['query_source_sha256']
    assert file_sha(metadata) == baseline['query_metadata_sha256']
    queries = np.load(qfile)
    query_rows = json.loads(metadata.read_text(encoding='utf8'))['queries']
    assert len(query_rows) == len(queries)
    qindex = {(r['domain'], r['qid']): i for i, r in enumerate(query_rows) if r['dataset'] == 'reteco'}
    lock = load(work / 'queries.private.json.gz')
    corpus = a.root / 'data/track1_tempo' / a.domain / 'documents.jsonl'
    assert file_sha(corpus) == lock['source_corpora'][a.domain]['corpus_sha256']
    with corpus.open(encoding='utf8') as stream:
        ids = [json.loads(line)['id'] for line in stream if line.strip()]
    index = {doc: i for i, doc in enumerate(ids)}
    embfile = a.root / 'emb' / f'doc_emb_mxbai_{len(ids)}.npy'
    assert file_sha(embfile) == lock['source_corpora'][a.domain]['embedding_sha256']
    embeddings = np.load(embfile, mmap_mode='r')
    rows, discrepancies = [], []
    with threadpool_limits(limits=4):
        for r in retrieval['rows']:
            key = r['domain'], r['qid']
            values = embeddings[[index[d] for d in r['docs']]].astype('float32') @ queries[qindex[key]]
            known = dict(zip(old[key]['docs'], old[key]['dense'], strict=True))
            for doc, value in zip(r['docs'], values, strict=True):
                if doc in known:
                    discrepancies.append(abs(float(value)-known[doc]))
            # Preserve archived scalar values exactly on already scored docs.
            scores = [known.get(doc, float(value)) for doc, value in zip(r['docs'], values, strict=True)]
            rows.append(dict(domain=r['domain'], qid=r['qid'], docs=r['docs'], dense=scores))
    assert max(discrepancies, default=0) < 3e-6
    result = dict(rows=rows, sha256=digest(rows), retrieval_sha256=retrieval['sha256'],
        query_vector_sha256=baseline['query_source_sha256'], query_metadata_sha256=baseline['query_metadata_sha256'],
        embedding_sha256=lock['source_corpora'][a.domain]['embedding_sha256'],
        maximum_recomputed_cached_score_difference=max(discrepancies, default=0),
        scope='Predeclared candidate-pool by dense-space crossing; no new model inference or labels')
    save(folder / 'old-space-scores.json.gz', result)
    print('Archived-space cross scores frozen', a.domain, len(rows), flush=True)


if __name__ == '__main__':
    main()
