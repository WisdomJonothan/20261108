"""Freeze exact native top100 for both query budgets, without opening qrels.

Include archived old-pool candidates in the shared reranking union so changing
candidate availability and changing dense scores can be examined separately.
"""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from threadpoolctl import threadpool_limits
from conditional_residual_retrieval import load, save, file_sha, top_stable
from score_query_fusion_ce import digest


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--work', type=Path, default=Path('D:/RETECO/experiments/strong-dense-backbone-20261202'))
    cli.add_argument('--cache', type=Path, help='Backed-up complete encoder output; defaults to work/server')
    cli.add_argument('--baseline', type=Path, default=Path('D:/RETECO/experiments/adapted-probe-bge-20261202/retrieval.json.gz'))
    cli.add_argument('--data-root', type=Path, default=Path('D:/RETECO/data/track1_tempo'))
    cli.add_argument('--domain', action='append')
    a = cli.parse_args()
    cache = a.cache or a.work / 'server'
    packet = load(a.work / 'queries.private.json.gz')
    assert digest(packet['rows']) == packet['sha256']
    baseline = load(a.baseline)
    assert digest(baseline['rows']) == baseline['sha256'] == packet['baseline_sha256']
    previous = {(r['domain'], r['qid']): r for r in baseline['rows']}
    vectors = {}
    for cap in packet['query_caps']:
        profile = json.loads((cache / f'query-profile-{cap}.json').read_text(encoding='utf8'))
        path = cache / f'queries-{cap}.npy'
        assert file_sha(path) == profile['vector_sha256']
        assert profile['query_sha256'] == packet['sha256']
        vectors[str(cap)] = np.load(path)
        assert len(vectors[str(cap)]) == len(packet['rows'])
    for domain in a.domain or sorted(packet['source_corpora']):
        output = a.work / domain
        output.mkdir(exist_ok=True)
        target = output / 'retrieval.json.gz'
        if target.exists():
            frozen = load(target)
            assert frozen['sha256'] == digest(frozen['rows'])
            print('Retain frozen native backbone candidates', domain, flush=True)
            continue
        begun = perf_counter()
        folder = cache / domain
        profile = json.loads((folder / 'document-profile.json').read_text(encoding='utf8'))
        path = folder / 'documents.fp16.npy'
        assert file_sha(path) == profile['vector_sha256']
        corpus = a.data_root / domain / 'documents.jsonl'
        assert file_sha(corpus) == profile['signature']['corpus_sha256'] == packet['source_corpora'][domain]['corpus_sha256']
        with corpus.open(encoding='utf8') as stream:
            ids = [json.loads(line)['id'] for line in stream if line.strip()]
        assert len(ids) == len(set(ids))
        ordered_hash = hashlib.sha256(json.dumps(ids, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
        assert ordered_hash == profile['ordered_ids_sha256']
        matrix = np.load(path, mmap_mode='r')
        assert matrix.shape == (len(ids), vectors['2048'].shape[1]) and matrix.dtype == np.float16
        index = {doc: i for i, doc in enumerate(ids)}
        positions = [i for i, row in enumerate(packet['rows']) if row['domain'] == domain]
        scores = {cap: np.empty((len(positions), len(ids)), dtype='float32') for cap in vectors}
        tick = perf_counter()
        with threadpool_limits(limits=4):
            for start in range(0, len(ids), 8192):
                block = matrix[start:start+8192].astype('float32')
                assert np.isfinite(block).all()
                for cap, query in vectors.items():
                    scores[cap][:, start:start+len(block)] = query[positions] @ block.T
        search_seconds = perf_counter() - tick
        rows, inputs = [], []
        for j, position in enumerate(positions):
            q = packet['rows'][position]
            old = previous[domain, q['qid']]
            pools = {cap: [ids[k] for k in top_stable(values[j], 100)] for cap, values in scores.items()}
            pools['old_original'] = old['pools']['original']
            assert all(len(pool) == len(set(pool)) == 100 for pool in pools.values())
            docs = list(dict.fromkeys(doc for pool in pools.values() for doc in pool))
            dense = {cap: [float(values[j, index[doc]]) for doc in docs] for cap, values in scores.items()}
            rows.append(dict(domain=domain, qid=q['qid'], cohort=q['cohort'], docs=docs, pools=pools, dense=dense))
            inputs.append(dict(dataset=domain, domain=domain, qid=q['qid'], query=q['query'], docs=docs))
        save(target, dict(rows=rows, sha256=digest(rows), query_sha256=packet['query_sha256'],
             encoder_query_sha256=packet['sha256'], baseline_sha256=baseline['sha256'],
             corpus_sha256=profile['signature']['corpus_sha256'], vector_sha256=profile['vector_sha256'],
             search_seconds=search_seconds, process_seconds=perf_counter()-begun,
             scope='Exact full-corpus native TRAIN screening; no qrels used; primary2048 and fixed512 control'))
        save(output / 'ce-inputs.private.json.gz', dict(rows=inputs, input_sha256=digest(inputs),
             query_sha256=packet['query_sha256']))
        print('Native backbone candidate pools frozen', domain, len(rows), 'search_seconds', round(search_seconds, 3), flush=True)


if __name__ == '__main__':
    main()
