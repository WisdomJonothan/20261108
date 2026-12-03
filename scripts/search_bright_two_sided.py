"""Apply unchanged native-trained projections to BRIGHT's complete short-document corpora."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from threadpoolctl import threadpool_limits

from conditional_residual_retrieval import file_sha, load, save
from prepare_bright_full_pipeline import DOMAINS
from score_query_fusion_ce import digest
from search_two_sided_dense import PUBLIC, merge, transform, unit


RANKINGS = PUBLIC/'bright_two_sided_rankings_20261203.json.gz'
ARMS = ('query_taught','both_taught')


def search(work, trained):
    frozen = json.loads((PUBLIC/'two_sided_dense_windows_lock_20261203.json').read_text(encoding='utf8'))
    query_lock = load(work/'queries.private.json.gz')
    assert digest(query_lock['rows']) == query_lock['input_sha256']
    query_path = work/'query-encoder/vectors-frozen.npy'
    query_hash = file_sha(query_path)
    vectors = unit(np.load(query_path))
    models = {'frozen': None}
    for fold in range(3):
        for arm in ARMS:
            tag = f'fold{fold}-{arm}'
            path = trained/(tag+'.npz')
            assert file_sha(path) == frozen['models'][tag]
            with np.load(path) as arrays:
                models[tag] = {key: arrays[key] for key in arrays}
    all_rows, costs = [], {}
    for domain in DOMAINS:
        start, cpu = perf_counter(), process_time()
        folder = work/domain
        prior = load(folder/'retrieval.json.gz')
        assert query_hash == prior['query_vector_sha256']['frozen']
        assert prior['query_sha256'] == query_lock['query_sha256'] and digest(prior['rows']) == prior['sha256']
        path = folder/'documents.npy'
        assert file_sha(path) == prior['embedding_sha256']
        corpus_path = folder/'data/track1_tempo'/domain/'documents.jsonl'
        assert file_sha(corpus_path) == prior['corpus_sha256']
        with corpus_path.open(encoding='utf8') as source:
            ids = [json.loads(line)['id'] for line in source]
        matrix = np.load(path, mmap_mode='r')
        index = {doc: i for i, doc in enumerate(ids)}
        assert len(index) == len(ids) == len(matrix)
        positions = [i for i,r in enumerate(query_lock['rows']) if r['domain']==domain]
        questions = [query_lock['rows'][i] for i in positions]
        assert [r['qid'] for r in questions] == [r['qid'] for r in prior['rows']]
        exclude = [np.array([index[d] for d in r['excluded_ids'] or [] if d in index], dtype=int) for r in questions]
        base_queries = vectors[positions]
        searches, timers = {}, defaultdict(float)
        for arm, weights in models.items():
            t = perf_counter()
            q = base_queries if weights is None else transform(base_queries, weights, 'query')
            timers[arm+'/query_transform_seconds'] += perf_counter()-t
            recent = [(np.empty(0,np.int32), np.empty(0,np.float32)) for _ in questions]
            for begin in range(0, len(matrix), 2048):
                end = min(begin+2048, len(matrix))
                t = perf_counter()
                block = unit(np.asarray(matrix[begin:end], dtype=np.float32))
                if arm.endswith('both_taught'):
                    block = transform(block, weights, 'document')
                timers[arm+'/index_transform_seconds'] += perf_counter()-t
                t = perf_counter()
                scores = q @ block.T
                for j, banned in enumerate(exclude):
                    scores[j,banned[(banned>=begin)&(banned<end)]-begin] = -np.inf
                merge(scores, np.arange(begin,end,dtype=np.int32), recent)
                timers[arm+'/search_seconds'] += perf_counter()-t
            searches[arm] = []
            for (indexes, scores), banned in zip(recent, exclude, strict=True):
                assert len(set(indexes))==100 and np.isfinite(scores).all() and set(indexes).isdisjoint(banned)
                searches[arm].append([ids[i] for i in indexes])
        for i,r in enumerate(questions):
            all_rows.append(dict(domain=domain,qid=r['qid'],ranks={arm:l[i] for arm,l in searches.items()}))
        costs[domain] = dict(documents=len(ids),queries=len(questions),stages=dict(timers),
                             wall_seconds=perf_counter()-start,cpu_seconds=process_time()-cpu,
                             corpus_sha256=prior['corpus_sha256'],embedding_sha256=prior['embedding_sha256'],
                             original_frozen_top10_order_matches=sum(a[:10]==b['pools']['frozen'][:10] for a,b in
                                                                       zip(searches['frozen'],prior['rows'],strict=True)))
        print('Full independent search',domain,len(questions),len(ids),round(costs[domain]['wall_seconds'],2),flush=True)
    assert len(all_rows)==len({(r['domain'],r['qid']) for r in all_rows})==1384
    save(RANKINGS, dict(rows=all_rows,sha256=digest(all_rows),models={k:frozen['models'][k] for k in models if k!='frozen'},
                        costs=costs,query_sha256=query_hash,threads=4,incremental_gpu_calls=0,incremental_prompt_tokens=0))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--work',type=Path,default=Path('D:/RETECO/experiments/bright-full-pipeline-20261202'))
    cli.add_argument('--trained',type=Path,default=Path('D:/RETECO/experiments/two-sided-dense-20261203/trained'))
    args=cli.parse_args()
    with threadpool_limits(limits=4):
        search(args.work,args.trained)
