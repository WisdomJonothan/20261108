"""Intervene on the size and topical composition of QASPER retrieval pools."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from analyze_bright_boundary_transfer import paired_intervals
from conditional_residual_retrieval import DOMAINS, file_sha, load, save, top_stable
from ir_metrics import ndcg_at_k
from prepare_qasper_paragraph_transfer import PUBLIC, WORK, paragraphs_id, read_release
from score_query_fusion_ce import digest
from search_qasper_paragraph_transfer import GLOBAL_RANKS, MARGIN_RANKS
from search_two_sided_dense import transform, unit


BUDGETS = (32, 128, 512, 2048, 8192)
MODES = ('broad', 'topical')
CELLS = ('source', *(f'{mode}_{n}' for mode in MODES for n in BUDGETS), 'global')
RANKS = PUBLIC / 'qasper_candidate_growth_ranks_20261205.npz'
LOCK = PUBLIC / 'qasper_candidate_growth_lock_20261205.json'
RESULTS = PUBLIC / 'qasper_candidate_growth_results_20261205.json.gz'
DYNAMIC = 'query_dynamic_boundary'


def candidate_pools(ids, locations, vectors):
    papers = sorted(locations)
    centroids = unit(np.array([vectors[locations[paper]].mean(0) for paper in papers]))
    broad = sorted(range(len(ids)), key=lambda i: hashlib.sha256(f'20261205|{ids[i]}'.encode()).digest())
    neighbors = np.argsort(-(centroids @ centroids.T), axis=1, kind='stable')
    pools, diagnostics = {}, {}
    for row, paper in enumerate(papers):
        base = locations[paper]
        source = set(base)
        wide = [i for i in broad if i not in source][:BUDGETS[-1]]
        near = {}
        for other in neighbors[row]:
            if other != row:
                for doc in locations[papers[other]]:
                    if doc not in source:
                        near.setdefault(doc, None)
            if len(near) >= BUDGETS[-1]:
                break
        local = {'source': np.array(base), 'broad': np.array(wide), 'topical': np.array(list(near)[:BUDGETS[-1]])}
        assert len(local['broad']) == len(local['topical']) == BUDGETS[-1]
        pools[paper] = local
        diagnostics[paper] = {mode: {str(n): float((vectors[local[mode][:n]] @ centroids[row]).mean())
                                     for n in BUDGETS} for mode in MODES}
    return pools, diagnostics


def predict(work, trained):
    start = perf_counter()
    inputs = load(work / 'legal-inputs.private.json.gz')
    source = load(MARGIN_RANKS)
    global_source = load(GLOBAL_RANKS)
    cost = json.loads((work / 'encoding-cost.json').read_text(encoding='utf8'))
    assert source['corpus_sha256'] == global_source['corpus_sha256'] == digest(inputs['corpus'])
    assert source['query_sha256'] == global_source['query_sha256'] == digest(inputs['topics'])
    assert digest(source['rows']) == source['sha256'] and digest(global_source['rows']) == global_source['sha256']
    assert source['models'] == global_source['models']
    for tag in ('documents', 'queries'):
        assert cost[tag]['sha256'] == file_sha(work / f'{tag}.npy')
    first, documents_by_paper = {}, defaultdict(list)
    for row, doc in enumerate(inputs['corpus']):
        column, _ = first.setdefault(doc['doc'], (len(first), row))
        documents_by_paper[doc['paper']].append(column)
    ids = list(first)
    vectors = unit(np.load(work / 'documents.npy')[[row for _, row in first.values()]])
    queries = unit(np.load(work / 'queries.npy'))
    assert len(ids) == global_source['global_document_count'] == 20056
    assert len(queries) == 1451 and len(documents_by_paper) == 416
    assert all(len(local) == len(set(local)) for local in documents_by_paper.values())
    pools, diagnostics = candidate_pools(ids, documents_by_paper, vectors)
    pool_hash = digest({paper: {mode: ids.tolist() for mode, ids in arms.items()} for paper, arms in pools.items()})
    topics = [(r['paper'], r['qid']) for r in inputs['topics']]
    endpoints = [{(r['paper'], r['qid'], r['fold']): r['ranks'] for r in p['rows']} for p in (source, global_source)]
    rankings = np.full((1 + len(DOMAINS), len(topics), len(CELLS), 10), -1, np.int32)
    exact = {'source': 0, 'global': 0}
    clocks = {}
    for arm, domain in enumerate((None, *DOMAINS)):
        tick = perf_counter()
        if domain is None:
            projected = queries
        else:
            tag = f'fold{domain}-{DYNAMIC}'
            path = trained / f'{tag}.npz'
            assert file_sha(path) == source['models'][tag]
            with np.load(path) as weights:
                projected = transform(queries, {name: weights[name] for name in weights.files}, 'query')
        projection = perf_counter() - tick
        multiply = selection = 0.0
        for first_row in range(0, len(topics), 128):
            start_batch = perf_counter()
            batch = projected[first_row:first_row + 128] @ vectors.T
            multiply += perf_counter() - start_batch
            start_batch = perf_counter()
            for offset, scores in enumerate(batch):
                row = first_row + offset
                paper, qid = topics[row]
                pool = pools[paper]
                base = pool['source']
                local = base[top_stable(scores[base], min(10, len(base)))]
                full = top_stable(scores, 10)
                rankings[arm, row, 0, :len(local)] = local
                rankings[arm, row, -1] = full
                key = paper, qid, domain or DOMAINS[0]
                name = DYNAMIC if domain else '00'
                exact['source'] += [ids[i] for i in local] == endpoints[0][key][name]
                exact['global'] += [ids[i] for i in full] == endpoints[1][key][name]
                for m, mode in enumerate(MODES):
                    previous, head = 0, local
                    for b, depth in enumerate(BUDGETS):
                        candidates = np.concatenate([head, pool[mode][previous:depth]])
                        head = candidates[top_stable(scores[candidates], 10)]
                        rankings[arm, row, 1 + len(BUDGETS) * m + b] = head
                        previous = depth
            selection += perf_counter() - start_batch
        clocks[domain or 'frozen'] = dict(projection_seconds=projection, matrix_seconds=multiply, ranking_seconds=selection)
        print('QASPER growth ranks complete', domain or 'frozen', flush=True)
    assert exact['global'] == len(topics) * len(rankings), exact
    assert exact['source'] >= .999 * len(topics) * len(rankings), exact
    np.savez_compressed(RANKS, ranks=rankings, documents=np.array(ids), cells=np.array(CELLS),
                        papers=np.array([p for p, _ in topics]), qids=np.array([q for _, q in topics]))
    lock = dict(rank_sha256=file_sha(RANKS), source_sha256=source['sha256'], global_sha256=global_source['sha256'],
                pool_sha256=pool_hash, checkpoints={k: v for k, v in source['models'].items() if k.endswith(DYNAMIC)},
                endpoint_exact=exact, endpoint_query_models=len(topics) * len(rankings), cells=CELLS,
                clocks=clocks, wall_seconds=perf_counter() - start, new_encoder_calls=0, new_tokens=0,
                cosine_by_paper=diagnostics, encoding_cost=cost)
    LOCK.write_text(json.dumps(lock, indent=2) + '\n', encoding='utf8')


def paper_references(work):
    published = read_release(work)
    return {(paper, q['question_id']): [
        {paragraphs_id(s) for s in a['answer']['evidence'] if s.strip() and 'FLOAT SELECTED' not in s}
        for a in q['answers'] if not a['answer']['unanswerable']]
        for paper, record in published.items() for q in record['qas']}


def assess(work):
    lock = json.loads(LOCK.read_text(encoding='utf8'))
    assert file_sha(RANKS) == lock['rank_sha256']
    with np.load(RANKS) as packet:
        ranks, ids = packet['ranks'], packet['documents'].tolist()
        keys = list(zip(packet['papers'].tolist(), packet['qids'].tolist(), strict=True))
        assert packet['cells'].tolist() == list(CELLS)
    ref = paper_references(work)
    index = {doc: i for i, doc in enumerate(ids)}
    local = defaultdict(set)
    inputs = load(work / 'legal-inputs.private.json.gz')
    for r in inputs['corpus']:
        local[r['paper']].add(index[r['doc']])
    discounted = 1 / np.log2(np.arange(10) + 2)
    values, rows = [], []
    for i, (paper, qid) in enumerate(keys):
        refs = [{index.get(doc, -j - 2) for j, doc in enumerate(sorted(r))} for r in ref[paper, qid] if r]
        if not refs:
            continue
        query_values = []
        for arm in ranks[:, i]:
            origin = [int(doc) for doc in arm[0] if doc >= 0]
            reference = max(refs, key=lambda r: ndcg_at_k(origin, r))
            denominator = discounted[:len(reference)].sum()
            baseline = {doc: discounted[i] / denominator for i, doc in enumerate(origin) if doc in reference}
            cell_values = []
            for ranking in arm:
                order = [int(doc) for doc in ranking if doc >= 0]
                found = set(order)
                current = {doc: discounted[i] / denominator for i, doc in enumerate(order) if doc in reference}
                membership = sum(v for doc, v in current.items() if doc not in baseline) - sum(
                    v for doc, v in baseline.items() if doc not in current)
                position = sum(v - baseline[doc] for doc, v in current.items() if doc in baseline)
                assert abs(membership + position - (sum(current.values()) - sum(baseline.values()))) < 1e-12
                cell_values.append([max(ndcg_at_k(order, r) for r in refs), any(r <= found for r in refs),
                                    len(found & local[paper]) / len(order), membership, position])
            query_values.append(cell_values)
        terms = np.array(query_values)
        average = np.stack([terms[0], terms[1:].mean(axis=0)])
        rows.append(dict(paper=paper, qid=qid, metrics=average.tolist()))
        values.append(average)
    values = np.stack(values)
    assert len(rows) == 1310
    effect = values[:, 1, :, 0] - values[:, 0, :, 0]
    primary = effect[:, CELLS.index('topical_512')] - effect[:, CELLS.index('broad_512')]
    names = (*CELLS, 'topical_minus_broad_512')
    inference = paired_intervals(rows, [np.arange(len(rows))], np.column_stack([effect, primary]), ['QASPER'],
                                 names, [r['paper'] for r in rows])
    save(RESULTS, dict(rows=rows, cells=CELLS, measures=('ndcg', 'complete', 'source_share', 'membership', 'position'),
                       variant_order=('frozen', 'dynamic_mean'), means=values.mean(0).tolist(), paired=inference,
                       rank_sha256=lock['rank_sha256']))
    print('QASPER growth matched 512 contrast', inference['estimates']['topical_minus_broad_512'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('freeze', 'grade'))
    parser.add_argument('--work', type=Path, default=WORK)
    parser.add_argument('--trained', type=Path,
                        default=Path('D:/RETECO/experiments/two-sided-dense-20261203/trained-boundary'))
    args = parser.parse_args()
    with threadpool_limits(limits=4):
        if args.stage == 'freeze':
            predict(args.work, args.trained)
        else:
            assess(args.work)
