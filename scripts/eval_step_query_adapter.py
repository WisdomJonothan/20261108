"""Evaluate query adapters against full, original document-vector corpora."""

import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from check_head_release import label_bank
from coverage_cf_bound import read_steps
from ir_metrics import ndcg_at_k
from lib_reteco import read_trec_run
from replay_independent_evidence_tail import digest, file_digest, read, write
from replay_same_ten_discount import grouped_effect


ARMS = ('frozen', 'mean', 'pooled', 'steps')
METRICS = ('ndcg10', 'recall100', 'recall1000', 'positive100', 'step100')


def key(row):
    return row['domain'], row['qid']


def rank(args):
    import torch

    torch.set_num_threads(3)
    metadata = json.loads((args.vectors/'summary.json').read_text(encoding='utf-8'))
    prepared = read(args.prepared/'prepared.json.gz')
    if metadata['query_sha256'] != prepared['query_sha256']:
        raise ValueError('The query manifest differs from the frozen experiment')
    arms = tuple(metadata.get('arms', ARMS))
    vectors = {arm: np.load(args.vectors/f'vectors-{arm}.npy') for arm in arms}
    rows = metadata['queries']
    if any(v.shape != (len(rows), 1024) or not np.allclose(np.linalg.norm(v, axis=1), 1, atol=1e-5)
           for v in vectors.values()):
        raise ValueError('Incomplete or unnormalized query embeddings')
    transferred = {json.loads((p/'transfer-plan.json').read_text(encoding='utf-8'))['dataset']: p
                   for p in args.transfer}
    groups = defaultdict(list)
    output = [r | {'rankings': {}} for r in rows]
    for i, row in enumerate(rows):
        corpus = row['domain'] if row['dataset'] == 'reteco' else row['dataset']
        groups[row['dataset'], corpus].append(i)
    profiles, old_agreement, fusion_rows = [], [], []
    query_texts = {(r['dataset'], r['domain'], r['qid']): r['query'] for r in prepared['queries']}
    for (dataset, corpus), selected in groups.items():
        start = perf_counter()
        directory = args.data/corpus if dataset == 'reteco' else transferred[dataset]/'data/track1_tempo'/dataset
        ids = []
        with (directory/'documents.jsonl').open(encoding='utf-8') as stream:
            for line in stream:
                ids.append(json.loads(line)['id'])
        emb = args.emb if dataset == 'reteco' else transferred[dataset]/'emb'
        path = emb/f'doc_emb_mxbai_{len(ids)}.npy'
        array = np.load(path, mmap_mode='r')
        if dataset == 'reteco' and digest(ids) != prepared['document_cache_provenance'][corpus]['ordered_ids_sha256']:
            raise ValueError('The document-vector mapping changed')
        torch.cuda.reset_peak_memory_stats()
        docs = torch.from_numpy(np.array(array, copy=True)).to('cuda')
        torch.cuda.synchronize()
        setup_seconds = perf_counter()-start
        timings = {}
        old = read_trec_run(args.runs/f'dense_mxbai_{corpus}_train.trec') if dataset == 'reteco' else None
        with torch.inference_mode():
            for arm in arms:
                torch.cuda.synchronize()
                begun = perf_counter()
                for first in range(0, len(selected), 32):
                    batch = selected[first:first+32]
                    queries = torch.from_numpy(vectors[arm][batch]).to('cuda')
                    similarity = queries @ docs.T
                    indices = torch.topk(similarity, min(1000, len(ids)), dim=-1).indices.cpu().tolist()
                    for i, order in zip(batch, indices):
                        output[i]['rankings'][arm] = [ids[j] for j in order]
                        if old is not None and arm == 'frozen':
                            previous = {d for _, _, d in old[rows[i]['qid']][:10]}
                            old_agreement.append(len(previous & set(output[i]['rankings'][arm][:10]))/10)
                torch.cuda.synchronize()
                timings[arm] = perf_counter()-begun
        profiles.append({'dataset': dataset, 'corpus': corpus, 'documents': len(ids), 'queries': len(selected),
                         'setup_seconds': setup_seconds, 'search_seconds': timings,
                         'peak_allocated_mib': torch.cuda.max_memory_allocated()/2**20,
                         'peak_reserved_mib': torch.cuda.max_memory_reserved()/2**20,
                         'gpu': torch.cuda.get_device_name()})
        if args.fusion_output and dataset != 'reteco':
            lookup = {doc: i for i, doc in enumerate(ids)}
            with torch.inference_mode():
                for i in selected:
                    candidates = {arm: output[i]['rankings'][arm][:100] for arm in arms}
                    union = list(dict.fromkeys(doc for order in candidates.values() for doc in order))
                    indices = [lookup[d] for d in union]
                    query_matrix = torch.from_numpy(np.stack([vectors[a][i] for a in arms])).to('cuda')
                    scores = (query_matrix @ docs[indices].T).cpu().tolist()
                    row = rows[i]
                    fusion_rows.append({k: row[k] for k in ('dataset', 'domain', 'qid')} |
                                       {'query': query_texts[row['dataset'], row['domain'], row['qid']],
                                        'docs': union, 'candidate_sets': candidates,
                                        'dense_scores': dict(zip(arms, scores))})
        del docs
        torch.cuda.empty_cache()
        print('Searched', dataset, corpus, len(selected), 'queries', flush=True)
    payload = {'rows': output, 'rank_sha256': digest(output),
                        'adapter_summary': {k: v for k, v in metadata.items() if k != 'queries'},
                        'search_profiles': profiles, 'query_sha256': metadata['query_sha256'],
                        'extra_contrasts': metadata.get('extra_contrasts', []),
                        'arms': arms, 'vector_file_sha256': {a: file_digest(args.vectors/f'vectors-{a}.npy') for a in arms},
                        'archived_frozen_mean_top10_overlap': float(np.mean(old_agreement)) if old_agreement else None}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.output, 'wt', encoding='utf-8', compresslevel=args.compression_level) as stream:
        json.dump(payload, stream, separators=(',', ':'), allow_nan=False)
    if args.fusion_output:
        args.fusion_output.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(args.fusion_output, 'wt', encoding='utf-8', compresslevel=1) as stream:
            json.dump({'rows': fusion_rows, 'input_sha256': digest(fusion_rows),
                       'query_sha256': metadata['query_sha256'], 'rank_sha256': payload['rank_sha256'],
                       'arms': arms}, stream, separators=(',', ':'), allow_nan=False)
    print('All retrieval rankings frozen', digest(output), flush=True)


def row_scores(order, gold, steps):
    hundred = set(order[:100])
    return {'ndcg10': ndcg_at_k(order, gold, 10),
            'recall100': len(hundred & gold)/len(gold) if gold else 0.,
            'recall1000': len(set(order[:1000]) & gold)/len(gold) if gold else 0.,
            'positive100': float(bool(hundred & gold)),
            'step100': sum(bool(hundred & s) for s in steps)/len(steps) if steps else None}


def grade_panel(rows, labels, steps, arms=ARMS, extra_contrasts=()):
    values = {m: {a: defaultdict(list) for a in arms} for m in METRICS}
    effects = {m: defaultdict(lambda: defaultdict(lambda: defaultdict(list))) for m in METRICS}
    contrasts = [(a, 'frozen') for a in arms if a != 'frozen']
    if 'steps' in arms:
        contrasts += [('steps', 'pooled'), ('steps', 'mean')]
    else:
        contrasts += [(a, a.replace('steps_', 'pooled_')) for a in arms if a.startswith('steps_')]
        contrasts += [(a, a.replace('_e16', '_e8')) for a in arms if a.endswith('_e16')]
        contrasts += [(a, a.replace('_e8', '_e2')) for a in arms if a.endswith('_e8')]
    for arm in arms:
        if arm.startswith('step_guard'):
            contrasts += [(arm, arm.replace('step_guard', reference))
                          for reference in ('kl_guard', 'positive_guard', 'embedding_guard', 'pooled')]
        elif arm.startswith(('kl_guard', 'positive_guard')):
            contrasts += [(arm, arm.replace(arm.rsplit('_e', 1)[0], 'pooled'))]
    contrasts += list(extra_contrasts)
    contrasts = list(dict.fromkeys((a, b) for a, b in contrasts if a in arms and b in arms))
    for row in rows:
        domain, qid = key(row)
        gold = labels[domain, qid]
        supports = list(steps.get(key(row), {}).values()) if steps is not None else [{d} for d in gold]
        metrics = {a: row_scores(order, gold, supports) for a, order in row['rankings'].items()}
        source = qid.rsplit('_', 1)[0] if steps is not None else qid
        for metric in METRICS:
            for arm in arms:
                value = metrics[arm][metric]
                if value is not None:
                    values[metric][arm][domain].append(value)
            for arm, reference in contrasts:
                a, b = metrics[arm][metric], metrics[reference][metric]
                if a is not None and b is not None:
                    effects[metric][arm+'_vs_'+reference][domain][source].append(a-b)
    return {'queries': len(rows), 'domain_query_counts': dict(Counter(r['domain'] for r in rows)),
            'aggregation': 'equal mean over the observed domains or hop strata', 'scores': {
        m: {a: float(np.mean([np.mean(v) for v in groups.values()])) for a, groups in arms.items()}
        for m, arms in values.items()}, 'effects': {
            m: {c: grouped_effect(v) for c, v in comparisons.items()} for m, comparisons in effects.items()}}


def grade(args):
    content = read(args.ranks)
    if digest(content['rows']) != content['rank_sha256']:
        raise ValueError('Frozen retrieval rankings changed')
    rows = content['rows']
    arms = tuple(content.get('arms', ARMS))
    native = [r for r in rows if r['dataset'] == 'reteco']
    labels = label_bank(native, args.data, None, 'reteco')
    raw_steps = {d: read_steps(args.data/d/'qrels_steps_train.txt') for d in {r['domain'] for r in native}}
    steps = {key(r): raw_steps[r['domain']].get(r['qid'], {}) for r in native}
    extras = content.get('extra_contrasts', ())
    panels = {str(size): grade_panel([r for r in native if r['size'] == size], labels, steps, arms, extras)
              for size in (450, 242, 191)}
    for dataset in ('musique', 'multihop_news'):
        external = [r for r in rows if r['dataset'] == dataset]
        positive = label_bank(external, None, args.external, dataset)
        panels[dataset] = grade_panel(external, positive, None, arms, extras)
    write(args.output, {k: v for k, v in content.items() if k != 'rows'} | {'panels': panels})
    for name, panel in panels.items():
        print(name, {m: {a: round(x, 6) for a, x in v.items()} for m, v in panel['scores'].items()}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    search = commands.add_parser('rank')
    for name in ('vectors', 'prepared', 'data', 'emb', 'runs'):
        search.add_argument('--'+name, required=True, type=Path)
    search.add_argument('--transfer', required=True, type=Path, nargs=2)
    search.add_argument('--fusion-output', type=Path)
    search.add_argument('--compression-level', type=int, choices=range(1, 10), default=9)
    score = commands.add_parser('grade')
    score.add_argument('--ranks', required=True, type=Path)
    score.add_argument('--data', required=True, type=Path)
    score.add_argument('--external', required=True, type=Path)
    for p in (search, score):
        p.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists() or (getattr(args, 'fusion_output', None) and args.fusion_output.exists()):
        parser.error('Use a fresh output')
    (rank if args.command == 'rank' else grade)(args)


if __name__ == '__main__':
    main()
