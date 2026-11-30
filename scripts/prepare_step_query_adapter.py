"""Build original-positive and step masks against frozen document embeddings."""

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path

import numpy as np

from coverage_cf_bound import read_steps
from lib_reteco import load_examples, read_trec_run
from replay_independent_evidence_tail import digest, file_digest, qrels, read, write
from train_text_swap import DOMAINS, native_rows


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('archive', 'data', 'emb', 'runs', 'output'):
        cli.add_argument('--'+name, required=True, type=Path)
    cli.add_argument('--transfer', required=True, type=Path, nargs=2)
    cli.add_argument('--reuse', type=Path)
    args = cli.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    if args.reuse:
        previous = read(args.reuse/'prepared.json.gz')
        queries = [r for r in previous['queries'] if r['dataset'] == 'reteco']
        for transfer in args.transfer:
            plan = json.loads((transfer/'transfer-plan.json').read_text(encoding='utf-8'))
            dataset = plan['dataset']
            qids, texts = load_examples(transfer/'data/track1_tempo'/dataset, 'transfer')
            groups = {r['qid']: r['group'] for r in plan['topic_manifest']}
            queries.extend({'dataset': dataset, 'domain': groups[q], 'qid': q,
                            'size': 'external', 'query': text} for q, text in zip(qids, texts))
        os.link(args.reuse/'fitting-vectors.npz', args.output/'fitting-vectors.npz')
        previous.update(queries=queries, query_sha256=digest(queries),
                        reused_prepared_sha256=file_digest(args.reuse/'prepared.json.gz'))
        write(args.output/'prepared.json.gz', previous)
        print('Reused identical fitting vectors with fresh evaluation queries', previous['query_sha256'], flush=True)
        return
    source = native_rows(args.archive)
    fit_rows = [r for r in source if r['size'] == 450]
    labels = qrels(args.data, fit_rows)
    queries, groups, vectors, positives, steps_out, provenance = [], [], [], [], [], {}
    by_domain = defaultdict(list)
    for row in source:
        by_domain[row['domain']].append(row)
    for domain in DOMAINS:
        directory = args.data/domain
        qids, texts = load_examples(directory, 'train')
        raw_queries = dict(zip(qids, texts))
        for row in by_domain[domain]:
            queries.append({k: row[k] for k in ('domain', 'qid', 'size')} |
                           {'dataset': 'reteco', 'query': raw_queries[row['qid']]})
        ids = []
        with (directory/'documents.jsonl').open(encoding='utf-8') as stream:
            for line in stream:
                ids.append(json.loads(line)['id'])
        index = {d: i for i, d in enumerate(ids)}
        cache = args.emb/f'doc_emb_mxbai_{len(ids)}.npy'
        matrix = np.load(cache, mmap_mode='r')
        if matrix.shape != (len(ids), 1024):
            raise ValueError('The fixed document embedding cache has unexpected dimensions')
        ranking = read_trec_run(args.runs/f'dense_mxbai_{domain}_train.trec')
        step_bank = read_steps(directory/'qrels_steps_train.txt')
        for row in by_domain[domain]:
            if row['size'] != 450:
                continue
            gold = labels[domain, row['qid']]
            chosen = sorted(gold)
            chosen += [d for _, _, d in ranking[row['qid']] if d not in gold][:128-len(chosen)]
            if len(chosen) != 128 or len(set(chosen)) != 128 or not gold <= set(chosen):
                raise ValueError('The fitting candidate budget is invalid')
            vectors.append(np.asarray(matrix[[index[d] for d in chosen]], dtype=np.float32))
            positives.append([d in gold for d in chosen])
            masks = [[d in supported for d in chosen]
                     for supported in step_bank.get(row['qid'], {}).values()]
            if any(not any(mask) for mask in masks):
                raise ValueError('An annotated fitting step has no positive document in its candidate pool')
            steps_out.append(masks)
            groups.append({'domain': domain, 'qid': row['qid'], 'query': raw_queries[row['qid']],
                           'candidate_ids': chosen})
        sidecar = Path(str(cache)+'.fp.json')
        fingerprint = (json.loads(sidecar.read_text(encoding='utf-8')) if sidecar.exists()
                       else {'legacy_cache_sha256': file_digest(cache)})
        provenance[domain] = {'documents': len(ids), 'ordered_ids_sha256': digest(ids),
                              'embedding_shape': list(matrix.shape), 'embedding_fingerprint': fingerprint}
        print(domain, 'prepared', len(groups), 'fit queries', flush=True)
    for transfer in args.transfer:
        plan = json.loads((transfer/'transfer-plan.json').read_text(encoding='utf-8'))
        dataset = plan['dataset']
        qids, texts = load_examples(transfer/'data/track1_tempo'/dataset, 'transfer')
        group = {r['qid']: r['group'] for r in plan['topic_manifest']}
        queries.extend({'dataset': dataset, 'domain': group[q], 'qid': q, 'size': 'external', 'query': text}
                       for q, text in zip(qids, texts))
    if len(groups) != 450 or len(queries) != 1011:
        raise ValueError('Unexpected fitting or evaluation query counts')
    matrix = np.stack(vectors)
    positive = np.asarray(positives, dtype=bool)
    width = max(map(len, steps_out))
    masks = np.zeros((len(groups), width, 128), dtype=bool)
    for i, row in enumerate(steps_out):
        if row:
            masks[i, :len(row)] = row
    np.savez(args.output/'fitting-vectors.npz', vectors=matrix, positives=positive, steps=masks)
    content = {'fit_rows': groups, 'queries': queries, 'fit_sha256': digest(groups),
               'query_sha256': digest(queries), 'vectors_sha256': file_digest(args.output/'fitting-vectors.npz'),
               'document_cache_provenance': provenance,
               'fit_queries': len(groups), 'native_queries': 883, 'external_queries': 128,
               'max_steps': width, 'queries_with_multiple_steps': sum(len(s)>=2 for s in steps_out)}
    write(args.output/'prepared.json.gz', content)
    print('Frozen query-adapter training set', content['fit_sha256'], matrix.shape, flush=True)


if __name__ == '__main__':
    main()
