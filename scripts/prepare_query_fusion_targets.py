"""Freeze full top-100 CE targets for query-side final-ranking training."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from fuse_scores import norm
from lib_reteco import read_trec_run


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def read(path):
    with gzip.open(path, 'rt', encoding='utf-8') as stream:
        return json.load(stream)


def write(path, value):
    with gzip.open(path, 'wt', encoding='utf-8', compresslevel=1) as stream:
        json.dump(value, stream, separators=(',', ':'), allow_nan=False)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    subs = cli.add_subparsers(dest='command', required=True)
    build = subs.add_parser('build')
    build.add_argument('--runs', type=Path, required=True)
    attach = subs.add_parser('attach')
    attach.add_argument('--ce-cache', type=Path, nargs='+', required=True)
    for parser in (build, attach):
        parser.add_argument('--prepared', type=Path, required=True)
        parser.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    prepared = read(args.prepared/'prepared.json.gz')
    if digest(prepared['fit_rows']) != prepared['fit_sha256']:
        raise ValueError('Fitting manifest changed')
    if args.command == 'build':
        args.output.mkdir(parents=True, exist_ok=False)
        runs, rows, positions = {}, [], []
        for row in prepared['fit_rows']:
            domain, qid = row['domain'], row['qid']
            if domain not in runs:
                runs[domain] = read_trec_run(args.runs/f'dense_mxbai_{domain}_train.trec')
            docs = [d for _, _, d in runs[domain][qid]][:100]
            if len(set(docs)) != 100 or not set(docs) <= set(row['candidate_ids']):
                raise ValueError('The full frozen top-100 must occur in the original fitting pool')
            lookup = {d:i for i,d in enumerate(row['candidate_ids'])}
            positions.append([lookup[d] for d in docs])
            rows.append({'dataset': domain, 'domain': domain, 'qid': qid, 'query': row['query'], 'docs': docs})
        for shard in range(2):
            chosen = rows[shard::2]
            write(args.output/f'ce-inputs-{shard}.private.json.gz',
                  {'rows': chosen, 'input_sha256': digest(chosen), 'query_sha256': prepared['query_sha256']})
        write(args.output/'input-manifest.private.json.gz',
              {'rows': rows, 'positions': positions, 'fit_sha256': prepared['fit_sha256'],
               'query_sha256': prepared['query_sha256'], 'input_sha256': digest(rows)})
        print('Frozen complete top-100 target lists:', len(rows), digest(rows), flush=True)
        return
    if (args.output/'fusion-targets.npz').exists():
        cli.error('Use a fresh target file')
    inputs = read(args.output/'input-manifest.private.json.gz')
    if inputs['fit_sha256'] != prepared['fit_sha256'] or digest(inputs['rows']) != inputs['input_sha256']:
        raise ValueError('Target input manifest differs')
    caches = [read(p) for p in args.ce_cache]
    expected_hash = '0227ff42dca10494dde631590b8a45fc659f1fa92e54a4aa25e87acacd24e682'
    recipe = {'q_mode':'title','q_cap_words':256,'q_tokens':256,'window':250,'stride':192,'max_length':510,'pool':'max','batch':32}
    scored = {}
    for cache in caches:
        if (cache['model_sha256'] != expected_hash or cache['recipe'] != recipe or
                cache['query_sha256'] != prepared['query_sha256'] or digest(cache['rows']) != cache['row_sha256']):
            raise ValueError('CE targets changed model, query bank, recipe or content')
        for row in cache['rows']:
            key = row['domain'], row['qid']
            if key in scored:
                raise ValueError('Repeated training query in CE shards')
            scored[key] = row
    standardized = []
    for row in inputs['rows']:
        ce = scored.pop((row['domain'], row['qid']))
        if ce['docs'] != row['docs'] or ce['query_sha256'] != digest(row['query']):
            raise ValueError('CE candidate order or query text differs')
        standardized.append(norm([d['score'] for d in ce['documents']], 'z'))
    if scored:
        raise ValueError('Unexpected CE queries')
    path = args.output/'fusion-targets.npz'
    np.savez(path, positions=np.asarray(inputs['positions'],dtype=np.int64),
             ce_zscores=np.asarray(standardized,dtype=np.float32))
    summary = {'fit_sha256': prepared['fit_sha256'], 'query_sha256': prepared['query_sha256'],
               'input_sha256': inputs['input_sha256'], 'model_sha256': expected_hash, 'recipe': recipe,
               'target_file_sha256': hashlib.file_digest(path.open('rb'), 'sha256').hexdigest(),
               'queries': len(inputs['rows']), 'documents_per_query': 100,
               'ce_row_sha256': [c['row_sha256'] for c in caches], 'ce_creation_cost': [c['new_cost'] for c in caches]}
    (args.output/'fusion-targets.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
    print('Canonical full-list fusion targets ready', summary['target_file_sha256'], flush=True)


if __name__ == '__main__':
    main()
