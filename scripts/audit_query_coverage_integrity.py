"""Verify expanded fitting pools against official labels and original vectors."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

from lib_reteco import load_qrels
from replay_query_coverage import read, digest


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ('prepared','original','inventory','data','emb','output'):
        cli.add_argument('--'+name,type=Path,required=True)
    args=cli.parse_args()
    if args.output.exists():cli.error('Use a fresh output')
    full=read(args.prepared/'prepared.json.gz');old=read(args.original/'prepared.json.gz')
    inventory=json.loads(args.inventory.read_text(encoding='utf-8'))
    if full['queries']!=old['queries'] or digest(full['queries'])!=full['query_sha256']:
        raise ValueError('Evaluation questions/order changed')
    if full['fit_rows'][:450]!=old['fit_rows']:raise ValueError('Original fitting questions changed')
    if {(r['domain'],r['qid']) for r in full['fit_rows']}!={(r['domain'],r['qid']) for r in inventory['eligible_manifest']}:
        raise ValueError('Expanded eligibility manifest changed')
    with np.load(args.prepared/'fitting-vectors.npz',allow_pickle=False) as archive:
        vectors,positive,steps=archive['vectors'],archive['positives'],archive['steps']
    with np.load(args.original/'fitting-vectors.npz',allow_pickle=False) as archive:
        if not np.array_equal(vectors[:450],archive['vectors']) or not np.array_equal(positive[:450],archive['positives']):
            raise ValueError('Original vectors/positive masks changed')
        for before,after in zip(archive['steps'],steps[:450]):
            if not np.array_equal(before[before.any(axis=1)],after[after.any(axis=1)]):
                raise ValueError('Original usable step masks changed')
    grouped=defaultdict(list)
    for i,row in enumerate(full['fit_rows']):grouped[row['domain']].append((i,row))
    checks={}
    for domain,rows in grouped.items():
        folder=args.data/domain
        for filename,expected in inventory['domains'][domain]['source_sha256'].items():
            if hashlib.file_digest((folder/filename).open('rb'),'sha256').hexdigest()!=expected:
                raise ValueError('Official training source differs')
        with (folder/'documents.jsonl').open(encoding='utf-8') as stream:
            ids=[json.loads(line)['id'] for line in stream]
        if digest(ids)!=old['document_cache_provenance'][domain]['ordered_ids_sha256']:
            raise ValueError('Document/vector ID mapping changed')
        lookup={d:i for i,d in enumerate(ids)};matrix=np.load(args.emb/f'doc_emb_mxbai_{len(ids)}.npy',mmap_mode='r')
        labels=load_qrels(folder,'train')
        for index,row in rows:
            if not np.array_equal(vectors[index],matrix[[lookup[d] for d in row['candidate_ids']]]):
                raise ValueError('Fitting document vectors differ from the fixed corpus: '+domain+'/'+row['qid'])
            gold={d for d,v in labels[row['qid']].items() if v>0}
            if not gold<=set(row['candidate_ids']) or not np.array_equal(positive[index],[d in gold for d in row['candidate_ids']]):
                raise ValueError('Positive mask differs from official training labels')
        checks[domain]={'queries':len(rows),'document_vector_entries_checked':len(rows)*128,'passed':True}
    output={'passed':True,'query_manifest_unchanged':True,'original450_vectors_labels_steps_equal':True,
            'all1210_pools_match_fixed_document_vectors_and_official_labels':True,'domains':checks,
            'document_vector_entries_checked':sum(d['document_vector_entries_checked'] for d in checks.values()),
            'additional_neural_inputs':0,'query_sha256':full['query_sha256'],'fit_sha256':full['fit_sha256']}
    args.output.write_text(json.dumps(output,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in output.items() if k!='domains'}),flush=True)


if __name__=='__main__':main()
