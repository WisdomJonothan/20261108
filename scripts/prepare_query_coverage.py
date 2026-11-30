"""Extend the original query fitting pools while preserving all evaluation rows."""

import argparse
from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from coverage_cf_bound import read_steps
from lib_reteco import load_examples, load_qrels, read_trec_run
from train_step_query_adapter import DOMAINS


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def read(path):
    with gzip.open(path,'rt',encoding='utf-8') as stream:return json.load(stream)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ('original','inventory','data','emb','runs','output'):
        cli.add_argument('--'+name,type=Path,required=True)
    args=cli.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    previous=read(args.original/'prepared.json.gz')
    inventory=json.loads(args.inventory.read_text(encoding='utf-8'))
    if previous['fit_sha256']!=inventory['original_fit_sha256'] or digest(previous['fit_rows'])!=previous['fit_sha256']:
        raise ValueError('Original fitting manifest differs from the inventory')
    old_keys={(r['domain'],r['qid']) for r in previous['fit_rows']}
    additions=sorted([(r['domain'],r['qid']) for r in inventory['eligible_manifest']
                      if (r['domain'],r['qid']) not in old_keys])
    if len(previous['fit_rows'])!=450 or len(additions)!=760:raise ValueError('Unexpected fixed data sizes')
    rows=list(previous['fit_rows']);positive=[];step_masks=[]
    with np.load(args.original/'fitting-vectors.npz',allow_pickle=False) as old:
        original_vectors=old['vectors'];original_positive=old['positives'];original_steps=old['steps']
    storage=np.lib.format.open_memmap(args.output/'vectors.work.npy',mode='w+',dtype=np.float32,shape=(1210,128,1024))
    storage[:450]=original_vectors
    positive.extend(original_positive.tolist())
    step_masks.extend([r[r.any(axis=-1)].tolist() for r in original_steps])
    by_domain=defaultdict(list)
    for domain,qid in additions:by_domain[domain].append(qid)
    for domain in DOMAINS:
        if not by_domain[domain]:continue
        folder=args.data/domain
        for name,expected in inventory['domains'][domain]['source_sha256'].items():
            if hashlib.file_digest((folder/name).open('rb'),'sha256').hexdigest()!=expected:
                raise ValueError('Official train source changed: '+domain+'/'+name)
        qids,texts=load_examples(folder,'train');queries=dict(zip(qids,texts))
        labels=load_qrels(folder,'train');steps=read_steps(folder/'qrels_steps_train.txt')
        runs=read_trec_run(args.runs/f'dense_mxbai_{domain}_train.trec')
        with (folder/'documents.jsonl').open(encoding='utf-8') as stream:
            ids=[json.loads(line)['id'] for line in stream]
        if digest(ids)!=previous['document_cache_provenance'][domain]['ordered_ids_sha256']:
            raise ValueError('Document/vector ID order changed')
        lookup={d:i for i,d in enumerate(ids)}
        matrix=np.load(args.emb/f'doc_emb_mxbai_{len(ids)}.npy',mmap_mode='r')
        if matrix.shape!=(len(ids),1024):raise ValueError('Document vectors changed shape')
        for qid in by_domain[domain]:
            gold={d for d,v in labels[qid].items() if v>0};chosen=sorted(gold)
            chosen += [d for _,_,d in runs[qid] if d not in gold][:128-len(chosen)]
            if len(set(chosen))!=128 or not {d for _,_,d in runs[qid][:100]}<=set(chosen):
                raise ValueError('Expanded pool does not preserve the complete top100 and positives')
            index=len(rows);storage[index]=matrix[[lookup[d] for d in chosen]]
            positive.append([d in gold for d in chosen])
            masks=[[d in support for d in chosen] for support in steps.get(qid,{}).values()]
            if any(not any(mask) for mask in masks):raise ValueError('Missing annotated evidence support')
            step_masks.append(masks)
            rows.append({'domain':domain,'qid':qid,'query':queries[qid],'candidate_ids':chosen})
        print('Prepared expanded domain',domain,len(rows),flush=True)
    storage.flush();width=max(map(len,step_masks));masks=np.zeros((1210,width,128),dtype=bool)
    for i,items in enumerate(step_masks):
        if items:masks[i,:len(items)]=items
    path=args.output/'fitting-vectors.npz'
    np.savez(path,vectors=storage,positives=np.asarray(positive,dtype=bool),steps=masks)
    if rows[:450]!=previous['fit_rows'] or not np.array_equal(storage[:450],original_vectors):
        raise ValueError('The original 450 pools changed')
    output=previous|{'fit_rows':rows,'fit_sha256':digest(rows),
                     'vectors_sha256':hashlib.file_digest(path.open('rb'),'sha256').hexdigest(),
                     'reference_fit_sha256':previous['fit_sha256'],'reference_fit_count':450,
                     'fit_queries':1210,'max_steps':width,
                     'queries_with_multiple_steps':sum(len(s)>1 for s in step_masks),
                     'coverage_inventory_sha256':hashlib.file_digest(args.inventory.open('rb'),'sha256').hexdigest(),
                     'original_prefix_bitwise_equal':True,
                     'preparation_work_file':'vectors.work.npy retained as a preparation artifact'}
    with gzip.open(args.output/'prepared.json.gz','wt',encoding='utf-8',compresslevel=1) as stream:
        json.dump(output,stream,separators=(',',':'))
    print('Expanded prepared manifest locked',output['fit_sha256'],output['vectors_sha256'],flush=True)


if __name__=='__main__':main()
