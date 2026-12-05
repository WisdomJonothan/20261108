"""Search complete ChronoQA using fixed native boundary-training checkpoints."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F


ARMS=('frozen','query_weighted','query_fixed_boundary','query_dynamic_boundary')


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def digest(records):
    return hashlib.sha256(json.dumps(records,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def read(path):
    with gzip.open(path,'rt',encoding='utf8') as f:
        return json.load(f)


def search(archive,work):
    started=perf_counter()
    identity=json.loads((work/'native_models.json').read_text(encoding='utf8'))
    base=json.loads((archive/'mxbai-cost.json').read_text(encoding='utf8'))
    corpus=json.loads((archive/'corpus-manifest.json').read_text(encoding='utf8'))
    topics=read(archive/'queries.private.json.gz')
    assert topics['sha256']==digest(topics['rows'])
    assert len(topics['rows'])==920
    doc_path=archive/'mxbai-docs.npy'
    q_path=archive/'mxbai-queries.npy'
    assert sha(doc_path)==base['document_sha256'] and sha(q_path)==base['vector_sha256']
    selected=[i for i,r in enumerate(topics['rows']) if r['qid'].rsplit('-',1)[1] in ('original','resolved')]
    ids=[topics['rows'][i]['qid'] for i in selected]
    assert len(ids)==len(set(ids))==460
    docs_path=archive/'data/chronoqa/documents.jsonl'
    assert sha(docs_path)==corpus['corpus_sha256']
    with docs_path.open(encoding='utf8') as f:
        documents=[json.loads(l)['id'] for l in f]
    assert len(documents)==len(set(documents))==corpus['documents']==292673
    assert digest(documents)==identity['article_order_sha256']
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('highest')
    torch.cuda.set_per_process_memory_fraction(.22)
    src=np.load(doc_path,mmap_mode='r')
    docs=torch.empty(src.shape,device='cuda',dtype=torch.float32)
    with torch.no_grad():
        for start in range(0,len(src),8192):
            values=torch.from_numpy(np.array(src[start:start+8192])).cuda()
            docs[start:start+len(values)]=F.normalize(values,dim=1)
        queries=F.normalize(torch.from_numpy(np.load(q_path)[selected]).cuda(),dim=1)
    torch.cuda.synchronize()
    setup=perf_counter()-started
    rows={};cost={}
    for tag in ('frozen',*identity['models']):
        began=perf_counter()
        torch.cuda.reset_peak_memory_stats()
        with torch.no_grad():
            if tag=='frozen':
                q=queries
            else:
                file=work/'trained'/(tag+'.npz')
                assert sha(file)==identity['models'][tag]
                with np.load(file) as w:
                    down=torch.from_numpy(w['query.down.weight']).cuda()
                    up=torch.from_numpy(w['query.up.weight']).cuda()
                q=F.normalize(queries+(F.gelu((queries@down.T)*32)@up.T)/32,dim=1)
            pieces=[];ties=0
            for start in range(0,len(q),32):
                score=q[start:start+32]@docs.T
                scores,order=score.topk(101,dim=1,sorted=True)
                for i,(v,index) in enumerate(zip(scores.cpu().numpy(),order.cpu().numpy(),strict=True)):
                    if v[99]==v[100]:
                        ties+=1
                        all_scores=score[i].cpu().numpy()
                        relevant=np.flatnonzero(all_scores>=v[99])
                        pieces.append(relevant[np.lexsort((relevant,-all_scores[relevant]))[:100]])
                    else:
                        pieces.append(index[:100][np.lexsort((index[:100],-v[:100]))])
            rows[tag]=np.stack(pieces).astype(np.int32)
        torch.cuda.synchronize()
        cost[tag]=dict(wall_seconds=perf_counter()-began,peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
                       peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,cutoff_ties=ties,
                       products=len(q)*len(documents))
        print('Full-corpus ChronoQA retrieval',tag,round(cost[tag]['wall_seconds'],3),flush=True)
    output=work/'predictions.npz'
    np.savez_compressed(output,**rows)
    (work/'manifest.json').write_text(json.dumps(dict(
        setup_seconds=setup,hardware=torch.cuda.get_device_name(),rows=ids,source_query_sha256=topics['sha256'],
        corpus_sha256=corpus['corpus_sha256'],article_order_sha256=digest(documents),models=identity['models'],cost=cost,
        baseline_encoding=base,results_sha256=sha(output)),indent=2)+'\n',encoding='utf8')


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--archive',type=Path,required=True);cli.add_argument('--work',type=Path,required=True)
    a=cli.parse_args();search(a.archive,a.work)
