"""Build native target slates and content-only matched true/donor context banks."""
import argparse
from collections import defaultdict,Counter
import json
from pathlib import Path

import numpy as np

from benchmark_pairwise_replacement_v2 import passages,strip_html,terms
from conditional_residual_retrieval import DOMAINS,load,save
from evaluate_fixed_pool_cutoff import PUBLIC,frozen_path
from score_query_fusion_ce import digest


def prepare(root,work):
    work.mkdir(exist_ok=True,parents=True)
    packet=load(frozen_path('native'))
    assert packet['sha256']==digest(packet['rows'])
    native=load(root/'experiments/second-retriever-order-20261203/queries.private.json.gz')
    assert native['sha256']==digest(native['rows'])
    questions={(r['domain'],r['qid']):r['query'] for r in native['rows']}
    grouped=defaultdict(list)
    for r in packet['rows']:
        d,q=r['domain'],r['qid']
        original=r['ranks']['shallow']
        descending=[r['mixed'][i] for i in np.argsort(-np.asarray(r['ce']),kind='stable')]
        extras=[doc for doc in descending if doc not in original[:10]][:7]
        slate=original[3:10]+extras
        assert len(set(slate))==14 and not set(slate)&set(original[:3])
        grouped[d].append(dict(domain=d,qid=q,component=r['component'],anchors=original[:3],slate=slate,
                               original=original,question=strip_html(questions[d,q])))
    rows=[];public=[]
    for d in DOMAINS:
        block=grouped[d]
        needed={doc for r in block for doc in r['anchors']+r['slate']}
        text={}
        with (root/'data/track1_tempo'/d/'documents.jsonl').open(encoding='utf8') as stream:
            for line in stream:
                record=json.loads(line)
                if record['id'] in needed:text[record['id']]=record['content']
        assert set(text)==needed
        excerpts={}
        for r in block:
            vocab=terms(r['question'])
            for doc in r['anchors']+r['slate']:
                excerpts[r['qid'],doc]=passages(text[doc],vocab,win=112,stride=80)[0]
        for r in block:
            q=r['qid']; protected=set(r['slate']+r['anchors'])
            candidates=sorted((x for x in block if x['component']!=r['component'] and x['qid'].split('_')[0]!=q.split('_')[0]),
                              key=lambda x:digest(['context-donor-v1',d,q,x['qid']]))
            whole=next((x for x in candidates if set(x['anchors']).isdisjoint(protected)),None)
            donors=[]
            if whole:
                donors=[(whole['qid'],doc) for doc in whole['anchors']]
            else:
                for i in range(3):
                    target=next((x for x in candidates if x['anchors'][i] not in protected),None)
                    if target is None:raise RuntimeError(f'No same-slot donor for {d}/{q} slot {i}')
                    doc=target['anchors'][i];donors.append((target['qid'],doc));protected.add(doc)
            place=sorted(range(14),key=lambda i:digest(['context-order-v1',d,q,i]))
            manifest={k:r[k] for k in ('domain','qid','component','anchors','slate','original')}
            manifest.update(donors=donors,order=place,whole_donor=whole is not None)
            rows.append(dict(**manifest,query=r['question'],target_text=[excerpts[q,doc] for doc in r['slate']],
                             true_text=[excerpts[q,doc] for doc in r['anchors']],donor_text=[excerpts[q2,doc] for q2,doc in donors]))
            public.append(manifest)
    assert len(rows)==767
    digest_rows=digest(rows)
    save(work/'inputs.private.json.gz',dict(rows=rows,sha256=digest_rows))
    save(PUBLIC/'native_context_slate_lock_20261203.json.gz',dict(rows=public,sha256=digest(public),input_sha256=digest_rows,
         source_sha256=packet['sha256'],query_sha256=native['sha256'],domain_sizes={d:len(v) for d,v in grouped.items()},
         whole_donors=sum(r['whole_donor'] for r in rows),distinct_donor_queries=len({(r['domain'],q) for r in rows for q,_ in r['donors']})))
    print('Locked',len(rows),'matched 14-document decisions',digest_rows)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--root',type=Path,default=Path('D:/RETECO'))
    cli.add_argument('--work',type=Path,required=True)
    a=cli.parse_args();prepare(a.root,a.work)
