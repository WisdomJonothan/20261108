"""Build FreshStack slates with fixed candidates and legal document text."""
import argparse
import json
from pathlib import Path

from benchmark_pairwise_replacement_v2 import passages,strip_html,terms
from conditional_residual_retrieval import file_sha,load,save
from grade_contextual_evidence import PUBLIC
from score_query_fusion_ce import digest


GODOT_LOCK=PUBLIC/'freshstack_godot_context_inputs_20261203.json.gz'


def prepare(source,work):
    p=load(PUBLIC/'freshstack_godot_fp16_rankings_20261203.json.gz')
    identity=json.loads((source/'lock.json').read_text(encoding='utf8'))
    topics=json.loads((source/'queries.private.json').read_text(encoding='utf8'))
    assert digest(topics)==identity['query_rows_sha256'] and digest(p['rows'])==p['sha256']
    preliminary=[]
    for r,q in zip(p['rows'],topics,strict=True):
        assert r['qid']==q['qid']
        original=r['ranks']['tuned/fusion']
        anchors=original[:3]
        nominees=[d for d in r['ranks']['tuned/ce'] if d not in original[:10]][:7]
        slate=original[3:10]+nominees
        assert len(set(slate+anchors))==17 and set(original)==set(r['dense'])
        preliminary.append(dict(domain='godot',qid=r['qid'],original=original,anchors=anchors,slate=slate,
                                query=strip_html(q['query'])))
    assert len(preliminary)==99
    needed={d for r in preliminary for d in r['anchors']+r['slate']}
    path=source/'data/godot/documents.jsonl'
    assert file_sha(path)==identity['corpus_sha256']
    text={}
    with path.open(encoding='utf8') as stream:
        for line in stream:
            r=json.loads(line)
            if r['id'] in needed:text[r['id']]=r['content']
    assert set(text)==needed
    excerpts={}
    for r in preliminary:
        vocab=terms(r['query'])
        excerpts[r['qid']]={d:passages(text[d],vocab,win=112,stride=80)[0] for d in r['slate']+r['anchors']}
    rows=[];public=[]
    for r in preliminary:
        q=r['qid']
        protected=set(r['anchors']+r['slate'])
        candidates=sorted((v for v in preliminary if v['qid']!=q and protected.isdisjoint(v['anchors'])),
                          key=lambda v:digest(['context-donor-v1','godot',q,v['qid']]))
        assert candidates
        donor=candidates[0]
        order=sorted(range(14),key=lambda i:digest(['context-order-v1','godot',q,i]))
        form={k:v for k,v in r.items() if k!='query'}
        form.update(order=order,donors=[(donor['qid'],d) for d in donor['anchors']])
        public.append(form)
        rows.append(dict(**form,query=r['query'],target_text=[excerpts[q][d] for d in r['slate']],
                         true_text=[excerpts[q][d] for d in r['anchors']],
                         donor_text=[excerpts[donor['qid']][d] for d in donor['anchors']]))
    work.mkdir(exist_ok=True,parents=True)
    save(work/'inputs.private.json.gz',dict(rows=rows,sha256=digest(rows)))
    save(GODOT_LOCK,dict(rows=public,sha256=digest(public),input_sha256=digest(rows),source_sha256=p['sha256'],
                        corpus_sha256=identity['corpus_sha256']))
    print('Frozen FreshStack context slates',len(rows),flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--source',type=Path,default=Path('D:/RETECO/experiments/freshstack-godot-20261203'))
    cli.add_argument('--work',type=Path,default=Path('D:/RETECO/experiments/freshstack-context-20261203'))
    a=cli.parse_args();prepare(a.source,a.work)
