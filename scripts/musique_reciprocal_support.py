"""Prepare fully observed MuSiQue support reversals and grade matched CE banks."""
import argparse
from collections import defaultdict,Counter
import json
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from check_head_release import fingerprint
from conditional_residual_retrieval import file_sha, load, save
from score_query_fusion_ce import digest


def prepare(root,work,public):
    plan=json.loads((public/'probe_bge_confirmation_lock_20261202.json').read_text())['datasets']['musique']
    src=root/'data/external_evidence_20261129/musique-dev.jsonl'
    assert file_sha(src)==plan['source_sha256']
    roles, questions, negative_index = {}, {}, defaultdict(set)
    for example in map(json.loads,src.read_text(encoding='utf8').splitlines()):
        q=example['id']
        assert q not in roles
        positive,negative=set(),set()
        for p in example['paragraphs']:
            doc='wiki-'+fingerprint([p['title'],p['paragraph_text']])[:24]
            (positive if p['is_supporting'] else negative).add(doc)
        assert positive.isdisjoint(negative)
        for doc in negative:
            negative_index[doc].add(q)
        roles[q]=positive,negative
        questions[q]=example['question']
    cases=[]
    for q,(positive,negative) in roles.items():
        for doc in positive:
            for other in negative_index[doc]:
                if q<other:
                    cases.extend((q,other,doc,alt) for alt in roles[other][0]&negative)
    cases=sorted(set(cases))
    requests=defaultdict(set)
    for q,other,doc,alt in cases:
        requests[q].update([doc,alt])
        requests[other].update([doc,alt])
    ids=set.union(*requests.values())
    assert (len(roles),len(cases),len({c[:2] for c in cases}),len(requests),len(ids))==(2417,116,115,95,64)
    corpus=root/'experiments/query-data-coverage-20261130/confirmation/musique/data/track1_tempo/musique/documents.jsonl'
    assert file_sha(corpus)==plan['fixed_corpus_sha256']
    render={}
    for r in map(json.loads,corpus.read_text(encoding='utf8').splitlines()):
        if r['id'] in ids:
            render[r['id']]=r['content']
    assert render.keys()==ids
    private=work/'data/musique'
    private.mkdir(parents=True,exist_ok=True)
    with (private/'documents.jsonl').open('w',encoding='utf8',newline='\n') as f:
        for doc in sorted(ids):
            f.write(json.dumps(dict(id=doc,content=render[doc]),ensure_ascii=False)+'\n')
    rows=[dict(dataset='musique',domain='reciprocal',qid=q,query=questions[q],docs=sorted(requests[q])) for q in sorted(requests)]
    packet=dict(rows=rows,input_sha256=digest(rows),query_sha256=digest([{k:r[k] for k in ('dataset','domain','qid','query')} for r in rows]))
    save(work/'scoring-inputs.private.json.gz',packet)
    old=json.loads((public/'bright_full_pipeline_query_lock_20261202.json').read_text())
    manifest=dict(cases=cases,cases_sha256=digest(cases),input_sha256=packet['input_sha256'],query_sha256=packet['query_sha256'],
        expected_model_sha256={'zero':old['zero_ce_sha256'],'tuned':old['canonical_ce_sha256']},
        source_file_sha256=plan['source_sha256'],source_corpus_sha256=plan['fixed_corpus_sha256'],scoring_corpus_sha256=file_sha(private/'documents.jsonl'),
        source_questions=len(roles),question_pairs=len({c[:2] for c in cases}),unique_questions=len(rows),unique_docs=len(ids),
        distinct_scored_query_documents=sum(map(len,requests.values())),scope='All explicit opposite-role cases, annotation-defined diagnostic, no model outputs used in construction')
    (public/'musique_reciprocal_support_lock_20261203.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf8')
    print('Prepared',len(cases),'fully annotated combinations, distinct model inputs before windowing',manifest['distinct_scored_query_documents'])


def grade(public):
    lock=json.loads((public/'musique_reciprocal_support_lock_20261203.json').read_text())
    cases=lock['cases']
    assert digest(cases)==lock['cases_sha256']
    banks={arm:load(public/f'musique_reciprocal_{arm}_scores_20261203.json.gz') for arm in ('zero','tuned')}
    scores={}
    for arm,b in banks.items():
        assert b['input_sha256']==lock['input_sha256'] and b['model_sha256']==lock['expected_model_sha256'][arm]
        assert b['query_sha256']==lock['query_sha256'] and b['row_sha256']==digest(b['rows'])
        assert b['new_cost']['inference_dtype']=='float32' and b['new_cost']['gpu'] is None
        scores[arm]={(r['qid'],doc):v['score'] for r in b['rows'] for doc,v in zip(r['docs'],r['documents'],strict=True)}
        assert len(scores[arm])==lock['distinct_scored_query_documents']
    for a,b in zip(banks['zero']['rows'],banks['tuned']['rows'],strict=True):
        assert (a['qid'],a['docs'])==(b['qid'],b['docs'])
        assert all(x['window_input_lengths']==y['window_input_lengths'] for x,y in zip(a['documents'],b['documents'],strict=True))
    rows=[]
    paired=defaultdict(list)
    pairnodes=defaultdict(set)
    measures=('both_correct','row_accuracy','combined_margin_correct')
    for q,t,d,e in cases:
        metrics,margins={},{}
        for arm,bank in scores.items():
            a,b=bank[q,d]-bank[q,e],bank[t,e]-bank[t,d]
            credit=lambda x: float(x>0)+.5*float(x==0)
            margins[arm]=[a,b]
            metrics[arm]=[float(a>0 and b>0),(credit(a)+credit(b))/2,credit(a+b)]
        rows.append(dict(q=q,other=t,positive_for_q=d,positive_for_other=e,margins=margins,metrics=metrics))
        paired[q,t].append([metrics['zero'],metrics['tuned']])
        pairnodes[q,t].update([('q',q),('q',t),('d',d),('d',e)])
    keys=sorted(paired)
    matrix=np.array([np.mean(paired[k],axis=0) for k in keys])
    nodes,ii,jj={},[],[]
    for i,key in enumerate(keys):
        for n in sorted(pairnodes[key]):
            ii.append(i)
            jj.append(nodes.setdefault(n,len(nodes)))
    incidence=coo_matrix((np.ones(len(ii)),(ii,jj)),shape=(len(keys),len(nodes))).tocsr()
    n,labels=connected_components(incidence@incidence.T,directed=False)
    difference=matrix[:,1]-matrix[:,0]
    sizes=np.bincount(labels)
    totals=np.array([difference[labels==g].sum(axis=0) for g in range(n)])
    rng=np.random.default_rng(20261203)
    draws=rng.integers(0,n,size=(10000,n))
    samples=totals[draws].sum(axis=1)/sizes[draws].sum(axis=1)[:,None]
    lodo=np.array([difference[labels!=g].mean(axis=0) for g in range(n)]) if n>1 else None
    effects={}
    for j,name in enumerate(measures):
        effects[name]=dict(zero=float(matrix[:,0,j].mean()),tuned=float(matrix[:,1,j].mean()),
            delta=float(difference[:,j].mean()),shared_query_or_doc_ci95=np.quantile(samples[:,j],[.025,.975]).tolist() if n>1 else None,
            leave_one_component_range=[float(lodo[:,j].min()),float(lodo[:,j].max())] if n>1 else None)
    result=dict(scope='Conditional evidence preference on explicitly crossed MuSiQue roles, CPU FP32 matched arms',
        cases=len(cases),question_pairs=len(keys),component_sizes=sorted(sizes.tolist(),reverse=True),
        cases_sha256=lock['cases_sha256'],score_sha256={a:b['row_sha256'] for a,b in banks.items()},
        effects=effects,rows=rows,actual_cost={a:b['new_cost'] for a,b in banks.items()})
    save(public/'musique_reciprocal_support_results_20261203.json.gz',result)
    print('Component sizes',result['component_sizes'],'paired effects',effects)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('prepare','grade'))
    cli.add_argument('--root',type=Path,default=Path('D:/RETECO'))
    cli.add_argument('--public',type=Path,default=Path(__file__).resolve().parents[1]/'results/analysis')
    a=cli.parse_args()
    if a.stage=='prepare':
        prepare(a.root,a.root/'experiments/musique-reciprocal-20261203',a.public)
    else:
        grade(a.public)
