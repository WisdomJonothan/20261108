"""Matched temporal retrieval with complete candidate membership in both sources."""
import argparse
import gzip
import hashlib
import importlib.util
import json
from math import comb
from pathlib import Path
from time import perf_counter

import numpy as np

from run_longmemeval_date_binding import SOURCE, file_hash, hashed, read, write, z


def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def prepare(work, public):
    inventory=json.loads((public/'longmemeval_date_lock_20261203.json').read_text(encoding='utf8'))
    src=work/'inference.private.json.gz'
    assert file_hash(src)==inventory['inputs_sha256']
    data=read(src)
    folder=work/'data/longmem'
    folder.mkdir(parents=True,exist_ok=True)
    corpus=folder/'documents.jsonl'
    with corpus.open('w',encoding='utf8',newline='\n') as out:
        for id_,text in sorted(data['documents'].items()):
            assert hashed(text)==id_
            out.write(json.dumps(dict(id=id_,content=text),ensure_ascii=False)+'\n')
    questions=[dict(qid=r['qid'],query=r['question']+' (Question date: '+r['date']+')') for r in data['rows']]
    assert len(questions)==133 and len(data['documents'])==5803
    write(work/'queries.private.json.gz',dict(rows=questions,sha256=digest(questions),query_caps=[2048],
          instruction='Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:',
          source_corpora={'longmem':{'corpus_sha256':file_hash(corpus)}}))


def predict(work, public):
    timer=perf_counter()
    inventory=json.loads((public/'longmemeval_date_lock_20261203.json').read_text(encoding='utf8'))
    assert file_hash(work/'inference.private.json.gz')==inventory['inputs_sha256']
    data=read(work/'inference.private.json.gz')
    original=read(public/'longmemeval_date_rankings_20261203.json.gz')
    bank=read(work/'actual-raw-scores.json.gz')
    assert original['checkpoints']==bank['checkpoints']==inventory['model_sha256']
    assert bank['input_sha256']==original['input_sha256']==inventory['inputs_sha256']
    path=work/'index'
    doc=json.loads((path/'longmem/document-profile.json').read_text(encoding='utf8'))
    qprofile=json.loads((path/'query-profile-2048.json').read_text(encoding='utf8'))
    assert doc['signature']['corpus_sha256']==file_hash(work/'data/longmem/documents.jsonl')
    assert doc['vector_sha256']==file_hash(path/'longmem/documents.fp16.npy')
    assert qprofile['vector_sha256']==file_hash(path/'queries-2048.npy')
    packet=read(work/'queries.private.json.gz')
    assert digest(packet['rows'])==qprofile['query_sha256']==packet['sha256']
    ids=sorted(data['documents'])
    assert digest(ids)==doc['ordered_ids_sha256']
    ix={key:i for i,key in enumerate(ids)}
    vectors=np.load(path/'longmem/documents.fp16.npy',mmap_mode='r')
    queries=np.load(path/'queries-2048.npy')
    rows,seconds=[],[]
    for i,(r,base,old) in enumerate(zip(data['rows'],bank['rows'],original['rows'],strict=True)):
        start=perf_counter()
        q=r['qid']
        assert q==base['qid']==old['qid']==packet['rows'][i]['qid']
        assert all(base['ranks'][k]==old['ranks'][k] for k in ('dense','actual/fusion','actual/ce'))
        old_order=base['ranks']['dense']
        n=len(old_order)
        ce=np.asarray(base['actual_ce_scores'])
        tie=[hashed(f'longmem-tie|{q}|{j}') for j in range(n)]
        rank=lambda v:sorted(range(n),key=lambda j:(-float(v[j]),tie[j]))
        scores=vectors[[ix[k] for k in r['documents']]].astype(np.float32) @ queries[i]
        def rr(order):
            return 1/(61+np.argsort(order))
        first,new=rr(old_order),rr(rank(scores))
        shuffled=rr(sorted(range(n),key=lambda j:hashed(f'second-order-v1|longmem|{q}|{j}')))
        ranks={'base':old['ranks']['actual/fusion'],'rrf':rank(z(first+new)+z(ce)),
               'membership':rank(z(first+np.mean(new))+z(ce)),'first_only':rank(z(first)+z(ce)),
               'shuffled':rank(z(first+shuffled)+z(ce))}
        real_values,member_values=first+new,first+np.mean(new)
        for arm,values,ref in [('order_at_member_scale',real_values,member_values),
                               ('member_at_order_scale',member_values,real_values)]:
            assert ref.std()>1e-12
            ranks[arm]=rank((values-values.mean())/ref.std()+z(ce))
        assert ranks['membership']==ranks['first_only']
        assert all(sorted(v)==list(range(n)) for v in ranks.values())
        rows.append(dict(qid=q,ranks=ranks))
        seconds.append(perf_counter()-start)
    assert len(rows)==133
    write(work/'second-order-rankings.json.gz',dict(rows=rows,sha256=digest(rows),source_sha256=SOURCE,
        inputs_sha256=inventory['inputs_sha256'],base_rank_sha256=file_hash(public/'longmemeval_date_rankings_20261203.json.gz'),
        cost=dict(base_costs=bank['costs'],base_peak_mib=bank['peak_mib'],base_index=bank['index_cost'],
                  second_query={k:v for k,v in qprofile.items() if k!='token_records'},second_index=doc,
                  second_search_and_mix_seconds=seconds,replay_wall_seconds=perf_counter()-timer,
                  llm_prompts=0,generated_tokens=0,paid_api_calls=0)))


def grade(work,public):
    from analyze_bright_boundary_transfer import components, paired_intervals
    from coverage_cf_bound import ndcg10
    ranks=read(public/'longmemeval_second_order_rankings_20261203.json.gz')
    assert digest(ranks['rows'])==ranks['sha256'] and len(ranks['rows'])==133
    predictions={r['qid']:r['ranks'] for r in ranks['rows']}
    assert len(predictions)==133
    previous=read(public/'longmemeval_date_results_20261203.json.gz')
    references={r['qid']:r['scores']['actual/fusion'] for r in previous['per_query']}
    assert file_hash(work/'source.json')==ranks['source_sha256']==SOURCE
    official=work/'eval_utils.py'
    assert file_hash(official)=='c98b8d1096877a15aa755c9de44fe33c195298466a2eb6f3c0f9f6bde8c72349'
    spec=importlib.util.spec_from_file_location('official_longmem',official)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    rows,cluster_records=[],[]
    for example in json.loads((work/'source.json').read_bytes()):
        q=example['question_id']
        if q not in predictions or '_abs' in q:
            continue
        users=[[t for t in turns if t['role']=='user'] for turns in example['haystack_sessions']]
        ids=[s.replace('answer','noans') if 'answer' in s and all(not t['has_answer'] for t in turns) else s
             for s,turns in zip(example['haystack_session_ids'],users,strict=True)]
        gold={s for s in ids if 'answer' in s}
        positions={i for i,s in enumerate(ids) if s in gold}
        assert positions
        scores={}
        for arm,order in predictions[q].items():
            _,complete,_=module.evaluate_retrieval(order,gold,ids,k=5)
            _,_,publisher_ndcg=module.evaluate_retrieval(order,gold,ids,k=10)
            scores[arm]=dict(complete=float(complete),ndcg=ndcg10(order,positions),publisher_ndcg=float(publisher_ndcg))
        assert scores['base']['complete']==references[q]['recall_all5']
        assert abs(scores['base']['ndcg']-references[q]['conventional_ndcg10'])<1e-12
        cluster_records.append(dict(corpus_sha256='longmemeval_s',positive_ids=[hashed(' '.join(t['content'] for t in users[i])) for i in positions]))
        rows.append(dict(qid=q,scores=scores))
    assert len(rows)==len(references)==127
    cluster=components(cluster_records)
    results={}
    for metric in ('complete','ndcg','publisher_ndcg'):
        others=('membership','shuffled','base')
        values=np.array([[r['scores']['rrf'][metric]-r['scores'][o][metric] for o in others] for r in rows])
        means={a:float(np.mean([r['scores'][a][metric] for r in rows])) for a in rows[0]['scores']}
        def decomposition(scores):
            value=.5*(scores['order_at_member_scale'][metric]-scores['membership'][metric]+scores['rrf'][metric]-scores['member_at_order_scale'][metric])
            scale=.5*(scores['member_at_order_scale'][metric]-scores['membership'][metric]+scores['rrf'][metric]-scores['order_at_member_scale'][metric])
            assert abs(value+scale-(scores['rrf'][metric]-scores['membership'][metric]))<1e-12
            return value,scale
        expanded=np.column_stack((values,np.array([decomposition(r['scores']) for r in rows])))
        results[metric]=dict(means=means,inference=paired_intervals(rows,[np.arange(127)],expanded,['longmemeval'],
                             (*others,'order_values','order_scale'),cluster))
    wins=sum(r['scores']['rrf']['complete']>r['scores']['membership']['complete'] for r in rows)
    losses=sum(r['scores']['rrf']['complete']<r['scores']['membership']['complete'] for r in rows)
    n=wins+losses
    p=min(1.,2*sum(comb(n,i) for i in range(min(wins,losses)+1))/2**n)
    write(public/'longmemeval_second_order_results_20261203.json.gz',dict(rows=rows,metrics=results,
        wins=wins,losses=losses,exact_p=p,rank_sha256=ranks['sha256']))
    print('127 temporal queries, matched second-order wins and losses',wins,losses,results['complete']['means'])


def audit(work,public):
    source=work/'source.json'
    assert file_hash(source)==SOURCE
    report=read(public/'longmemeval_second_order_results_20261203.json.gz')
    evaluated={r['qid']:r for r in report['rows']}
    prediction=read(public/'longmemeval_second_order_rankings_20261203.json.gz')
    assert digest(prediction['rows'])==report['rank_sha256']
    ranks={r['qid']:r['ranks'] for r in prediction['rows']}
    arms=('base','rrf','membership','shuffled')
    counts={k:0 for k in arms}
    records=[]
    for sample in json.loads(source.read_bytes()):
        q=sample['question_id']
        if q not in evaluated:continue
        ids=sample['haystack_session_ids']
        declared=set(sample['answer_session_ids'])
        flagged={doc for doc,turns in zip(ids,sample['haystack_sessions'],strict=True)
                 if 'answer' in doc and any(t.get('has_answer') for t in turns if t['role']=='user')}
        labels={}
        for arm in arms:
            head={ids[i] for i in ranks[q][arm][:5]}
            official=int(flagged<=head)
            assert official==evaluated[q]['scores'][arm]['complete']
            labels[arm]=dict(publisher=official,top_level=int(declared<=head))
            counts[arm]+=labels[arm]['top_level']
        cases=[]
        if labels['rrf']!=labels['membership']:
            for i,doc in enumerate(ids):
                if doc in flagged|declared:
                    cases.append(dict(index=i,id=doc,publisher=doc in flagged,top_level=doc in declared,
                                      ranks={arm:ranks[q][arm].index(i)+1 for arm in arms}))
        records.append(dict(qid=q,scores=labels,changed_targets=cases))
    assert len(records)==127
    write(public/'longmemeval_second_order_targets_20261203.json.gz',dict(rows=records,
          source_top_level_successes=counts,rank_sha256=report['rank_sha256']))
    print('Source top-level session retrieval',counts)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('prepare','predict','grade','audit'))
    cli.add_argument('--work',type=Path,required=True)
    cli.add_argument('--public',type=Path,default=Path(__file__).resolve().parents[1]/'results/analysis')
    args=cli.parse_args()
    {'prepare':prepare,'predict':predict,'grade':grade,'audit':audit}[args.stage](args.work,args.public)
