"""Estimate the effect of rank-list truncation at a fixed reranking budget."""
import argparse

import hashlib
import json
from pathlib import Path
from time import perf_counter
import zipfile

import numpy as np

from analyze_bright_boundary_transfer import paired_intervals
from conditional_residual_retrieval import DOMAINS,file_sha,load,save
from ir_metrics import ndcg_at_k
from lib_reteco import read_trec_run
from native_fixed_budget_nomination import z
from prepare_scifact_cutoff import ARCHIVE
from score_query_fusion_ce import digest


PUBLIC=Path(__file__).resolve().parents[1]/'results/analysis'


def frozen_path(dataset):
    return PUBLIC/f'{dataset}_fixed_pool_cutoff_ranks_20261203.json.gz'


def rendered(domain,qid,mixed,first,second,ce):
    assert all(len(set(order))==len(order)==1000 for order in (first,second))
    assert mixed==list(dict.fromkeys(doc for pair in zip(first[:100],second[:100],strict=True) for doc in pair))[:100]
    shown={d:i for i,d in enumerate(mixed)}
    head=np.zeros(100)
    tail_fields={k:np.zeros(100) for k in ('tail','tail_member','tail_shuffled')}
    tailpos=np.arange(101,1001)
    average=np.mean(1/(60+tailpos))
    visible_ranks=[]
    for engine,rank in enumerate((first,second)):
        place={d:i for i,d in enumerate(rank,1)}
        visible_ranks.append([place.get(d,0) for d in mixed])
        shuffled=sorted(range(101,1001),key=lambda i:hashlib.sha256(f'tail-v1|{domain}|{qid}|{engine}|{i}'.encode()).digest())
        for doc,loc in shown.items():
            r=place.get(doc,0)
            if 0<r<=100:
                head[loc]+=1/(60+r)
            elif r>100:
                tail_fields['tail'][loc]+=1/(60+r)
                tail_fields['tail_member'][loc]+=average
                tail_fields['tail_shuffled'][loc]+=1/(60+shuffled[r-101])
    deep=head+tail_fields['tail']
    def rank(values,ref):
        assert ref.std()>1e-12
        ordinals=np.argsort(-((values-values.mean())/ref.std()+z(ce)),kind='stable')
        return [mixed[i] for i in ordinals]
    ranks={'shallow':rank(head,head),'deep':rank(deep,deep),'deep_shallow_scale':rank(deep,head),
           'shallow_deep_scale':rank(head,deep)}
    for k in ('tail_member','tail_shuffled'):
        values=head+tail_fields[k]
        ranks[k]=rank(values,values)
    return dict(domain=domain,qid=qid,mixed=mixed,first_ranks=visible_ranks[0],second_ranks=visible_ranks[1],
                ce=ce.tolist(),ranks=ranks)


def native(root):
    work=root/'experiments/second-retriever-order-20261203'
    parent=load(PUBLIC/'native_second_retriever_order_rankings_20261203.json.gz')
    assert digest(parent['rows'])==parent['sha256']
    second=load(work/'second-search-1000.json.gz')
    assert digest(second['rows'])==second['sha256'] and second['query_sha256']==parent['query_sha256']
    shallow=load(work/'second-search.json.gz')
    assert shallow['vector_sha256']==second['vector_sha256']
    assert all((r['domain'],r['qid'],r['second'][:100])==(s['domain'],s['qid'],s['second'])
               for r,s in zip(second['rows'],shallow['rows'],strict=True))
    second_by_id={(r['domain'],r['qid']):r['second'] for r in second['rows']}
    ce_lookup={}
    for f in range(3):
        bank=load(work/f'fold{f}-scores.json.gz')
        assert digest(bank['rows'])==bank['row_sha256']
        ce_lookup.update({(r['domain'],r['qid']):r for r in bank['rows']})
    parents={(r['domain'],r['qid']):r for r in parent['rows']}
    rows,identity=[],{}
    for domain in DOMAINS:
        path=root/'runs'/f'dense_mxbai_{domain}_train.trec'
        first=read_trec_run(path)
        identity[domain]=file_sha(path)
        for d,q in sorted(k for k in parents if k[0]==domain):
            bank=ce_lookup[d,q]
            old=[doc for _,_,doc in first[q]][:1000]
            new=second_by_id[d,q]
            ce=np.array([x['score'] for x in bank['documents']])
            row=rendered(d,q,bank['docs'],old,new,ce)
            assert row['ranks']['shallow']==parents[d,q]['ranks']['rrf']
            row['component']=parents[d,q]['component']
            rows.append(row)
    assert len(rows)==767
    return dict(rows=rows,sha256=digest(rows),source_rank_sha256=parent['sha256'],mxbai_run_sha256=identity,
                secondary_search_sha256=second['sha256'],seconds_shallow=shallow['seconds'],seconds_deep=second['seconds'])


def scifact(root):
    work=root/'experiments/second-retriever-scifact-20261203'
    source=load(work/'retrieval.json.gz');bank=load(work/'scores.json.gz')
    lock=json.loads((PUBLIC/'scifact_cutoff_query_lock_20261203.json').read_text(encoding='utf8'))
    assert digest(source['rows'])==source['sha256'] and digest(bank['rows'])==bank['row_sha256']
    assert bank['query_sha256']==lock['query_sha256'] and bank['model_sha256']==lock['model_sha256']['tuned_sha256']
    rows=[]
    for r,b in zip(source['rows'],bank['rows'],strict=True):
        assert (r['qid'],r['mixed'])==(b['qid'],b['docs'])
        row=rendered('scifact',r['qid'],r['mixed'],r['first'],r['second'],np.array([x['score'] for x in b['documents']]))
        row['ce_cost']={k:sum(x[k] for x in b['documents']) for k in ('model_inputs','input_tokens','shared_batch_padded_tokens')}
        row['ce_cost']['seconds']=b['resident_request_seconds']
        rows.append(row)
    assert [r['qid'] for r in rows]==lock['test_qids']
    return dict(rows=rows,sha256=digest(rows),retrieval_sha256=source['sha256'],ce_sha256=bank['row_sha256'],
                cost=dict(retrieval=source['cost'],ce=bank['new_cost']))


def grade(root):
    from check_head_release import label_bank
    from evaluate_bright_full_pipeline import components
    packets={s:load(frozen_path(s)) for s in ('native','scifact')}
    for s,n in [('native',767),('scifact',300)]:
        assert len(packets[s]['rows'])==n and digest(packets[s]['rows'])==packets[s]['sha256']
    gold=label_bank(packets['native']['rows'],root/'data/track1_tempo',None,'reteco')
    archive=root/'experiments/second-retriever-scifact-20261203/scifact.zip'
    assert file_sha(archive)==ARCHIVE
    with zipfile.ZipFile(archive) as src, src.open('scifact/qrels/test.tsv') as judgments:
        assert next(judgments).decode().strip()=='query-id\tcorpus-id\tscore'
        for line in judgments:
            q,doc,rel=line.decode().strip().split('\t')
            assert int(rel) in (0,1)
            if int(rel):gold.setdefault(('scifact',q),set()).add(doc)
    reports={}
    for s,p in packets.items():
        rows=[]
        for r in p['rows']:
            d,q=r['domain'],r['qid']
            relevant=gold[d,q]
            assert relevant
            ranks=r['ranks']
            vals={k:ndcg_at_k(v,relevant) for k,v in ranks.items()}
            vals['primary']=vals['deep']-vals['shallow']
            vals['tail_order']=vals['deep']-vals['tail_member']
            vals['vs_shuffled']=vals['deep']-vals['tail_shuffled']
            vals['value_effect']=.5*(vals['deep_shallow_scale']-vals['shallow']+vals['deep']-vals['shallow_deep_scale'])
            vals['scale_effect']=.5*(vals['shallow_deep_scale']-vals['shallow']+vals['deep']-vals['deep_shallow_scale'])
            assert abs(vals['value_effect']+vals['scale_effect']-vals['primary'])<1e-12
            first={doc for doc,pos in zip(r['mixed'],r['first_ranks'],strict=True) if 0<pos<=100}
            outsider=set(r['mixed'])-first
            for a in ('deep','shallow'):
                actual=set(ranks[a][:10])&relevant
                vals[a+'_new_positive10']=len(actual&outsider)
                vals[a+'_incumbent_positive10']=len(actual&first)
            previously=set(ranks['shallow'][:10])&relevant&first
            vals['shallow_incumbent_head']=len(previously)
            vals['shallow_incumbent_retained']=len(previously&set(ranks['deep'][:10]))
            vals['new_positive_pool']=len(relevant&outsider)
            vals['incumbent_positive_pool']=len(relevant&first)
            rows.append(dict(domain=d,qid=q,metrics=vals,corpus_sha256=d,positive_ids=sorted(relevant),
                             component=r.get('component')))
        names=list(rows[0]['metrics'])
        effects=['primary','tail_order','vs_shuffled','value_effect','scale_effect']
        domains=DOMAINS if s=='native' else ['scifact']
        groups=[np.array([i for i,r in enumerate(rows) if r['domain']==d]) for d in domains]
        vals=np.array([[r['metrics'][k] for k in names] for r in rows])
        cluster=[r['component'] for r in rows] if s=='native' else components(rows)
        measured=paired_intervals(rows,groups,vals[:,[names.index(k) for k in effects]],domains,effects,cluster)
        reports[s]=dict(rows=[{k:r[k] for k in ('domain','qid','metrics')} for r in rows],
                        macro=dict(zip(names,np.mean([vals[g].mean(0) for g in groups],axis=0).tolist(),strict=True)),
                        per_domain={d:dict(zip(names,vals[g].mean(0).tolist(),strict=True)) for d,g in zip(domains,groups,strict=True)},
                        totals={k:sum(r['metrics'][k] for r in rows) for k in ('shallow_incumbent_head','shallow_incumbent_retained',
                            'deep_new_positive10','shallow_new_positive10','new_positive_pool')},
                        inference=measured,rank_sha256=p['sha256'])
    primary=[r['inference']['estimates']['primary'] for r in reports.values()]
    eligible=all(x['point']>0 for x in primary) and any(x['point']>=.01 and x['shared_support_ci95'][0]>0 for x in primary)
    save(PUBLIC/'fixed_pool_cutoff_results_20261203.json.gz',dict(datasets=reports,advance=eligible))
    print({s:(r['macro']['shallow'],r['macro']['deep'],r['inference']['estimates']['primary']['shared_support_ci95']) for s,r in reports.items()},eligible)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('native','scifact','grade'))
    cli.add_argument('--root',type=Path,default=Path('D:/RETECO'))
    a=cli.parse_args()
    if a.stage=='grade':grade(a.root)
    else:
        start=perf_counter()
        packet={'native':native,'scifact':scifact}[a.stage](a.root)
        packet['replay_seconds']=perf_counter()-start
        save(frozen_path(a.stage),packet)
        print('Frozen',a.stage,len(packet['rows']),packet['sha256'])
