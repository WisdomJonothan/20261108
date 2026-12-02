"""Grade the completed LongMemEval date association study against its pinned session protocol."""
import argparse
from collections import Counter
import importlib.util
import json
from pathlib import Path

import numpy as np

from analyze_bright_boundary_transfer import paired_intervals
from coverage_cf_bound import ndcg10
from evaluate_bright_full_pipeline import components
from run_longmemeval_date_binding import SOURCE, file_hash, hashed, read, write


def grade(work, public):
    path=public/'longmemeval_date_rankings_20261203.json.gz'
    bank=read(path)
    lock=json.loads((public/'longmemeval_date_lock_20261203.json').read_text())
    inventory={r['qid']:r['sessions'] for r in lock['per_query']}
    by_id={r['qid']:r for r in bank['rows']}
    assert len(by_id)==len(bank['rows'])==len(bank['costs'])==133 and inventory.keys()==by_id.keys()
    assert bank['source_sha256']==SOURCE and bank['checkpoints']==lock['model_sha256'] and bank['input_sha256']==lock['inputs_sha256']
    arms={'dense','recency'}|{s+'/'+a for s in ('actual','reassigned','undated') for a in ('ce','fusion')}
    for q,r in by_id.items():
        assert r['ranks'].keys()==arms
        assert all(len(v)==inventory[q] and sorted(v)==list(range(inventory[q])) for v in r['ranks'].values())

    official=work/'eval_utils.py'
    assert file_hash(official)=='c98b8d1096877a15aa755c9de44fe33c195298466a2eb6f3c0f9f6bde8c72349'
    spec=importlib.util.spec_from_file_location('longmem_source_metrics',official)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    source=work/'source.json'
    assert file_hash(source)==SOURCE
    data=json.loads(source.read_bytes())
    rows,clusters=[],[]
    skips=Counter()
    duplicates=Counter()
    annotation_disagreements=0
    for r in data:
        q=r['question_id']
        if q not in by_id:
            continue
        users=[[t for t in session if t['role']=='user'] for session in r['haystack_sessions']]
        if '_abs' in q:
            skips['abstention']+=1
            continue
        if not any(t.get('has_answer') for turns in users for t in turns):
            skips['no_user_target']+=1
            continue
        ids=[s.replace('answer','noans') if 'answer' in s and all(not t['has_answer'] for t in turns) else s
             for s,turns in zip(r['haystack_session_ids'],users,strict=True)]
        gold_ids={s for s in ids if 'answer' in s}
        gold={i for i,s in enumerate(ids) if s in gold_ids}
        assert gold
        duplicates['queries_with_repeated_session_ids']+=int(len(ids)!=len(set(ids)))
        duplicates['queries_with_repeated_positive_ids']+=int(len(gold)!=len(gold_ids))
        annotation_disagreements+=int(gold_ids!=set(r['answer_session_ids']))
        measured={}
        for arm,ranking in by_id[q]['ranks'].items():
            any5,all5,_=module.evaluate_retrieval(ranking,gold_ids,ids,k=5)
            _,_,n10=module.evaluate_retrieval(ranking,gold_ids,ids,k=10)
            hits=len({ids[i] for i in ranking[:5]}&gold_ids)
            assert int(hits>0)==any5 and int(hits==len(gold_ids))==all5
            measured[arm]=dict(recall_all5=all5,recall_any5=any5,document_recall5=hits/len(gold_ids),
                               publisher_ndcg10=float(n10),conventional_ndcg10=ndcg10(ranking,gold))
        clusters.append(dict(corpus_sha256='longmemeval_s',positive_ids=[hashed(' '.join(t['content'] for t in users[i])) for i in gold]))
        rows.append(dict(qid=q,domain='longmemeval_s',positive_sessions=len(gold),all_in_dense=gold<=set(by_id[q]['ranks']['dense']),scores=measured))
    assert len(rows)+sum(skips.values())==133
    cluster=components(clusters)
    reports={}
    for metric in rows[0]['scores']['dense']:
        means={a:np.mean([r['scores'][a][metric] for r in rows]) for a in sorted(arms)}
        contrasts=[('actual/fusion','reassigned/fusion'),('actual/fusion','undated/fusion'),
                   ('actual/ce','reassigned/ce'),('actual/ce','undated/ce')]
        vals=np.asarray([[r['scores'][a][metric]-r['scores'][b][metric] for a,b in contrasts] for r in rows])
        names=[a+'_minus_'+b for a,b in contrasts]
        estimate=paired_intervals(rows,[np.arange(len(rows))],vals,['longmemeval_s'],names,cluster)
        reports[metric]=dict(means=means,inference=estimate)
    table=Counter(f"{int(r['scores']['actual/fusion']['recall_all5'])}/{int(r['scores']['reassigned/fusion']['recall_all5'])}" for r in rows)
    cost={}
    for arm in ('actual','reassigned','undated'):
        total=Counter()
        times=[]
        for r in bank['costs']:
            total.update(r['ce'][arm])
            times.append(r['query_encoding']['wall_seconds']+r['preparation_and_search_seconds']+r['ce'][arm]['wall_seconds'])
        cost[arm]=dict(queries=len(times),ce_per_query={k:v/len(times) for k,v in total.items()},
                       mean_query_seconds=float(np.mean(times)),p95_query_seconds=float(np.quantile(times,.95)),
                       queries_per_second=float(len(times)/sum(times)),gpu_hours_per_1000=sum(times)/len(times)/3.6)
    return dict(rank_file_sha256=file_hash(path),eligible=len(rows),excluded=dict(skips),source_duplicates=dict(duplicates),all_in_pool=sum(r['all_in_dense'] for r in rows),
                differing_answer_session_field=annotation_disagreements,disagreements_actual_reassigned=dict(table),
                registered_primary='actual/fusion minus reassigned/fusion on publisher Recall-all@5',
                reports=reports,cost=cost,cost_includes='Device-resident serial online path with CPU preparation; index and startup in rank packet',
                index_cost=bank['index_cost'],peaks_mib=bank['peak_mib'],per_query=rows)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work',type=Path,required=True)
    parser.add_argument('--public',type=Path,default=Path(__file__).resolve().parents[1]/'results/analysis')
    args=parser.parse_args()
    result=grade(args.work,args.public)
    write(args.public/'longmemeval_date_results_20261203.json.gz',result)
    print(result['eligible'],result['reports']['recall_all5']['means'])
