"""Check the two released LongMemEval target representations on the frozen temporal rankings."""
import argparse
from collections import Counter
import json
from pathlib import Path

from run_longmemeval_date_binding import SOURCE, file_hash, read, write


def audit(work,public):
    source=work/'source.json'
    assert file_hash(source)==SOURCE
    results=read(public/'longmemeval_date_results_20261203.json.gz')
    bank=read(public/'longmemeval_date_rankings_20261203.json.gz')
    interpreted={r['qid']:r for r in results['per_query']}
    ranks={r['qid']:r['ranks'] for r in bank['rows']}
    rows=[]
    counts={arm:Counter() for arm in ('actual/fusion','reassigned/fusion','undated/fusion')}
    discordant=[]
    for s in json.loads(source.read_bytes()):
        q=s['question_id']
        if q not in interpreted:
            continue
        ids=s['haystack_session_ids']
        declared=set(s['answer_session_ids'])
        assert declared and declared<=set(ids)
        flags={doc for doc,session in zip(ids,s['haystack_sessions'],strict=True)
               if 'answer' in doc and any(t.get('has_answer') for t in session if t['role']=='user')}
        a={}
        for arm in counts:
            included={ids[i] for i in ranks[q][arm][:5]}
            official=int(flags<=included)
            assert official==interpreted[q]['scores'][arm]['recall_all5']
            src=int(declared<=included)
            a[arm]=dict(publisher=official,top_level=src)
            counts[arm].update(a[arm])
        row=dict(qid=q,flags=len(flags),declared=len(declared),same_targets=flags==declared,success=a)
        if a['actual/fusion']['publisher']!=a['reassigned/fusion']['publisher']:
            target=[]
            for i,doc in enumerate(ids):
                if doc not in flags|declared:
                    continue
                target.append(dict(id=doc,date=s['haystack_dates'][i],user_flag=doc in flags,top_level=doc in declared,
                                   ranks={arm:seq.index(i)+1 for arm,seq in ranks[q].items()}))
            discordant.append(dict(qid=q,asking_date=s['question_date'],sessions=target))
        rows.append(row)
    assert len(rows)==127 and sum(not r['same_targets'] for r in rows)==results['differing_answer_session_field']
    return dict(scope='Post hoc source-label sensitivity on the same fixed 127 temporal queries; no changes to source or primary evaluation',
                totals=counts,rows=rows,all_primary_disagreements=discordant)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--work',type=Path,required=True)
    cli.add_argument('--public',type=Path,default=Path(__file__).resolve().parents[1]/'results/analysis')
    a=cli.parse_args()
    result=audit(a.work,a.public)
    write(a.public/'longmemeval_target_sensitivity_20261203.json.gz',result)
    print(result['totals'])
