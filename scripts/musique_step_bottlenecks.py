"""Replay distinct-document accounting with MuSiQue's own step annotations."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

from check_head_release import fingerprint
from conditional_residual_retrieval import file_sha, load, save
from coverage_cf_bound import ndcg10
from native_minimum_evidence import witness
from native_step_bottlenecks import account, describe
from score_query_fusion_ce import digest


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--root',type=Path,default=Path('D:/RETECO'))
    cli.add_argument('--public',type=Path,default=Path(__file__).resolve().parents[1]/'results/analysis')
    a=cli.parse_args()
    source=a.root/'data/external_evidence_20261129/musique-dev.jsonl'
    plan=json.loads((a.public/'probe_bge_confirmation_lock_20261202.json').read_text())['datasets']['musique']
    assert file_sha(source)==plan['source_sha256']
    frozen=load(a.public/'boundary_replication_musique_rankings_20261203.json.gz')
    previous=load(a.public/'boundary_multihop_replication_results_20261203.json.gz')['datasets']['musique']
    assert digest(frozen['rows'])==frozen['sha256']==previous['predictions_sha256']
    rows={r['qid']:r for r in frozen['rows']}
    assert len(rows)==192 and set(rows)==set(plan['qids'])
    inventory=Counter()
    design=[]
    arms=defaultdict(list)
    for example in map(json.loads,source.read_text(encoding='utf8').splitlines()):
        qid=example['id']
        paragraphs={p['idx']:('wiki-'+fingerprint([p['title'],p['paragraph_text']])[:24],p['is_supporting']) for p in example['paragraphs']}
        assert len(paragraphs)==len(example['paragraphs'])
        designated=[p['paragraph_support_idx'] for p in example['question_decomposition']]
        valid=bool(designated) and all(idx in paragraphs for idx in designated)
        inventory['source_questions']+=1
        inventory['all_indices_resolve']+=valid
        if not valid:
            assert qid not in rows, 'Frozen question with unresolved step indices requires separate reporting'
            continue
        docs=[paragraphs[idx][0] for idx in designated]
        gold={doc for doc,positive in paragraphs.values() if positive}
        agrees=set(docs)==gold
        distinct=len(set(docs))==len(docs)
        inventory['step_union_equals_document_gold']+=agrees
        inventory['all_steps_have_distinct_documents']+=distinct
        design.append(dict(qid=qid,steps=len(docs),designated_distinct=len(set(docs)),official_positives=len(gold),agrees=agrees))
        if qid not in rows:
            continue
        assert agrees, 'Frozen support roles disagree; inspect before interpretation'
        r=rows[qid]
        steps=[{doc} for doc in docs]
        item=dict(domain=r['domain'],qid=qid,steps=steps,corpus=witness(steps,None),pool=witness(steps,set(r['dense'])))
        for arm,rank in dict(dense=r['dense'],**r['ranks']).items():
            assert set(rank)==set(r['dense'])
            out=account(item,rank,gold)
            assert out['state']!='positive_identity'
            out['ndcg10']=ndcg10(rank,gold)
            arms[arm].append(out)
    assert inventory['source_questions']==2417
    groups=sorted(plan['groups'])
    summary={}
    for arm,items in arms.items():
        assert len(items)==192 and {r['qid'] for r in items}==set(rows)
        stats=describe(items,groups)
        stats['ndcg10']=float(np.mean([np.mean([r['ndcg10'] for r in items if r['domain']==g]) for g in groups]))
        if arm in previous['metrics']:
            assert np.isclose(stats['ndcg10'],previous['metrics'][arm]['ndcg10'],rtol=0,atol=1e-12)
            assert np.isclose(stats['domain_macro_state_fraction']['already_complete'],
                              previous['metrics'][arm]['all_support10'],rtol=0,atol=1e-12)
        summary[arm]=stats
    save(a.public/'musique_step_bottlenecks_20261203.json.gz',dict(scope='Independent MuSiQue source annotations and reused external ranked panel only',
         source_inventory=dict(inventory),source_sha256=plan['source_sha256'],rank_sha256=frozen['sha256'],
         design=design,arms=arms,summary=summary))
    print('Source annotation counts',dict(inventory))
    for arm,stats in summary.items():
        print(arm,stats['counts'],stats['ndcg10'])


if __name__=='__main__':
    main()
