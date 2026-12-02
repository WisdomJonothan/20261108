"""Descriptive temporal-class audit of existing TRAIN-panel ranks, without fitting."""
from collections import defaultdict
import json
from pathlib import Path
import numpy as np

from conditional_residual_retrieval import load, save
from score_query_fusion_ce import digest


def main():
    from check_head_release import label_bank
    from ir_metrics import ndcg_at_k
    root=Path('D:/RETECO')
    packet=load(root/'github_repo/results/analysis/adapted_probe_bge_rankings_20261202.json.gz')
    assert digest(packet['rows'])==packet['sha256']
    retrieval=load(root/'experiments/adapted-probe-bge-20261202/retrieval.json.gz')
    pools={(r['domain'],r['qid']):r['pools']['original'] for r in retrieval['rows']}
    guidance={}
    for path in (root/'data/track1_tempo').glob('*/guidance_train.jsonl'):
        for line in path.open(encoding='utf8'):
            if line.strip():
                r=json.loads(line)
                guidance[path.parent.name,r['id']]=r['query_guidance']
    gold=label_bank(packet['rows'],root/'data/track1_tempo',root/'data/external_evidence_20261129','reteco')
    rows=[]
    for r in packet['rows']:
        key=(r['domain'],r['qid'])
        g=guidance[key]
        sequences={'dense':pools[key], 'bge_ce':r['ranks']['original/ce'],
                   'original_fusion':r['ranks']['original/local'],'two_probe_fusion':r['ranks']['two_probe/local']}
        scores={name:ndcg_at_k(seq,gold[key],10) for name,seq in sequences.items()}
        scores['fusion_minus_dense']=scores['original_fusion']-scores['dense']
        scores['probe_minus_original']=scores['two_probe_fusion']-scores['original_fusion']
        rows.append(dict(domain=key[0],qid=key[1],cohort=r['cohort'],
                         temporal_intent=g.get('temporal_intent') or 'missing',
                         reasoning_class=g.get('temporal_reasoning_class_primary') or 'missing',scores=scores))
    profiles={}
    for cohort in sorted({r['cohort'] for r in rows}):
        profiles[cohort]={}
        for field in ('temporal_intent','reasoning_class'):
            groups=defaultdict(list)
            for r in rows:
                if r['cohort']==cohort:
                    groups[str(r[field])].append(r)
            summaries={}
            for kind, group in groups.items():
                domains=sorted({r['domain'] for r in group})
                bydomain={d:{k:float(np.mean([r['scores'][k] for r in group if r['domain']==d]))
                             for k in group[0]['scores']} for d in domains}
                summaries[kind]=dict(n=len(group),domain_counts={d:sum(r['domain']==d for r in group) for d in domains},
                      domain_macro={k:float(np.mean([v[k] for v in bydomain.values()])) for k in group[0]['scores']},per_domain=bydomain)
            profiles[cohort][field]=summaries
    output=root/'github_repo/results/analysis/native_temporal_class_profile_20261202.json.gz'
    save(output,dict(rows=rows,profiles=profiles,prediction_sha256=packet['sha256'],
                    scope='Descriptive breakdown of repeatedly used official TRAIN panels using organizer TRAIN taxonomy; no fitting, model selection, or official dev/test. Within-class domain mix varies.'))
    for cohort,p in profiles.items():
        print(cohort,'primary classes')
        for kind,s in sorted(p['reasoning_class'].items(),key=lambda x:-x[1]['n']):
            print(kind,s['n'],len(s['domain_counts']),s['domain_macro'])


if __name__=='__main__':
    main()
