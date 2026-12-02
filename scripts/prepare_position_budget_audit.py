"""Choose unchanged-token questions for a label-free inference-context audit."""
from collections import defaultdict
import json
from pathlib import Path
from conditional_residual_retrieval import load,save
from score_query_fusion_ce import digest


def main():
    root=Path('D:/RETECO')
    source=root/'experiments/strong-dense-backbone-20261202'
    packet=load(source/'queries.private.json.gz')
    long=json.loads((source/'server/query-profile-2048.json').read_text())
    short=json.loads((source/'server/query-profile-512.json').read_text())
    buckets=defaultdict(list)
    for r,a,b in zip(packet['rows'],long['token_records'],short['token_records'],strict=True):
        if a['token_ids_sha256']==b['token_ids_sha256']:
            buckets[r['domain'],r['cohort']].append(dict(r,token_ids_sha256=a['token_ids_sha256']))
    rows=[]
    for key,items in sorted(buckets.items()):
        rows.extend(sorted(items,key=lambda r:digest(['position-budget-audit-20261202',r['domain'],r['cohort'],r['qid']]))[:2])
    out=root/'experiments/position-budget-audit-20261202'
    out.mkdir(exist_ok=True)
    value=dict(rows=rows,sha256=digest(rows),instruction=packet['instruction'],source_query_sha256=packet['sha256'])
    save(out/'inputs.private.json.gz',value)
    save(root/'github_repo/results/analysis/position_budget_audit_reservation_20261202.json.gz',
         dict(rows=[{k:v for k,v in r.items() if k!='query'} for r in rows],input_sha256=value['sha256'],
              source_query_sha256=packet['sha256'],selection='Two per domain/panel by fixed hash, identical real token IDs, no labels'))
    print('Position audit frozen questions',len(rows),flush=True)


if __name__=='__main__':
    main()
