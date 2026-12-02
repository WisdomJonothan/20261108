"""Summarize the complete native token workload without reading relevance judgments."""
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from conditional_residual_retrieval import DOMAINS,load
from score_query_fusion_ce import digest


def main():
    public=Path(__file__).resolve().parents[1]/'results/analysis'
    lock=json.loads((public/'native_token_match_lock_20261203.json').read_text())
    clock=json.loads((public/'native_token_match_clock_20261203.json').read_text())
    assert clock['exit_code']==0
    banks={d:load(public/f'native_token_match_{d}_scores_20261203.json.gz') for d in DOMAINS}
    per={}
    for domain,b in banks.items():
        assert b['input_sha256']==lock['input_sha256'] and b['sha256']==digest(b['rows'])
        assert b['source_sha256']==lock['source_corpora'][domain] and b['model_sha256']==lock['model_sha256']['model.safetensors']
        assert b['doc_cost']['inputs']==lock['populations'][domain]['unique_documents']
        assert b['query_cost']['inputs']==len(b['rows'])==lock['populations'][domain]['queries']
        checks=[]
        for r in b['rows']:
            m,c=np.asarray(r['maxsim']),np.asarray(r['centroid'])
            assert len(m)==len(c)==len(set(r['docs']))==100
            a,bids=np.argsort(-m,kind='stable'),np.argsort(-c,kind='stable')
            corr=spearmanr(m,c).statistic if m.std()>0 and c.std()>0 else None
            checks.append(dict(qid=r['qid'],common_at10=len(set(a[:10])&set(bids[:10])),
                               same_first=int(a[0]==bids[0]),spearman=float(corr) if corr is not None else None))
        per[domain]=checks
    rows=[r for checks in per.values() for r in checks]
    n=len(rows)
    assert n==1211
    costs={k:{m:sum(b[k][m] for b in banks.values()) for m in next(iter(banks.values()))[k]} for k in ('doc_cost','query_cost')}
    costs['match_seconds']=sum(b['match_seconds'] for b in banks.values())
    costs['cache_bytes']=sum(b['cache_bytes'] for b in banks.values())
    costs['peak_allocated_mib']=max(b['peak_allocated_mib'] for b in banks.values())
    costs['peak_reserved_mib']=max(b['peak_reserved_mib'] for b in banks.values())
    costs['process_clock']=clock
    perquery=dict(forward_batches=sum(costs[k]['forwards'] for k in ('doc_cost','query_cost'))/n,
        nonpadding_input_tokens=sum(costs[k]['input_tokens'] for k in ('doc_cost','query_cost'))/n,
        padded_input_tokens=sum(costs[k]['padded_tokens'] for k in ('doc_cost','query_cost'))/n,
        actual_wall_seconds=clock['wall_seconds']/n,queries_per_second=n/clock['wall_seconds'],
        allocated_gpu_hours_per_1000=clock['wall_seconds']/n/3.6,
        timed_encoder_and_matching_hours_per_1000=sum([costs['doc_cost']['seconds'],costs['query_cost']['seconds'],costs['match_seconds']])/n/3.6,
        prompt_tokens=0,generated_tokens=0,paid_api_requests=0)
    source_summary=dict(common_at10_mean=float(np.mean([r['common_at10'] for r in rows])),
                        common_at10_median=float(np.median([r['common_at10'] for r in rows])),
                        same_first_rate=float(np.mean([r['same_first'] for r in rows])),
                        mean_defined_spearman=float(np.mean([r['spearman'] for r in rows if r['spearman'] is not None])),
                        undefined_spearman=sum(r['spearman'] is None for r in rows))
    report=dict(scope='All fixed 1211 TRAIN candidate lists. Label-free work and rankings, separate from nDCG.',
                bank_sha256={d:b['sha256'] for d,b in banks.items()},queries=n,cost=costs,
                per_query_amortized=perquery,label_free_comparison=source_summary)
    out=public/'native_token_match_profile_20261203.json'
    out.write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
    print('Matched token workload',perquery,'score agreement',source_summary)


if __name__=='__main__':
    main()
