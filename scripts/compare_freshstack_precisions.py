"""Compare frozen FreshStack GPU and CPU rankings on identical questions and candidates."""
from collections import Counter
from pathlib import Path
from statistics import mean

import numpy as np

from conditional_residual_retrieval import file_sha,load,save
from score_query_fusion_ce import digest


PUBLIC=Path(__file__).resolve().parents[1]/'results/analysis'


def packet(precision,suffix):
    path=PUBLIC/f'freshstack_godot_{precision}{suffix}_20261203.json.gz'
    return path,load(path)


def main():
    (_,cpu),(_,gpu)=packet('','rankings'),packet('fp16_','rankings')
    assert cpu['retrieval_sha256']==gpu['retrieval_sha256']
    assert len(cpu['rows'])==len(gpu['rows'])==99
    assert all(digest(p['rows'])==p['sha256'] for p in (cpu,gpu))
    agreement={}
    for arm in ('dense','zero/ce','zero/fusion','tuned/ce','tuned/fusion'):
        counts=Counter();changes=[]
        for a,b in zip(cpu['rows'],gpu['rows'],strict=True):
            assert (a['qid'],a['dense'])==(b['qid'],b['dense'])
            x,y=(r['dense'] if arm=='dense' else r['ranks'][arm] for r in (a,b))
            counts.update(exact_top10_order=x[:10]==y[:10],same_top10_members=set(x[:10])==set(y[:10]),
                          same_top1=x[0]==y[0],exact_all=x==y)
            changes.append(len(set(x[:10])-set(y[:10])))
        agreement[arm]=dict(counts,mean_top10_departures=mean(changes))
    errors={}
    for model in ('zero','tuned'):
        a_path,a=packet('',model+'_scores')
        b_path,b=packet('fp16_',model+'_scores')
        assert file_sha(a_path)==cpu['score_sha256'][model] and file_sha(b_path)==gpu['score_sha256'][model]
        assert a['model_sha256']==b['model_sha256'] and a['input_sha256']==b['input_sha256']
        diffs=[]
        for x,y in zip(a['rows'],b['rows'],strict=True):
            assert (x['qid'],x['docs'])==(y['qid'],y['docs'])
            for r,s in zip(x['documents'],y['documents'],strict=True):
                assert r['window_input_lengths']==s['window_input_lengths']
                diffs.append(abs(r['score']-s['score']))
        errors[model]=dict(documents=len(diffs),median=float(np.median(diffs)),max=max(diffs),
                           q95=float(np.quantile(diffs,.95)))
    comparisons={}
    (_,r_cpu),(_,r_gpu)=packet('','results'),packet('fp16_','results')
    assert r_cpu['rank_sha256']==cpu['sha256'] and r_gpu['rank_sha256']==gpu['sha256']
    assert r_cpu['eligible_qids']==r_gpu['eligible_qids'] and r_cpu['measures']==r_gpu['measures']
    for arm,a in r_cpu['arms'].items():
        b=r_gpu['arms'][arm]
        comparisons[arm]={metric:b['mean'][metric]-value for metric,value in a['mean'].items()}
    save(PUBLIC/'freshstack_godot_precision_agreement_20261203.json.gz',dict(
        queries=99,cpu=cpu['sha256'],gpu=gpu['sha256'],agreement=agreement,model_max_score_error=errors,
        gpu_minus_cpu=comparisons))
    print('FreshStack cross-precision agreement',agreement)


if __name__=='__main__':
    main()
