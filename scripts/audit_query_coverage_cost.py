"""Audit coverage/budget training and uncached fresh deployment costs."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from fuse_scores import norm
from replay_query_fusion_objectives import read


def aggregate_ce(rows):
    documents=[d for r in rows for d in r['documents']];n=len(rows)
    seconds=sum(r['new_scoring_seconds'] for r in rows)
    return {'queries':n,'documents_per_query':len(documents)/n,
            'window_model_inputs_per_query':sum(d['model_inputs'] for d in documents)/n,
            'forward_batches_per_query':sum((sum(d['model_inputs'] for d in r['documents'])+31)//32 for r in rows)/n,
            'input_tokens_per_query':sum(d['input_tokens'] for d in documents)/n,
            'padded_tokens_per_query':sum(d['shared_batch_padded_tokens'] for d in documents)/n,
            'scoring_seconds_per_query':seconds/n,'queries_per_second':n/seconds,
            'scoring_seconds_p50':float(np.median([r['new_scoring_seconds'] for r in rows])),
            'scoring_seconds_p95':float(np.quantile([r['new_scoring_seconds'] for r in rows],.95))}


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--experiment',type=Path,required=True);cli.add_argument('--output',type=Path,required=True)
    args=cli.parse_args();root=args.experiment;fresh=root/'confirmation'
    if args.output.exists():cli.error('Use a fresh output')
    training={};profiles={};replay=[]
    for seed in (431,432,433):
        meta=read(root/f'seed{seed}/summary.json');fits=meta['fits']
        training[str(seed)]={'trajectories':len(fits),'saved_budget_checkpoints':2*len(fits),
                             'full_trajectory_seconds':sum(f['seconds'] for f in fits),
                             'full_trajectory_query_inputs':sum(f['model_inputs'] for f in fits),
                             'forward_batches':sum(f['snapshots']['24']['forward_batches'] for f in fits),
                             'input_tokens':sum(f['snapshots']['24']['input_tokens'] for f in fits),
                             'padded_tokens':sum(f['snapshots']['24']['padded_tokens'] for f in fits),
                             'peak_allocated_mib':max(f['snapshots']['24']['peak_allocated_mib'] for f in fits),
                             'extra_frozen_fit_reference_profile':meta['extra_fitting_reference_profile']}
        profiles[str(seed)]=meta['query_profiles']
        replay.extend([{'seed':seed,'fold':f['fold'],**f['snapshots']['8']['legacy_replay']}
                       for f in fits if f['data_case']=='small'])
    selected=read(fresh/'merged-vectors/summary.json');retrieval=read(fresh/'retrieval-ranks.json.gz')
    completion=read(fresh/'completion-times.json')
    encoder_runs={str(s):{k:v for k,v in read(fresh/f'encoded-seed{s}/summary.json').items() if k!='queries'}
                  for s in (431,432,433)}
    inputs=read(fresh/'fusion-inputs.private.json.gz');ranks=read(fresh/'fusion-ranks.json.gz');cache=read(fresh/'fusion-ce.json.gz')
    raw={(r['dataset'],r['qid']):r for r in inputs['rows']};locked={(r['dataset'],r['qid']):r for r in ranks['rows']}
    shared={(r['dataset'],r['qid']):dict(zip(r['docs'],r['documents'])) for r in cache['rows']}
    search=retrieval['search_profiles'];costs={};n=len(inputs['rows'])
    for name,filename in [('frozen','frozen-timing-ce.json.gz'),('large_e8_s431','primary-timing-ce.json.gz')]:
        bank=read(fresh/filename);profile=selected['query_profiles'][name]
        if isinstance(profile,list):profile=profile[0]
        assert profile['model_inputs']==len(bank['rows'])==n==80
        per_dataset={d:aggregate_ce([r for r in bank['rows'] if r['dataset']==d]) for d in ('musique','multihop_news')}
        combined=aggregate_ce(bank['rows']);ce=bank['new_cost'];encoding=profile['seconds']
        search_seconds=sum(p['search_seconds'][name] for p in search)
        total=encoding+search_seconds+ce['scoring_seconds']
        combined.update({'query_model_inputs_per_query':1,'query_forward_batches_per_query_amortized':profile['forward_batches']/n,
                         'query_input_tokens_per_query':profile['input_tokens']/n,'query_padded_tokens_per_query':profile['padded_tokens']/n,
                         'encoder_seconds_per_query_amortized':encoding/n,'search_seconds_per_query_amortized':search_seconds/n,
                         'stage_sum_seconds_per_query':total/n,'stage_sum_queries_per_second':n/total,
                         'rtx3090_compute_hours_per_1000':(encoding+ce['scoring_seconds'])/n*1000/3600,
                         'rtx4060_search_hours_per_1000':search_seconds/n*1000/3600,
                         'query_peak_allocated_mib':profile['peak_allocated_mib'],
                         'ce_peak_allocated_mib':ce['peak_allocated_mib'],'ce_peak_reserved_mib':ce['peak_reserved_mib'],
                         'ce_job_seconds_per_query_including_loading_preparation':ce['total_seconds']/n,
                         'ce_timed_job_gpu_hours_per_1000':ce['total_seconds']/n*1000/3600,
                         'generated_tokens':0,'api_calls':0,'api_charge':0})
        errors=[];agreement=defaultdict(lambda:{'queries':0,'identical_top10_order':0,'identical_top10_set':0})
        for row in bank['rows']:
            key=row['dataset'],row['qid'];source=raw[key];docs=row['docs']
            assert len(docs)==row['new_documents']==100
            logical=locked[key]['logical_cost']['frozen' if name=='frozen' else name+'__joint']
            assert logical['ce_model_inputs']==sum(d['model_inputs'] for d in row['documents'])
            assert logical['ce_input_tokens']==sum(d['input_tokens'] for d in row['documents'])
            for docid,doc in zip(docs,row['documents']):
                original=shared[key][docid];assert doc['model_inputs']==original['model_inputs']
                assert doc['input_tokens']==original['input_tokens'];errors.append(abs(doc['score']-original['score']))
            dense=dict(zip(source['docs'],source['dense_scores'][name]));score=norm([dense[d] for d in docs],'z')+norm([d['score'] for d in row['documents']],'z')
            order=[docs[i] for i in sorted(range(100),key=lambda i:-score[i])]
            before=locked[key]['rankings']['frozen' if name=='frozen' else name+'__joint']
            check=agreement[row['dataset']];check['queries']+=1;check['identical_top10_order']+=order[:10]==before[:10]
            check['identical_top10_set']+=set(order[:10])==set(before[:10])
        costs[name]={'combined':combined,'by_dataset':per_dataset,'encoder_profile':profile,'ce_profile':ce,
                      'packing_audit':{'max_absolute_logit_error':max(errors),'mean_absolute_logit_error':float(np.mean(errors)),
                                       'top10_agreement':dict(agreement),'primary_predictions_replaced':False}}
        jobname='frozen-timing' if name=='frozen' else 'primary-timing'
        actual=next(j for j in completion['jobs'] if j['name']==jobname)
        combined['ce_approx_process_wall_seconds_per_query']=actual['approx_process_wall_seconds']/n
        combined['ce_approx_process_wall_gpu_hours_per_1000']=actual['approx_process_wall_seconds']/n*1000/3600
    logical={}
    for dataset in ('all','musique','multihop_news'):
        rows=[r for r in ranks['rows'] if dataset=='all' or r['dataset']==dataset];group=defaultdict(lambda:defaultdict(list))
        for row in rows:
            for arm,values in row['logical_cost'].items():
                for metric,value in values.items():group[arm][metric].append(value)
        logical[dataset]={a:{m:float(np.mean(v)) for m,v in values.items()} for a,values in group.items()}
    output={'training_by_seed':training,'training_profiles':profiles,'legacy_parameter_replays':replay,
            'new_training_trajectories':sum(t['trajectories'] for t in training.values()),
            'saved_budget_checkpoints':sum(t['saved_budget_checkpoints'] for t in training.values()),
            'training_seconds':sum(t['full_trajectory_seconds'] for t in training.values()),
            'measured_uncached_deployed_arms':costs,'fresh_logical_cost_all_arms':logical,
            'fresh_shared_ce_execution':cache['new_cost'],'fresh_shared_ce_shard_profiles':cache.get('shard_profiles'),
            'development_additional_shared_ce_execution':read(root/'fusion-ce.json.gz')['new_cost'],
            'fresh_encoder_profiles':selected['query_profiles'],'fresh_search_profiles':search,
            'fresh_encoder_runs':encoder_runs,'completion_time_audit':completion,
            'token_and_job_audit':read(fresh/'token-and-job-audit.json'),
            'legacy_vector_audit':read(root/'legacy-vector-audit.json'),
            'scope':{'training':'Count complete 24-budget trajectories once. Eight-budget snapshots are prefixes, not extra training.',
                     'inference':'One query input plus100 CE documents for joint systems; off-diagonal diagnostics use two queries.',
                     'calls':'Logical encoder/window inputs and actual batch forwards are separate; no generated tokens or API calls.',
                     'timing':'Uncached CE timing measured for frozen and predetermined large_e8 seed431; query/search stages separately measured and added. Shared server, not a single-tenant service benchmark.',
                     'memory':'CUDA tensor/reservation peaks, stages separately loaded; CUDA context additional.',
                     'price':'1000-query cost = actual3090 GPU-hours * its hourly rate + actual4060 GPU-hours * its rate. No currency price assumed.',
                     'precision':'Primary ranks retain shared fixed CE scores. Uncached timing packing differences audited without replacing them.'}}
    args.output.write_text(json.dumps(output,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'training_seconds':output['training_seconds'],'measured_arms':{a:p['combined'] for a,p in costs.items()},
                      'packing':{a:p['packing_audit'] for a,p in costs.items()}},indent=2),flush=True)


if __name__=='__main__':main()
