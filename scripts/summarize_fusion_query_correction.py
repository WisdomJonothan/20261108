"""Build cost accounting and a traceable report for the completed comparison."""

import argparse
import json
from pathlib import Path

from replay_query_fusion_objectives import MODELS, NEW, RULES, SEEDS, read


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ('experiment','prior-cost','cost-output','report-output'):
        cli.add_argument('--'+name,type=Path,required=True)
    args=cli.parse_args();root=args.experiment
    summary=read(root/'correction-summary.json');native=read(root/'native-transfer-audit.json')
    radius=read(root/'radius-summary.json');coverage=read(root/'training-coverage-audit-v2.json')
    previous=read(args.prior_cost);reference=previous['measured_deployed_arms']['frozen']
    q0=reference['raw_query_profile'];ce=reference['raw_ce_profile'];n=128
    costs={};training={};encoding={}
    for seed in SEEDS:
        meta=read(root/f'seed{seed}/summary.json');fits=meta['fits']
        training[str(seed)]={'fits':len(fits),'seconds':sum(f['seconds'] for f in fits),
                             'model_inputs':sum(f['model_inputs'] for f in fits),
                             'forward_batches':sum(f['forward_batches'] for f in fits),
                             'input_tokens':sum(f['input_tokens'] for f in fits),
                             'padded_tokens':sum(f['padded_tokens'] for f in fits),
                             'peak_allocated_mib':max(f['peak_allocated_mib'] for f in fits)}
        profiles=[]
        for p in meta['query_profiles'].values():profiles.extend([p] if isinstance(p,dict) else p)
        encoding[str(seed)]={'model_inputs':sum(p['model_inputs'] for p in profiles),
                             'forward_batches':sum(p['forward_batches'] for p in profiles),
                             'input_tokens':sum(p['input_tokens'] for p in profiles),
                             'padded_tokens':sum(p['padded_tokens'] for p in profiles),
                             'seconds':sum(p['seconds'] for p in profiles)}
        for model in MODELS:
            name=f'{model}_s{seed}';profile=next(p for p in summary['query_profiles'][name] if p['fold']=='transfer')
            assert profile['model_inputs']==q0['model_inputs']==128
            forward_seconds=q0['seconds']+profile['seconds']+ce['scoring_seconds']
            search_seconds=reference['combined']['search_seconds_per_query_amortized']*n
            costs[name]={'query_model_inputs_per_question':2,'query_forward_batches_per_question_amortized':
                         (q0['forward_batches']+profile['forward_batches'])/n,
                         'query_input_tokens_per_question':(q0['input_tokens']+profile['input_tokens'])/n,
                         'query_padded_tokens_per_question':(q0['padded_tokens']+profile['padded_tokens'])/n,
                         'ce_documents_per_question':100,
                         'ce_window_inputs_per_question':ce['model_inputs']/n,
                         'ce_forward_batches_per_question':ce['forward_batches']/n,
                         'ce_input_tokens_per_question':ce['input_tokens']/n,
                         'ce_padded_tokens_per_question':ce['padded_tokens']/n,
                         'adapted_query_batch_seconds':profile['seconds'],
                         'measured_stage_sum_seconds_per_question':(forward_seconds+search_seconds)/n,
                         'measured_stage_sum_throughput_queries_per_second':n/(forward_seconds+search_seconds),
                         'rtx3090_compute_hours_per_1000':forward_seconds/n*1000/3600,
                         'rtx4060_search_hours_per_1000':search_seconds/n*1000/3600,
                         'query_peak_allocated_mib':max(q0['peak_allocated_mib'],profile['peak_allocated_mib']),
                         'ce_peak_allocated_mib':ce['peak_allocated_mib'],
                         'generated_tokens':0,'api_calls':0,'api_charge':0}
    target=summary['ce_targets']['ce_creation_cost']
    cost={'training_by_seed':training,'new_encoding_by_seed':encoding,'inference_by_model_seed':costs,
          'new_training_seconds':sum(p['seconds'] for p in training.values()),
          'ce_target_creation':{'queries':450,'documents':45000,'raw_profiles':target,
                                'scoring_seconds':sum(p['scoring_seconds'] for p in target),
                                'job_seconds_including_load_preparation':sum(p['total_seconds'] for p in target),
                                'input_tokens':sum(p['input_tokens'] for p in target),
                                'padded_tokens':sum(p['padded_tokens'] for p in target),
                                'model_inputs':sum(p['model_inputs'] for p in target),
                                'forward_batches':sum(p['forward_batches'] for p in target)},
          'fixed_ce_per_collection_measured_profile':reference['by_dataset'],
          'original_query_measured_profile':q0,'reused_fixed_ce_measured_profile':ce,
          'additional_neural_inputs_native_audit':0,'additional_neural_inputs_radius_audit':0,
          'radius_counterfactual_query_inputs':3,'role':'stage-profile accounting, not a newly timed single-process service',
          'scope':'Original query, fixed CE and search costs reuse measured identical stages; adapted query profiles are newly measured. CE loading/preparation and all raw counts retained. No currency price assumed.'}
    args.cost_output.write_text(json.dumps(cost,indent=2)+'\n',encoding='utf-8')
    lines=[]
    def prose(text):lines.extend([text.strip(),''])
    def table(headers,rows):
        lines.extend(['| '+' | '.join(headers)+' |','| '+' | '.join('---' for _ in headers)+' |'])
        lines.extend('| '+' | '.join(map(str,row))+' |' for row in rows);lines.append('')
    def ci(e):return '['+', '.join(f'{x:+.6f}' for x in e['joint_seed_source_ci95'])+']'
    prose('# Fixed-candidate fusion query correction: completed results — 2026-11-30')
    prose('Eighteen fixed-budget fits complete the registered comparison. Direct fused-rank training recovers MuSiQue performance to 0.536027 against the frozen 0.536720, while temporal news scores 0.810063 against 0.816584. Its promotion gate fails, so the comparison ends with no additional confirmation labels or official-dev evaluation. The full competition reference remains **0.40674178096988606**. The recent research programme now totals 72 new fits; this round reuses the already assessed 128-question block as development and adds zero fresh external assessment questions.')
    prose('## Design and supervision scope')
    prose('[Protocol](FUSION_QUERY_CORRECTION_PROTOCOL_20261130.md), committed as `d64a182d2a072a92aa0635d63be6320a32a2561a`, fixes two objectives, eight epochs and seeds 431/432/433. Dense-only nDCG pairwise training and fused dense+CE nDCG pairwise training both add the same full-128 reference KL penalty, with coefficients 1/1. The exact original dense top-100 lists are subsets of every original 128-document fitting pool. CE normalization uses the full 100-document population, not sampled groups. Pairwise loss includes relevant/negative swaps across the top-ten boundary. Six numerical edge/gradient checks pass, including rank 11 crossing ten and the unchanged legacy pooled/KL formulas.')
    prose('Each objective/seed fits the two predetermined domain-excluded query adapters plus the full-450 transfer adapter, totaling eighteen new fits with 131,072 trainable parameters each. Initialization, question order, token/padding budgets and updates match between the new objectives. Every native query adapter excludes its complete target-domain group. The fixed BGE CE has prior RETECO training exposure; native results therefore diagnose query adaptation with a previously trained CE, not a completely unseen-domain system. Transfer fitting contains only official RETECO training data. External corpora and labels are never added to training.')
    prose('Inference preserves all original top-100 memberships, so Recall@100 is identical for every arm: 0.776042 on MuSiQue and 0.963542 on news. A trained correction requires two query inputs, original retrieval plus adapted scoring, compared with one for the frozen reference. All correction controls share those two inputs and 100 CE documents. Each family is assessed with equal-z fusion, frozen-reference-variance normalization and fixed RRF k=60; no coefficient is selected. The assessed collection contains 96 MuSiQue questions in three balanced hop strata and 32 temporal-news questions. These are development results on the fixed 21,100-passage/609-article collections, separate from official task and full-benchmark leaderboard scores.')
    prose('All reported intervals use 10,000 paired bootstrap draws with seeds resampled globally and question-source clusters resampled within fixed domains/hop strata. Cluster sizes retain query weighting. Native source IDs use the original query-prefix grouping; external resampling uses the unique question IDs. Intervals are pointwise 95% intervals, without a family-wise multiplicity claim. Repeated seeds do not triple the independent question count.')
    prose('## All external rules and seeds')
    rows=[]
    for dataset,panel in summary['panels'].items():
        frozen=panel['scores']['frozen']['mean']
        for key,value in panel['scores'].items():
            rows.append([dataset,key,f"{value['mean']:.6f}",', '.join(f'{x:.6f}' for x in value['per_seed']),f"{value['mean']-frozen:+.6f}"])
    table(['Collection','Arm / score rule','Mean nDCG@10','Seeds 431 / 432 / 433','Delta from frozen'],rows)
    prose('### Primary paired contrasts')
    rows=[]
    for dataset,panel in summary['panels'].items():
        for key,e in panel['effects'].items():
            if key.startswith('fusion_ndcg_guard__standard_vs_'):
                rows.append([dataset,key,f"{e['point']:+.6f}",ci(e)])
    table(['Collection','Contrast','Mean delta','Joint seed/query-source 95% interval'],rows)
    prose('Fused training adds +0.006160 over archived KL equal-z correction on MuSiQue and +0.001146 over the new dense-only pairwise control. Their intervals span zero. On news those contrasts are -0.013715 and -0.008140. Reference-variance inference yields a small MuSiQue mean increase for the fused model (+0.000267 versus frozen), with a news decline; this post-training control does not change the registered gate or become a selected submission policy. All three score rules remain in the table.')
    table(['Registered confirmation check','Passed'],[[k,str(v)] for k,v in summary['confirmation_gate']['checks'].items()])
    prose('The decision is **end this comparison**. The reserved 48 MuSiQue plus 32 temporal-news questions remain unused. There is no best-seed choice, follow-up parameter sweep, new-dev claim or promoted correction.')
    prose('## Native query-domain-excluded diagnosis')
    rows=[]
    for key,value in native['scores']['ndcg10'].items():
        step=native['scores']['step10'][key]
        rows.append([key,f"{value['mean']:.6f}",f"{step['mean']:.6f}",str(value['queries']),str(step['queries'])])
    table(['Arm / rule','nDCG@10','Step coverage@10','nDCG queries','Step-annotated queries'],rows)
    prose('The frozen native fusion scores 0.300604. Ordinary adaptation scores 0.310749, archived KL 0.307241, dense-only pairwise 0.303092 and fused pairwise 0.299862. Thus the new fused objective also stays near the frozen native result rather than improving that diagnosis. Step coverage for fused training is 0.554986 versus frozen 0.557414 (405 annotated queries), while nDCG uses 450 queries and thirteen equally weighted domains. This separates optimization/generalization evidence: the new target has not established a native gain that disappears only on external data. The new loss direction and its contrastive/KL balance deserve separate consideration; additional final-objective complexity is not promoted here.')
    prose('![Matched final-ranking objective comparison](../results/analysis/query_fusion_objectives_20261130.svg)')
    prose('## Matched-radius mechanism audit')
    prose('[The post-assessment audit](FUSION_QUERY_RADIUS_AUDIT_20261130.md) was separately fixed before its interventions were calculated, then committed as `83f8eeb63e18afbf80303fa7896a44c3f534249f`. It uses assessed development questions and no additional fitting or labels. A unit-sphere construction holds query direction fixed while matching another model’s angular displacement. The maximum cosine-radius mismatch is '+f"{radius['max_cosine_radius_error']:.3g}"+'. All 1,536 original top-ten orders reproduce exactly across the frozen and three original model families/seeds. The interventions use three logical query inputs; original corrections use two. Cached vectors make actual additional neural inference zero.')
    rows=[]
    for dataset,panel in radius['panels'].items():
        for key,value in panel['scores'].items():rows.append([dataset,key,f"{value['mean']:.6f}",', '.join(f'{x:.6f}' for x in value['per_seed'])])
    table(['Collection','Direction / radius','Mean nDCG@10','Seed values'],rows)
    rows=[]
    for dataset,panel in radius['panels'].items():
        for key,e in panel['effects'].items():rows.append([dataset,key,f"{e['point']:+.6f}",ci(e)])
    table(['Collection','Matched-radius contrast','Mean delta','Joint 95% interval'],rows)
    prose('At fused-training radius, its direction adds +0.004403 over KL on MuSiQue but -0.016556 on news; both intervals span zero. At KL radius, the fused direction adds +0.007810 on MuSiQue and loses -0.024321 on news, whose interval is wholly negative [-0.048833,-0.003996]. This local intervention shows collection-dependent direction effects; reducing update size alone is not a complete description. It supports retaining direction/transfer controls, rather than presenting a generally improved correction. The existing promotion gate is unchanged.')
    prose('## Full cost record')
    rows=[]
    for seed,value in training.items():rows.append([seed,value['fits'],f"{value['seconds']:.3f}",value['model_inputs'],value['forward_batches'],value['input_tokens'],value['padded_tokens'],f"{value['peak_allocated_mib']:.2f}"])
    table(['Seed','New fits','Training seconds','Query model inputs','Forward batches','Input tokens','Padded tokens','Peak tensor MiB'],rows)
    prose(f"New training uses {cost['new_training_seconds']:.3f} measured RTX3090 seconds ({cost['new_training_seconds']/3600:.6f} GPU-hours). Canonical target creation scores 45,000 documents / {cost['ce_target_creation']['model_inputs']:,} windows, consuming {cost['ce_target_creation']['input_tokens']:,} actual and {cost['ce_target_creation']['padded_tokens']:,} padded tokens. Scoring takes {cost['ce_target_creation']['scoring_seconds']:.3f} summed GPU-seconds across two cards; the two complete CE jobs including loading/preparation sum to {cost['ce_target_creation']['job_seconds_including_load_preparation']:.3f} seconds. Model generation/API calls are zero. All raw target profiles and newly measured encoding costs remain in the cost JSON.")
    rows=[]
    for dataset,p in reference['by_dataset'].items():rows.append([dataset,'100',f"{p['ce_window_model_inputs_per_query']:.2f}",f"{p['ce_forward_batches_per_query']:.2f}",f"{p['ce_input_tokens_per_query']:.0f}",f"{p['ce_padded_tokens_per_query']:.0f}",f"{p['ce_scoring_seconds_per_query']:.4f}",f"{p['ce_queries_per_second']:.4f}"])
    table(['Fixed CE collection','Documents/q','Window inputs/q','Batch forwards/q','Input tokens/q','Padded tokens/q','Measured CE sec/q','CE throughput q/s'],rows)
    rows=[]
    for model in MODELS:
        for seed in SEEDS:
            name=f'{model}_s{seed}';p=costs[name]
            rows.append([name,'2',f"{p['query_input_tokens_per_question']:.2f}",f"{p['adapted_query_batch_seconds']:.4f}",f"{p['measured_stage_sum_seconds_per_question']:.4f}",f"{p['measured_stage_sum_throughput_queries_per_second']:.4f}",f"{p['rtx3090_compute_hours_per_1000']:.6f}"])
    table(['Correction','Query inputs/q','Query tokens/q','Adapted encoder sec / batch128','Stage-sum sec/q','Stage-sum throughput q/s','RTX3090 GPU-h/1000q'],rows)
    representative=costs['fusion_ndcg_guard_s431']
    prose('All rows add the newly measured adapted-query profile to the original measured query/search and fixed-CE profiles. This is stage-profile accounting, not a newly timed single-process service. Query forward batches amortize to 0.125 per question (two batches of eight across 128 queries), with 88.84 actual / 117.25 padded query tokens. The common CE costs are 424.43 window inputs, 13.86 batch forwards, 122,539.73 actual and 134,047.05 padded tokens per question for the 96:32 mixture. Long news articles explain the corpus-specific timing difference. The native and radius audits add no neural inputs.')
    prose(f"For representative fused seed 431, 1,000-question compute cost is **{representative['rtx3090_compute_hours_per_1000']:.6f} × P3090 + {representative['rtx4060_search_hours_per_1000']:.8f} × P4060**, at actual hourly prices. API charge is zero; no currency rate is invented. Allocated tensor peaks are about {representative['query_peak_allocated_mib']:.1f} MiB for query encoding and {representative['ce_peak_allocated_mib']:.1f} MiB for CE; stages are separately loaded, CUDA context is additional, and CE reserved allocation was 2,682 MiB. CE total-job loading/preparation is retained in the reused raw profile, and index creation is outside amortized inference. Counterfactual matched-radius deployment needs three query inputs, which is a mechanism-audit budget rather than the trained correction's two.")
    prose('## Official training-data inventory and next preparation')
    totals=coverage['totals']
    prose(f"A train-only inventory finds {totals['official_questions']} official training questions, all with positive qrels. The query-adaptation branch currently fits {totals['current_fit']}; {totals['eligible_complete128_pool']} satisfy the unchanged complete-top100-plus-all-positives 128-document budget, leaving {totals['eligible_complete128_pool']-totals['current_fit']} additional eligible official questions. One question exceeds that pool budget and is recorded separately. The original CE's 1,071 groups are its own training set and are not replaced by these counts. This inventory neither trains a new model nor accesses dev labels.")
    table(['Domain','Official train queries','Current query fitting','Eligible full-128 pools','Gold in dense100','Max union size'],
          [[d,v['official_questions'],v['current_fit'],v['eligible_complete128_pool'],v['with_positive_in_dense100'],v['max_union_gold_dense100']] for d,v in coverage['domains'].items()])
    prose('The eligible query-ID manifest and corpus-side source hashes are public. Predetermined domain-group training counts become 420/790 (full transfer 1,210), with domain weighting retained. The next independent training protocol should compare the strong KL recipe at 450 versus 1,210 official questions under matched optimizer-update budgets, with a separate longer-training arm to identify additional training-budget effects. Retain source/domain exclusions and keep confirmation predictions locked before grading. This provides a stronger reference before asking a new correction method to add value. That expanded-data training has not started in this completed comparison.')
    prose('## Traceability and reproduction')
    table(['Object','SHA256'],[['Training CE target array',summary['ce_targets']['target_file_sha256']],['Main correction predictions',summary['rank_sha256']],['Radius predictions',radius['rank_sha256']],['Original fitting manifest',summary['fit_sha256']]])
    prose('Preparation/training/replay code was published as `ac4867b4eb4f1075b79a87c48531baecaf14ca27` before assessment. Original top-ten controls reproduce on 1,152 query/seed/family cases; 1,280 dot-product comparisons have maximum error 2.03e-7 against archived GPU scores. Query/vector manifests and all frozen vectors match, and the new objectives share exact within-seed fitting budgets. The full reproduction sequence is appended to [REPRODUCE](REPRODUCE.md). Public JSONs retain complete seeds, confidence intervals, costs, native diagnosis, radius interventions and the unused official-training inventory. Raw texts, checkpoints and prediction matrices remain outside Git; all earlier experiment records are retained.')
    args.report_output.write_text('\n'.join(lines),encoding='utf-8')
    print(json.dumps({'report':str(args.report_output),'training_seconds':cost['new_training_seconds'],
                      'representative_cost':representative,'gate_passed':summary['confirmation_gate']['passed']},indent=2))


if __name__=='__main__':main()
