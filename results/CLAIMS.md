# Claims ledger (paper numbers -> artefacts)

Historical ledger created on 2026-11-20, with later registrations retained below.
`scripts/check_claims.py` checks registered values against their committed artifacts.
The original rows map paper numbers to their sources (paths relative to `results/`).

Registered on 2026-12-11. At the same 4B context budget on the 351 RETECO TRAIN reserve questions, nine short excerpts score **0.272289797** pooled domain-macro nDCG@10, versus **0.275787892** for two long excerpts. Their paired contrast is **−0.003498095**. The nine-excerpt run processes **2,904,477** input tokens across 2,808 prompts. The frozen advancement rule is false. [Ranking scores and input cost](analysis/retained_context_breadth_results_20261211.json.gz) · [Step results](analysis/retained_context_breadth_steps_20261211.json.gz)

Registered on 2026-12-03. The 519 official dev query rankings independently reproduce the maintained **0.40674178097** macro score from the exported TREC files. The deployed LLM stages sum to **126,412,486** nonpadding input tokens across the 519 per-query records. In the archived-score replay, removing direct grades for **3,856** verified documents preserves all ordered rankings. [TREC validation](analysis/maintained_dev_run_validation_20261203.json) · [Query-level cost records](analysis/official_llm_path_cost_20261203.json)

Official TRAIN and independent benchmark claims have separate populations. **584** native questions require at least two distinct labeled documents. Their dense head contains too few relevant slots in **214** cases, and **57** could recover complete evidence with unchanged binary nDCG. On the independent twelve full BRIGHT collections, the tuned CE adds **0.01520** macro nDCG@10 under frozen retrieval. The gate reaggregates the native query classes and BRIGHT collection-level differences. [Native inventory](analysis/native_minimum_evidence_inventory_20261203.json.gz) · [Bottleneck classes](analysis/native_step_bottlenecks_dense_20261203.json.gz) · [BRIGHT collection estimates](analysis/bright_full_pipeline_results_20261202.json.gz)

Registered on 2026-12-02: fixed fresh two-probe confirmation gives MuSiQue
nDCG@10 0.692736 (+0.004104) on 192 new questions and temporal-news change
0 on 42 new questions. The predeclared joint advancement gate is false.
Source: `analysis/probe_bge_confirmation_summary_20261202.json`, with complete
pre-grading ranks frozen in commit `8c32c5a`. These are independent benchmark
scores, separate from official dev 0.40674178. Train temporal preparation has
4,354 distinct positive query-document pairs and 4,381 annotation rows;
source: `analysis/grounded_time_pairs_manifest_20261202.json.gz`. Neither
preparation nor this confirmation introduces a new promoted system.

The historical ledger is retained below. Additional component claims registered
on 2026-11-30 use `analysis/query_adapter_budget_20261130.json`: eight-epoch
pooled nDCG@10 is 0.237070 on 242 queries (thirteen domains) and 0.231526 on
191 queries (eight domains); Recall@100 changes are -0.008537 and +0.021195.
These are first-stage retrieval diagnostics. The official system reference
remains 0.40674178 on 519 dev queries across thirteen domains. Full budget and
independent-transfer tables are in `docs/QUERY_ADAPTER_RESULTS_20261130.md`.

The subsequent five-way protection study registers positive-floor Recall@100
0.629443/0.663782 on the 242/191 native panels and step-floor nDCG gain
+0.012169 over ordinary adaptation on the third fresh MuSiQue block.
`analysis/query_evidence_preservation_20261130.json` retains the full controls,
intervals, other metrics and the new block's separate frozen baseline.

The subsequent exploratory direction/radius audit registers +0.007720 and
+0.004689 nDCG contrasts for the positive-floor direction on MuSiQue and
temporal news. Source: `analysis/query_direction_radius_20261130.json`, with
all four targets, the original six arms and the explicit post-assessment role.

| claim | paper | artefact | source |
|---|---|---|---|
| frozen dev nDCG@10 | 0.3581 | 0.3581 | `aggregate_sub_sft_e2bc_dev.json` |
| frozen dev nDCG@10, re-verified 2026-11-20 | 0.3581 | 0.3581 | `FROZEN_BASELINE_20261120.json` |
| bounded-replacement oracle (cap 3, one swap) | 0.3769 | 0.3769 | `replacement_v2/oracle_fixed_dev.json` |
| frozen gain vs zero-shot | 0.0332 | 0.0331 | `boot_dom_e2_vs_zs.json` |
| frozen CI low | 0.0192 | 0.0192 | `boot_dom_e2_vs_zs.json` |
| frozen CI high | 0.0472 | 0.0472 | `boot_dom_e2_vs_zs.json` |
| dense dev nDCG@10 | 0.2943 | 0.2943 | `aggregate_dense_mxbai_dev.json` |
| zero-shot CE dev | 0.3249 | 0.3249 | `aggregate_sub_zs11_dev.json` |
| full-question arm dev | 0.3443 | 0.3443 | `aggregate_sub_cx_qv_dev.json` |
| same-code retrain dev | 0.3470 | 0.3470 | `aggregate_sub_lx_possum_dev.json` |
| deployment-budget epoch dev | 0.3428 | 0.3428 | `aggregate_sub_lx_ep1_dev.json` |
| cx_qv fused at best w | 0.3546 | 0.3546 | `CE_FUSION_PROBE.json` |
| cx_qv cross-encoder alone | 0.3153 | 0.3152 | `CE_FUSION_PROBE.json` |
| lx_possum cross-encoder alone | 0.2756 | 0.2755 | `CE_FUSION_PROBE.json` |
| cx_qv fusion at w=1 | 0.3443 | 0.3443 | `CE_FUSION_PROBE.json` |
| BM25 baseline (organisers) | 0.1147 | 0.1147 | `PHASE9_PLAN.md (organisers' data page)` |

## Replacement study (2026-11-20)

| claim | paper | artefact | source |
|---|---|---|---|
| Direct dev nDCG@10 | 0.3646 | 0.3646 | `replacement_v2/exp_direct_context_dev.json` |
| Direct delta (CI) | 0.0065 [0.0021, 0.0117] | 0.0065 [0.0021, 0.0117] | `replacement_v2/exp_direct_context_dev.json` |
| Context dev nDCG@10 | 0.3632 | 0.3632 | `replacement_v2/exp_direct_context_dev.json` |
| Direct - Context (paired) | -0.0015 [-0.0051, 0.0015] | -0.0015 [-0.0051, 0.0015] | `replacement_v2/compare_ctx_vs_direct.json` |
| per-doc scoring dev | 0.3598 | 0.3598 | `replacement_v2/exp_perdoc_dev.json` |
| active PRP dev | 0.3626 | 0.3626 | `replacement_v2/exp_active_dev.json` |
| Qwen3-Reranker single swap (left-padded rerun) | 0.3620 | 0.3620 | `replacement_v2/reranker_pool_dev.json` |
| Qwen3-Reranker full 13-doc rerank (left-padded rerun) | 0.3049 | 0.3049 | `replacement_v2/reranker_pool_dev.json` |
| Qwen3-Reranker dense-100 rerank (left-padded rerun) | 0.2213 | 0.2213 | `replacement_v2/reranker_deep100_dev.json` |
| FollowIR Core17 frozen fusion, original instructions | 0.2674 | 0.2674 | `replacement_v2/followir/scores_followir_core17.json` |
| FollowIR Core17 frozen fusion, changed instructions | 0.1761 | 0.1761 | `replacement_v2/followir/scores_followir_core17.json` |
| FollowIR Core17 Direct gain (binary nDCG) | +0.0084 | +0.0084 | `replacement_v2/followir/exp_followir_dev.json` |
| Reranker start -> Direct correction | 0.2696 | 0.2696 | `replacement_v2/exp_rr20_dev.json` |
| budget: 1 candidate | 0.3610 | 0.3610 | `replacement_v2/exp_budget_cap1.json` |
| budget: 2 candidates | 0.3655 | 0.3655 | `replacement_v2/exp_budget_cap2.json` |
| ablation: no abstention | 0.3647 | 0.3647 | `replacement_v2/ablations_dev.json` |
| ablation: forward order only | 0.3596 | 0.3596 | `replacement_v2/ablations_dev.json` |
| gate: logistic regression (tau) | 0.0065 (tau 0.0549) | 0.0065 (tau 0.0549) | `replacement_v2/gate_eval.json` |
| gate: cheap gap rule | 0.0072 | 0.0072 | `replacement_v2/gate_eval.json` |
| gate: pre-call cheap gate (judge calls) | 0.0011 (15.6%) | 0.0011 (15.6%) | `replacement_v2/gate_eval.json` |
| fold f0 / f1 / f2 delta | 0.0007 / 0.0032 / 0.0068 | 0.0007 / 0.0032 / 0.0068 | `replacement_v2/exp_train_f0.json` ... `exp_train_f2.json` |
| calibration split delta | -0.0014 | -0.0014 | `replacement_v2/exp_train_fall.json` |
| dense-start replacement (dense 0.2943) | 0.3049 (+0.0106 [+0.0048, +0.0167]) | same | `replacement_v2/exp_dense_start_dev.json` |
| Qwen3-Reranker start + Direct | 0.2348 (+0.0186 [+0.0118, +0.0258], base 0.2162) | same | `replacement_v2/exp_rr_start_dev.json` |

Gate: `/d/anaconda/python.exe scripts/check_claims.py` exits 0 with
`RESULT: all claims traceable`. The BM25 row is the organisers' published
baseline, not our computation; everything else recomputes from a local file.

## Locked wider-pool vote (2026-11-26)

| claim | value | source |
|---|---:|---|
| Official dev comparator | 0.40674178 | `analysis/locked-local-vote-official-summary-20261126.json` |
| Locked official dev vote | 0.40606868 | `analysis/locked-local-vote-official-summary-20261126.json` |
| Paired official dev change | −0.00067310 | `analysis/locked-local-vote-official-summary-20261126.json` |
| Queries with an outside judged positive in the 8B vote | 22 | `analysis/rrf-admission-official-20261126.json` |
| Queries with an outside judged positive in the final ten | 0 | `analysis/rrf-admission-official-20261126.json` |

## Three-seed protection and fixed-CE integration (2026-11-30)

These research claims are registered with `in_paper=False`; the main paper
retains its documented earlier snapshot. Intervals are pointwise joint
seed/source 95% intervals, with fixed observed domain/hop weights. All three
seeds, KL comparisons, other signs and costs remain in the full JSONs.

| Claim | Value | Source |
| --- | ---: | --- |
| Positive protection vs pooled, 242-panel Recall@100 | +0.015707805 | `analysis/query_protection_stability_20261130.json` |
| Positive protection vs pooled, fresh MuSiQue nDCG | +0.010774481 | same |
| Positive protection vs pooled, fresh MuSiQue Recall@100 | +0.013310185 | same |
| Positive protection vs pooled, fresh MuSiQue joint fusion | +0.010799888 | `analysis/query_protection_fusion_20261130.json` |
| Positive protection vs frozen, fresh MuSiQue joint fusion | −0.005647080 | same |
| Positive protection vs frozen, fresh news joint fusion | +0.003069857 | same |
| Measured positive seed-431 RTX3090 GPU-hours / 1,000 queries, 96:32 mixture | 0.475716448 | `analysis/query_protection_cost_audit_20261130.json` |

This round performs no official-dev/test evaluation. The complete competition
reference remains 0.40674178096988606. The three-seed averages describe
individual models rather than an inference ensemble. The separate boundary
audit retains all 944 usable steps and all objectives, including the one
probability-up/support-loss case per protected seed.

## Final-ranking query objectives and official train inventory (2026-11-30)

All new claims are `in_paper=False`. External values here are the previously
assessed 96+32 block used as development, with fixed top-100 candidates.
The failed promotion gate opens no new external questions and adds no
official-dev/test score. Full controls, seeds and pointwise intervals remain
in the source JSONs.

| Claim | Value | Source |
| --- | ---: | --- |
| Fused-target correction, assessed MuSiQue | 0.536027075 | `analysis/query_fusion_correction_20261130.json` |
| Fused target vs archived KL on assessed MuSiQue | +0.006159554 | same |
| Fused-target correction, assessed news | 0.810063222 | same |
| Fused target vs frozen, native query-domain diagnosis | −0.000742331 | `analysis/query_fusion_native_20261130.json` |
| Fused direction vs KL at KL radius, assessed news | −0.024321391 | `analysis/query_fusion_radius_20261130.json` |
| Official queries eligible under current complete-128 pool | 1210 | `analysis/query_training_coverage_20261130.json` |
| Additional eligible official queries beyond current 450 | 760 | same |
| Representative stage RTX3090 GPU-hours per 1,000 corrected queries | 0.488573084 | `analysis/query_fusion_cost_20261130.json` |

The cost uses measured unchanged CE/query/search stages plus the newly
measured adapted query stage; it is not a new single-process service timing.
Matched-radius counterfactuals require three query inputs, versus two for
the original trained correction and one for the frozen reference.


## Matched official-query coverage and reserved confirmation (2026-11-30)

All entries below are `in_paper=False`. Native panels and previous 96+32
questions are development. Fresh external results use a separately reserved
48+32 block. Primary is 1x update budget; 3x effects remain secondary.
The complete four-case/three-seed tables and pointwise intervals are retained.

| Claim | Value | Source |
| --- | ---: | --- |
| Primary 242 Recall100 expansion gain | +0.013607804 | `analysis/query_coverage_development_20261130.json` |
| Longer-budget 242 Recall100 expansion gain | +0.037304647 | same |
| 242 Recall100 data-by-budget interaction | +0.023696843 | same |
| Longer-budget 191 step-coverage expansion gain | +0.020101088 | same |
| Fresh MuSiQue longer-budget support Recall100 gain | +0.020254630 | `analysis/query_coverage_confirmation_20261130.json` |
| Fresh news longer-budget nDCG gain | +0.027089453 | same |
| Fresh MuSiQue expanded primary joint fusion | 0.585994080 | `analysis/query_coverage_fusion_confirmation_20261130.json` |
| Fresh news expanded primary joint fusion | 0.807983362 | same |
| Fresh MuSiQue isolated primary expansion fusion gain | +0.003013967 | same |
| Fresh news isolated primary expansion fusion gain | +0.004490534 | same |
| Measured primary RTX3090 stage-hours per thousand queries | 0.960726289 | `analysis/query_coverage_cost_20261130.json` |
| Primary 242 recall minimum leave-one-domain gain | +0.009186232 | `analysis/query_coverage_robustness_20261130.json` |

The isolated primary fusion gain intervals span zero. The overall MuSiQue
fusion gain against frozen also includes existing KL adaptation. No seed or
budget is selected from confirmation. Cost is the measured 48:32 mixture
with separately recorded loading/preparation/process overheads, shared
GPU load, and local RTX4060 search. Three-seed averages are individual
model scores, not an inference ensemble. The official reference remains
0.40674178096988606; this study adds no official-dev/test evaluation.
