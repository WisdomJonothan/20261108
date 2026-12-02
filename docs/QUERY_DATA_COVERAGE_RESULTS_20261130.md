# Official-query coverage under matched training budgets: complete results

The matched 450-to-1,210 comparison is complete: 18 new training trajectories, 36 budget checkpoints, three seeds, and a separately reserved 48+32 transfer block. The recent programme now totals 90 new fits. Older studies and failed gates remain preserved.

**Finding.** Expanding the official fitting pool while holding domain exposures and optimizer/query counts fixed improves evidence retention, especially under the longer training budget. The primary 13-domain Recall@100 gain is +0.013608; the longer-budget gain is +0.037305. On fresh independent data, the longer-budget contrasts improve MuSiQue Recall@100 and temporal-news nDCG. Primary extra-data effects on final fusion are +0.003014 / +0.004491, with intervals spanning zero. This provides a stronger baseline and an empirically testable budget/coverage interaction for subsequent methods.

## Protocol and scope

[The registered protocol](QUERY_DATA_COVERAGE_PROTOCOL_20261130.md) fixes all cases before fitting. Original fitting rows, 128-document pools, document vectors, KL recipe, 131,072 LoRA parameters, optimizer and initialization are retained. All 760 additions come from official RETECO train; external labels are used only for assessment. One History query needs 131 slots and remains excluded with its reason recorded.

The original 450-row sampler supplies the domain at every training position. The larger pool cycles through a seeded shuffled queue within that same domain. Updates, query input counts, group sizes and domain weights match exactly. Tokens and padding are measured separately because the texts differ. All available larger-pool queries are seen by the first snapshot. The original 450 cohort was previously curated; the estimand is replacing that cohort with the specified expanded pool, including its changed within-domain mix. A random-450 cohort control would address sample-composition effects in a later study.

**Budget labels:** 1x and 3x mean 8 and 24 reference exposure cycles of the original 450 sampler. They do not mean 8 or 24 full passes over 1,210 questions. The 1x counts for folds 0/1/transfer are 112/120/232 updates and 1,768/1,832/3,600 query inputs; 3x triples these counts. Each seed fits six trajectories and saves two snapshots per trajectory. Seeds are 431, 432, 433; reported averages describe individual models rather than a deployment ensemble.

Native 450 and 242 panels cover 13 domains; historical 191 covers eight. These are previously assessed diagnostic/development panels, with whole-domain-group exclusion from query fitting. The fixed CE has its own earlier RETECO training exposure. The assessed 96 MuSiQue + 32 news questions are development. The primary expanded 1x model passed every registered gate; no seed, budget or coefficient was selected.

Fresh confirmation contains 16 questions per MuSiQue hop (48 total) plus 32 news questions. Selection excludes previous IDs and normalized query text. The models were fixed before query selection, and component plus fusion predictions were publicly hash-locked before their respective grading. The fixed corpora contain 21,100 MuSiQue paragraphs and 609 news articles, with author support labels. These are support-retrieval collections, separate from full-benchmark leaderboard scores. Across the recent five confirmation blocks there are 432 MuSiQue and 160 news questions. The MuSiQue four-hop reserve has only four questions after this scan, which motivates another independent collection for future larger tests.

The maintained competition reference remains **0.40674178096988606**, on official 519-query/13-domain dev. This study adds no official-dev/test assessment. The external dense+fixed-BGE pipeline below has its own frozen references; it is the paper pipeline rather than the later evidence/consensus competition stack. The [manuscript version note](PAPER_VERSION_NOTE_20261130.md) preserves these identities.

## First-stage component results

All scores are equal-domain or fixed-hop means. Step@100 uses the available official step annotations and its eligible-question denominator; on external collections it is support-document recall, equal to Recall@100, rather than new step annotations.

### Previously assessed development

| Panel | Pool / updates | Q | nDCG@10 | Recall@100 | Recall@1000 | Step/support@100 |
| --- | --- | --- | --- | --- | --- | --- |
| 450 | Frozen | 450 | 0.242811 | 0.679516 | 0.914415 | 0.814336 (405 q) |
| 450 | 450 / 1x | 450 | 0.268318 | 0.704908 | 0.922165 | 0.826114 (405 q) |
| 450 | 450 / 3x | 450 | 0.268404 | 0.698605 | 0.923029 | 0.819086 (405 q) |
| 450 | 1,210 / 1x | 450 | 0.270045 | 0.704839 | 0.925069 | 0.826199 (405 q) |
| 450 | 1,210 / 3x | 450 | 0.277754 | 0.706109 | 0.921531 | 0.814531 (405 q) |
| 242 | Frozen | 242 | 0.201090 | 0.617989 | 0.895475 | 0.762171 (223 q) |
| 242 | 450 / 1x | 242 | 0.234945 | 0.625703 | 0.907764 | 0.772272 (223 q) |
| 242 | 450 / 3x | 242 | 0.254851 | 0.606626 | 0.911435 | 0.737434 (223 q) |
| 242 | 1,210 / 1x | 242 | 0.238151 | 0.639311 | 0.905297 | 0.775025 (223 q) |
| 242 | 1,210 / 3x | 242 | 0.253526 | 0.643931 | 0.914460 | 0.751578 (223 q) |
| 191 | Frozen | 191 | 0.214054 | 0.639273 | 0.856258 | 0.785255 (176 q) |
| 191 | 450 / 1x | 191 | 0.233059 | 0.658302 | 0.850323 | 0.789001 (176 q) |
| 191 | 450 / 3x | 191 | 0.248632 | 0.628603 | 0.851794 | 0.752151 (176 q) |
| 191 | 1,210 / 1x | 191 | 0.237018 | 0.660664 | 0.857708 | 0.789557 (176 q) |
| 191 | 1,210 / 3x | 191 | 0.255133 | 0.637293 | 0.848612 | 0.772252 (176 q) |
| musique | Frozen | 96 | 0.441423 | 0.776042 | 0.944444 | 0.776042 (96 q) |
| musique | 450 / 1x | 96 | 0.445129 | 0.777488 | 0.940104 | 0.777488 (96 q) |
| musique | 450 / 3x | 96 | 0.443368 | 0.744792 | 0.944734 | 0.744792 (96 q) |
| musique | 1,210 / 1x | 96 | 0.445504 | 0.791667 | 0.940972 | 0.791667 (96 q) |
| musique | 1,210 / 3x | 96 | 0.455663 | 0.756076 | 0.938079 | 0.756076 (96 q) |
| multihop_news | Frozen | 32 | 0.752470 | 0.963542 | 1.000000 | 0.963542 (32 q) |
| multihop_news | 450 / 1x | 32 | 0.745065 | 0.968750 | 1.000000 | 0.968750 (32 q) |
| multihop_news | 450 / 3x | 32 | 0.703712 | 0.968750 | 1.000000 | 0.968750 (32 q) |
| multihop_news | 1,210 / 1x | 32 | 0.739430 | 0.968750 | 1.000000 | 0.968750 (32 q) |
| multihop_news | 1,210 / 3x | 32 | 0.716507 | 0.968750 | 1.000000 | 0.968750 (32 q) |

### Fresh confirmation

| Panel | Pool / updates | Q | nDCG@10 | Recall@100 | Recall@1000 | Step/support@100 |
| --- | --- | --- | --- | --- | --- | --- |
| musique | Frozen | 48 | 0.462948 | 0.798611 | 0.949653 | 0.798611 (48 q) |
| musique | 450 / 1x | 48 | 0.497764 | 0.798611 | 0.946181 | 0.798611 (48 q) |
| musique | 450 / 3x | 48 | 0.511356 | 0.762731 | 0.943287 | 0.762731 (48 q) |
| musique | 1,210 / 1x | 48 | 0.497703 | 0.800347 | 0.944444 | 0.800347 (48 q) |
| musique | 1,210 / 3x | 48 | 0.506853 | 0.782986 | 0.936921 | 0.782986 (48 q) |
| multihop_news | Frozen | 32 | 0.724879 | 0.984375 | 1.000000 | 0.984375 (32 q) |
| multihop_news | 450 / 1x | 32 | 0.715180 | 0.973958 | 1.000000 | 0.973958 (32 q) |
| multihop_news | 450 / 3x | 32 | 0.684637 | 0.963542 | 1.000000 | 0.963542 (32 q) |
| multihop_news | 1,210 / 1x | 32 | 0.716635 | 0.984375 | 1.000000 | 0.984375 (32 q) |
| multihop_news | 1,210 / 3x | 32 | 0.711727 | 0.968750 | 1.000000 | 0.968750 (32 q) |

![Data coverage and update-budget frontier](../plots/query_coverage_frontier_20261130.svg)

### Paired data effects and budget interaction

Intervals jointly resample the three global seeds and query-source clusters within fixed domain/hop strata (10,000 draws). These are pointwise intervals. The longer budget and interaction were registered secondary contrasts and remain reported as such; their positive intervals do not replace the primary endpoint.

| Role | Panel | Metric | 1x data effect [95% CI] | 3x data effect [95% CI] | Data x budget [95% CI] |
| --- | --- | --- | --- | --- | --- |
| dev | 242 | ndcg10 | +0.003206 [-0.008378, +0.013172] | -0.001325 [-0.016956, +0.010716] | -0.004531 [-0.023133, +0.012097] |
| dev | 242 | recall100 | +0.013608 [+0.002785, +0.026617] | +0.037305 [+0.019169, +0.057647] | +0.023697 [+0.007369, +0.040948] |
| dev | 191 | ndcg10 | +0.003959 [-0.005997, +0.019181] | +0.006501 [-0.005506, +0.017419] | +0.002542 [-0.013295, +0.015737] |
| dev | 191 | recall100 | +0.002363 [-0.003694, +0.009556] | +0.008689 [-0.003061, +0.021874] | +0.006327 [-0.004693, +0.019167] |
| dev | musique | ndcg10 | +0.000374 [-0.009788, +0.010316] | +0.012295 [-0.003392, +0.028944] | +0.011921 [-0.004174, +0.029206] |
| dev | musique | recall100 | +0.014178 [-0.002025, +0.032407] | +0.011285 [-0.000868, +0.025174] | -0.002894 [-0.022569, +0.015343] |
| dev | multihop_news | ndcg10 | -0.005635 [-0.024206, +0.012532] | +0.012794 [-0.011191, +0.038117] | +0.018429 [-0.014217, +0.048941] |
| dev | multihop_news | recall100 | +0.000000 [+0.000000, +0.000000] | +0.000000 [+0.000000, +0.000000] | +0.000000 [+0.000000, +0.000000] |
| fresh | musique | ndcg10 | -0.000061 [-0.014781, +0.013864] | -0.004503 [-0.021276, +0.012465] | -0.004442 [-0.023967, +0.014488] |
| fresh | musique | recall100 | +0.001736 [-0.010417, +0.015625] | +0.020255 [+0.001736, +0.045139] | +0.018519 [-0.001736, +0.043403] |
| fresh | multihop_news | ndcg10 | +0.001455 [-0.007379, +0.012642] | +0.027089 [+0.002411, +0.055295] | +0.025634 [+0.000426, +0.053810] |
| fresh | multihop_news | recall100 | +0.010417 [+0.000000, +0.041667] | +0.005208 [+0.000000, +0.031250] | -0.005208 [-0.031250, +0.020833] |

The 242-panel Recall@100 interaction is +0.023697 [+0.007369,+0.040948]. The 191-panel step-coverage 3x data effect is +0.020101 [+0.007743,+0.034381]. Fresh MuSiQue 3x support recall improves +0.020255 [+0.001736,+0.045139]; fresh news 3x nDCG improves +0.027089 [+0.002411,+0.055295]. This pattern supports broader training coverage as one practical protection against repeated-exposure degradation. Absolute fresh MuSiQue recall at 3x still trails frozen; fresh news 3x ranking also trails frozen. These baselines are retained in the tables.

![Paired data effects with all pointwise intervals](../plots/query_coverage_effects_20261130.svg)

### Domain sensitivity

Leaving one domain out recomputes the observed-domain point estimate. It is a descriptive concentration check, separate from the source/seed confidence intervals.

| Panel | Metric | Budget | Data effect | + / - / = domains | Leave-one-domain range |
| --- | --- | --- | --- | --- | --- |
| 242 | ndcg10 | 1x | +0.003206 | 6/6/1 | [-0.004017,+0.006586] |
| 242 | ndcg10 | 3x | -0.001325 | 10/3/0 | [-0.004279,+0.004660] |
| 242 | recall100 | 1x | +0.013608 | 6/1/6 | [+0.009186,+0.015366] |
| 242 | recall100 | 3x | +0.037305 | 10/1/2 | [+0.026524,+0.041185] |
| 242 | step100 | 1x | +0.002754 | 4/0/9 | [+0.001660,+0.002983] |
| 242 | step100 | 3x | +0.014144 | 5/0/8 | [+0.009767,+0.015322] |
| 191 | ndcg10 | 1x | +0.003959 | 3/5/0 | [-0.001721,+0.005831] |
| 191 | ndcg10 | 3x | +0.006501 | 6/2/0 | [+0.003446,+0.010009] |
| 191 | recall100 | 1x | +0.002363 | 6/1/1 | [+0.000672,+0.004700] |
| 191 | recall100 | 3x | +0.008689 | 5/2/1 | [+0.004724,+0.011862] |
| 191 | step100 | 1x | +0.000556 | 3/1/4 | [-0.000499,+0.002619] |
| 191 | step100 | 3x | +0.020101 | 7/0/1 | [+0.014044,+0.022973] |

## Final fusion: full candidate/scoring factorial

Every deployed arm reranks exactly 100 documents with the same canonical task-tuned BGE checkpoint. Within-query population z scores are fused equally. CE uses the title query, 256-word / 256-token cap, 250-BGE-token document windows, 192-BGE-token stride, pair length 510, FP16, max pooling, batch 32. The model SHA is `0227ff42dca10494dde631590b8a45fc659f1fa92e54a4aa25e87acacd24e682`.

CE-only changes candidate membership; score-only fixes original membership and changes dense scores; candidate-only changes membership but retains original dense scoring; joint changes both. The two off-diagonal diagnostics need two query inputs, while joint deployment needs one. Shared score caching changes research compute, never the per-arm document budget.

### Development

| Panel | Pool / updates | CE only | Scores only | Candidates only | Joint |
| --- | --- | --- | --- | --- | --- |
| musique | Frozen | 0.507161 | — | — | 0.536720 |
| musique | 450 / 1x | 0.516584 | 0.529866 | 0.533952 | 0.530054 |
| musique | 450 / 3x | 0.515766 | 0.534241 | 0.534634 | 0.524603 |
| musique | 1,210 / 1x | 0.519075 | 0.530803 | 0.534700 | 0.528255 |
| musique | 1,210 / 3x | 0.509800 | 0.528614 | 0.534378 | 0.528923 |
| multihop_news | Frozen | 0.769958 | — | — | 0.816584 |
| multihop_news | 450 / 1x | 0.761706 | 0.823778 | 0.809512 | 0.822642 |
| multihop_news | 450 / 3x | 0.761823 | 0.810280 | 0.809512 | 0.812855 |
| multihop_news | 1,210 / 1x | 0.761706 | 0.825227 | 0.814226 | 0.824516 |
| multihop_news | 1,210 / 3x | 0.761823 | 0.819475 | 0.809512 | 0.820043 |

### Fresh confirmation

| Panel | Pool / updates | CE only | Scores only | Candidates only | Joint |
| --- | --- | --- | --- | --- | --- |
| musique | Frozen | 0.556191 | — | — | 0.562699 |
| musique | 450 / 1x | 0.578050 | 0.585394 | 0.570381 | 0.582980 |
| musique | 450 / 3x | 0.580895 | 0.599709 | 0.570645 | 0.593969 |
| musique | 1,210 / 1x | 0.576393 | 0.586461 | 0.570028 | 0.585994 |
| musique | 1,210 / 3x | 0.583967 | 0.600886 | 0.569910 | 0.597695 |
| multihop_news | Frozen | 0.800108 | — | — | 0.795550 |
| multihop_news | 450 / 1x | 0.794717 | 0.816497 | 0.802193 | 0.803493 |
| multihop_news | 450 / 3x | 0.794209 | 0.802860 | 0.795631 | 0.783251 |
| multihop_news | 1,210 / 1x | 0.799659 | 0.814503 | 0.800434 | 0.807983 |
| multihop_news | 1,210 / 3x | 0.793272 | 0.805972 | 0.796480 | 0.790354 |

| Fresh panel | Contrast | Mean [joint 95% CI] | Seed 431 / 432 / 433 |
| --- | --- | --- | --- |
| musique | large_e8__joint_vs_small_e8__joint | +0.003014 [-0.008560, +0.015266] | -0.001276, +0.006234, +0.004084 |
| musique | large_e24__joint_vs_small_e24__joint | +0.003726 [-0.012669, +0.017941] | +0.013343, -0.004555, +0.002389 |
| musique | large_e8__joint_vs_frozen | +0.023295 [+0.005052, +0.042202] | +0.018346, +0.025314, +0.026225 |
| multihop_news | large_e8__joint_vs_small_e8__joint | +0.004491 [-0.003567, +0.014079] | +0.006375, +0.002714, +0.004382 |
| multihop_news | large_e24__joint_vs_small_e24__joint | +0.007103 [-0.021159, +0.045376] | +0.005577, +0.014880, +0.000852 |
| multihop_news | large_e8__joint_vs_frozen | +0.012434 [-0.019834, +0.049601] | +0.011391, +0.014503, +0.011408 |

Fresh MuSiQue expanded-1x fusion is 0.585994 versus frozen 0.562699, +0.023295 [+0.005052,+0.042202]. Its isolated expansion effect relative to the paired 450-1x model is +0.003014; the remainder includes KL adaptation already present in the smaller-pool control. News expanded-1x is 0.807983 versus paired 0.803493 and frozen 0.795550. The 0.597695 MuSiQue 3x result is a secondary external setting, separate from the competition score and primary setting. All cases remain visible rather than selecting that peak.

## Actual costs and inference budget

No generative model is used in this comparison. Prompt/generation API calls are zero. Token counts below are actual encoder and CE input tokens, including repeated windows and padding where stated. A logical window input and a batched model forward are different cost units.

| Measured 48:32 mixture | Frozen | 1,210 / 1x / seed 431 |
| --- | --- | --- |
| Query inputs / question | 1.000000 | 1.000000 |
| Query batch forwards / question (amortized) | 0.062500 | 0.062500 |
| Query real input tokens / question | 51.775000 | 51.775000 |
| Query padded tokens / question | 72.800000 | 72.800000 |
| CE documents / question | 100.000000 | 100.000000 |
| CE window inputs / question | 608.525000 | 606.000000 |
| CE forward batches / question | 19.562500 | 19.537500 |
| CE real input tokens / question | 183282.512500 | 182285.325000 |
| CE padded tokens / question | 194577.187500 | 193798.875000 |
| CE scoring seconds / question | 3.502983 | 3.456939 |
| Query + search + CE seconds / question | 3.512988 | 3.458791 |
| Stage-sum throughput questions / second | 0.284658 | 0.289118 |
| CE job seconds / question incl. model load / preparation | 3.631655 | 3.592981 |
| CE approximate process wall seconds / question | 3.705216 | 3.660477 |
| RTX3090 stage GPU-hours / 1,000 questions | 0.974711 | 0.960726 |
| RTX4060 search GPU-hours / 1,000 questions | 0.001119 | 0.000049 |
| CE timed-job GPU-hours / 1,000 incl. load / preparation | 1.008793 | 0.998050 |
| CE approximate full-process GPU-hours / 1,000 | 1.029227 | 1.016799 |
| Query allocated tensor peak MiB | 714.270996 | 715.458496 |
| CE allocated tensor peak MiB | 1347.051270 | 1347.051270 |
| CE CUDA reservation peak MiB | 2546.000000 | 2706.000000 |

| Dataset | Q | CE windows/q | CE real tokens/q | CE padded tokens/q | CE s/q | p50 s | p95 s | q/s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| musique | 48 | 107.104 | 17438.271 | 29385.688 | 0.524263 | 0.518544 | 0.617326 | 1.907438 |
| multihop_news | 32 | 1354.344 | 429555.906 | 440418.656 | 7.855953 | 7.640460 | 9.225342 | 0.127292 |

The reference mixture is 48:32, so 40% of questions use long news articles. Earlier 96:32 studies have a different mixture and shared-GPU load. These stage timings were taken on a shared server with separately loaded stages and different warm-up histories; they are deployment-budget measurements rather than a model-speedup or single-tenant latency claim. The approximate process timer includes imports/hashing/setup and has one-second file-mtime resolution. Query-encoder setup and job-wall audits are included in the JSON as separate stages, not silently omitted or combined into a supposed request latency.

Tensor/reservation peaks exclude additional CUDA context and do not claim simultaneous encoder/CE residence. Frozen document indexes are reused. Runtime versions, full training/query profiles, every factorial arm's logical costs, and raw process-wall audit are retained in `query_coverage_cost_20261130.json`.

At the primary measured stage budget, 1,000 queries cost **0.960726289 × P3090 + 0.000048911 × P4060**, where P is the actual hourly GPU rate in the user's currency. API charge is zero; a currency rate is not assumed. The full CE process is separately 1.016799 GPU-hours per 1,000 including startup; add separately measured encoder setup/search as appropriate to the deployment.

Training totals **2654.487031 GPU-seconds** over eighteen full trajectories and 129,600 query inputs. The 1x snapshots are prefixes of 3x trajectories and are counted once. Training tensor peaks are approximately 818 MiB. Total process walltime and extra frozen-reference encoding are separately recorded for each seed.

New shared development CE work uses **8,282 windows**; fresh union scoring uses **69,292 windows** across two shards. Additional uncached cost-audit passes use 48,682 frozen and 48,480 primary windows. These are research costs, separate from one deployed arm. Fresh encoder research evaluates 1,200 query inputs (three seeds times five encodings of 80 questions), whereas primary deployment uses one per question.

## Replays, prediction locks and retained evidence

All 154,880 training vector entries match the fixed official corpus vectors; the original 450-row prefix, official positives and usable step masks match. All nine paired fold/seed sampler checks pass. Software replay reproduces 1,664 archived fusion top-ten cases, plus synthetic metric/interaction checks.

Frozen query encodings reproduce bitwise. The newly retrained 450/1x adapter weights are not bitwise equal to the older KL checkpoints, despite identical initialization and update/input/token/padding counters. Mean normalized-query cosine distances are 7.98e-7, 8.14e-7 and 7.91e-7. The paired data contrast uses the simultaneously retrained 450 control throughout. Parameter differences and checkpoint hashes remain archived without an untested attribution.

Separate uncached CE timing has maximum logit differences of 0.013671875 (frozen) and 0.01171875 (primary) relative to shared scoring. Both reproduce the exact locked top-ten order and membership for all 80 questions. The locked primary predictions were never replaced with timing-pass predictions.

| Artifact | SHA256 |
| --- | --- |
| Development component ranks | 1861e700787212e11a502f2d7f052ed9e1d490a6206a8105803908600add38c3 |
| Development fusion ranks | 4b4399dcfdf9d9084cd8962b766314d0644dc635cee49af0b22477b71207b625 |
| Fresh query manifest | b04324d785bf2b1990455ce425ed84a4bec75dd842fed6d4785964a50292192e |
| Fresh component ranks | dbcdd2b02c14ec9931879c34dc82eccf1d2026420ca33b21db000110181ec25e |
| Fresh CE rows | 167653b4d75b9e7d1f6cf652ceb1cb7eb349318366395465cd5b5f4dfb2aef69 |
| Fresh fusion ranks | 43ffbe872674225bd153e6ed92b327f639b48190673cc47079d5dd7d80fb2809 |

Public pre-assessment history: protocol commit `069c56c`; passing gate and fresh selection `218d33b`; fresh component-prediction lock `000a5f9`; complete fresh fusion-prediction lock `8273c66`. All summary artifacts are registered separately from manuscript claims.

## Contribution and next controlled question

The research sequence now links three observed effects: adaptation can improve top-ten ranking while losing candidate evidence; protection objectives recover part of that loss but simple KL is a strong control; and the interaction between training coverage and repeated updates changes evidence retention. This round establishes the expanded official-data KL baseline that a new evidence-aware method should beat at the same update and inference budgets. Data expansion itself is a baseline improvement rather than a new architecture.

The immediate next design should use this stronger baseline and explain a specific remaining error. A useful research question is whether controlling which evidence remains near the candidate boundary yields gains beyond full distribution KL across both short and long budgets. Future testing should retain random-cohort controls, a fresh independent collection, and the frozen official-dev policy. The current study ends with every planned case, cost measurement and confirmation result archived; it makes no new official-score or first-in-literature claim.

## Per-seed component scores

Each cell lists seeds 431 / 432 / 433. Complete Recall@1000, source-stratified effects and eligible-step denominators remain in the committed JSONs.

| Role | Panel | Pool / updates | nDCG@10 per seed | Recall@100 per seed |
| --- | --- | --- | --- | --- |
| dev | 450 | 450 / 1x | 0.270184 / 0.268486 / 0.266285 | 0.705033 / 0.705911 / 0.703781 |
| dev | 450 | 450 / 3x | 0.272101 / 0.264193 / 0.268919 | 0.697501 / 0.701291 / 0.697025 |
| dev | 450 | 1,210 / 1x | 0.269941 / 0.269747 / 0.270447 | 0.710436 / 0.701807 / 0.702274 |
| dev | 450 | 1,210 / 3x | 0.277306 / 0.278266 / 0.277690 | 0.706223 / 0.703193 / 0.708911 |
| dev | 242 | 450 / 1x | 0.237019 / 0.233664 / 0.234153 | 0.624143 / 0.628823 / 0.624143 |
| dev | 242 | 450 / 3x | 0.257799 / 0.256476 / 0.250278 | 0.605169 / 0.608840 / 0.605870 |
| dev | 242 | 1,210 / 1x | 0.238067 / 0.239162 / 0.237225 | 0.641702 / 0.637543 / 0.638688 |
| dev | 242 | 1,210 / 3x | 0.255309 / 0.252877 / 0.252393 | 0.645402 / 0.639106 / 0.647286 |
| dev | 191 | 450 / 1x | 0.234403 / 0.230159 / 0.234616 | 0.659913 / 0.657996 / 0.656996 |
| dev | 191 | 450 / 3x | 0.248979 / 0.247440 / 0.249477 | 0.628661 / 0.629183 / 0.627966 |
| dev | 191 | 1,210 / 1x | 0.238119 / 0.239345 / 0.233589 | 0.659538 / 0.659815 / 0.662640 |
| dev | 191 | 1,210 / 3x | 0.249279 / 0.257246 / 0.258873 | 0.636224 / 0.639762 / 0.635892 |
| dev | musique | 450 / 1x | 0.444589 / 0.446066 / 0.444733 | 0.778646 / 0.778646 / 0.775174 |
| dev | musique | 450 / 3x | 0.445955 / 0.444487 / 0.439661 | 0.744792 / 0.742188 / 0.747396 |
| dev | musique | 1,210 / 1x | 0.442065 / 0.450042 / 0.444403 | 0.787326 / 0.797743 / 0.789931 |
| dev | musique | 1,210 / 3x | 0.456583 / 0.454316 / 0.456090 | 0.753472 / 0.758681 / 0.756076 |
| dev | multihop_news | 450 / 1x | 0.739785 / 0.750237 / 0.745173 | 0.968750 / 0.968750 / 0.968750 |
| dev | multihop_news | 450 / 3x | 0.706329 / 0.702185 / 0.702623 | 0.968750 / 0.968750 / 0.968750 |
| dev | multihop_news | 1,210 / 1x | 0.737508 / 0.737735 / 0.743047 | 0.968750 / 0.968750 / 0.968750 |
| dev | multihop_news | 1,210 / 3x | 0.723758 / 0.706147 / 0.719615 | 0.968750 / 0.968750 / 0.968750 |
| fresh | musique | 450 / 1x | 0.491250 / 0.503254 / 0.498787 | 0.800347 / 0.800347 / 0.795139 |
| fresh | musique | 450 / 3x | 0.509798 / 0.514760 / 0.509510 | 0.763889 / 0.762153 / 0.762153 |
| fresh | musique | 1,210 / 1x | 0.496505 / 0.498712 / 0.497892 | 0.800347 / 0.800347 / 0.800347 |
| fresh | musique | 1,210 / 3x | 0.505884 / 0.506308 / 0.508368 | 0.784722 / 0.774306 / 0.789931 |
| fresh | multihop_news | 450 / 1x | 0.714463 / 0.715791 / 0.715285 | 0.968750 / 0.968750 / 0.984375 |
| fresh | multihop_news | 450 / 3x | 0.681197 / 0.685550 / 0.687165 | 0.968750 / 0.953125 / 0.968750 |
| fresh | multihop_news | 1,210 / 1x | 0.723576 / 0.714730 / 0.711599 | 0.984375 / 0.984375 / 0.984375 |
| fresh | multihop_news | 1,210 / 3x | 0.711335 / 0.710903 / 0.712942 | 0.968750 / 0.968750 / 0.968750 |

Unit clarification (2026-12-02): the previous wording called the 250/192 document window units words. The unchanged `windows_of` implementation slices BGE tokenizer token IDs. This corrects the description only; no input, score or experiment parameter changed. The separate 256-word query pre-cap remains as implemented.
