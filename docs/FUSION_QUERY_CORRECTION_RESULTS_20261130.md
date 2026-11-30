# Fixed-candidate fusion query correction: completed results — 2026-11-30

Eighteen fixed-budget fits complete the registered comparison. Direct fused-rank training recovers MuSiQue performance to 0.536027 against the frozen 0.536720, while temporal news scores 0.810063 against 0.816584. Its promotion gate fails, so the comparison ends with no additional confirmation labels or official-dev evaluation. The full competition reference remains **0.40674178096988606**. The recent research programme now totals 72 new fits; this round reuses the already assessed 128-question block as development and adds zero fresh external assessment questions.

## Design and supervision scope

[Protocol](FUSION_QUERY_CORRECTION_PROTOCOL_20261130.md), committed as `d64a182d2a072a92aa0635d63be6320a32a2561a`, fixes two objectives, eight epochs and seeds 431/432/433. Dense-only nDCG pairwise training and fused dense+CE nDCG pairwise training both add the same full-128 reference KL penalty, with coefficients 1/1. The exact original dense top-100 lists are subsets of every original 128-document fitting pool. CE normalization uses the full 100-document population, not sampled groups. Pairwise loss includes relevant/negative swaps across the top-ten boundary. Six numerical edge/gradient checks pass, including rank 11 crossing ten and the unchanged legacy pooled/KL formulas.

Each objective/seed fits the two predetermined domain-excluded query adapters plus the full-450 transfer adapter, totaling eighteen new fits with 131,072 trainable parameters each. Initialization, question order, token/padding budgets and updates match between the new objectives. Every native query adapter excludes its complete target-domain group. The fixed BGE CE has prior RETECO training exposure; native results therefore diagnose query adaptation with a previously trained CE, not a completely unseen-domain system. Transfer fitting contains only official RETECO training data. External corpora and labels are never added to training.

Inference preserves all original top-100 memberships, so Recall@100 is identical for every arm: 0.776042 on MuSiQue and 0.963542 on news. A trained correction requires two query inputs, original retrieval plus adapted scoring, compared with one for the frozen reference. All correction controls share those two inputs and 100 CE documents. Each family is assessed with equal-z fusion, frozen-reference-variance normalization and fixed RRF k=60; no coefficient is selected. The assessed collection contains 96 MuSiQue questions in three balanced hop strata and 32 temporal-news questions. These are development results on the fixed 21,100-passage/609-article collections, separate from official task and full-benchmark leaderboard scores.

All reported intervals use 10,000 paired bootstrap draws with seeds resampled globally and question-source clusters resampled within fixed domains/hop strata. Cluster sizes retain query weighting. Native source IDs use the original query-prefix grouping; external resampling uses the unique question IDs. Intervals are pointwise 95% intervals, without a family-wise multiplicity claim. Repeated seeds do not triple the independent question count.

## All external rules and seeds

| Collection | Arm / score rule | Mean nDCG@10 | Seeds 431 / 432 / 433 | Delta from frozen |
| --- | --- | --- | --- | --- |
| musique | frozen | 0.536720 | 0.536720, 0.536720, 0.536720 | +0.000000 |
| musique | frozen_ce | 0.507161 | 0.507161, 0.507161, 0.507161 | -0.029559 |
| musique | pooled__standard | 0.520526 | 0.523899, 0.517577, 0.520102 | -0.016194 |
| musique | pooled__reference_variance | 0.517275 | 0.518908, 0.518522, 0.514394 | -0.019445 |
| musique | pooled__rrf60 | 0.508792 | 0.510963, 0.507428, 0.507985 | -0.027928 |
| musique | positive_guard__standard | 0.529738 | 0.531342, 0.528199, 0.529673 | -0.006982 |
| musique | positive_guard__reference_variance | 0.527715 | 0.527643, 0.530585, 0.524918 | -0.009005 |
| musique | positive_guard__rrf60 | 0.512696 | 0.511349, 0.514787, 0.511952 | -0.024024 |
| musique | kl_guard__standard | 0.529868 | 0.531581, 0.528195, 0.529827 | -0.006853 |
| musique | kl_guard__reference_variance | 0.529278 | 0.529451, 0.528848, 0.529535 | -0.007442 |
| musique | kl_guard__rrf60 | 0.521471 | 0.523014, 0.520684, 0.520713 | -0.015250 |
| musique | dense_ndcg_guard__standard | 0.534881 | 0.532012, 0.535606, 0.537025 | -0.001839 |
| musique | dense_ndcg_guard__reference_variance | 0.535406 | 0.532055, 0.536202, 0.537961 | -0.001314 |
| musique | dense_ndcg_guard__rrf60 | 0.517463 | 0.517646, 0.517276, 0.517469 | -0.019257 |
| musique | fusion_ndcg_guard__standard | 0.536027 | 0.535802, 0.535850, 0.536429 | -0.000693 |
| musique | fusion_ndcg_guard__reference_variance | 0.536987 | 0.537741, 0.536940, 0.536279 | +0.000267 |
| musique | fusion_ndcg_guard__rrf60 | 0.517752 | 0.517642, 0.517319, 0.518296 | -0.018968 |
| multihop_news | frozen | 0.816584 | 0.816584, 0.816584, 0.816584 | +0.000000 |
| multihop_news | frozen_ce | 0.769958 | 0.769958, 0.769958, 0.769958 | -0.046625 |
| multihop_news | pooled__standard | 0.812408 | 0.811045, 0.812624, 0.813554 | -0.004176 |
| multihop_news | pooled__reference_variance | 0.813182 | 0.813577, 0.812552, 0.813416 | -0.003402 |
| multihop_news | pooled__rrf60 | 0.782413 | 0.782436, 0.784802, 0.779999 | -0.034171 |
| multihop_news | positive_guard__standard | 0.818630 | 0.821183, 0.813524, 0.821183 | +0.002046 |
| multihop_news | positive_guard__reference_variance | 0.819120 | 0.817637, 0.816033, 0.823692 | +0.002537 |
| multihop_news | positive_guard__rrf60 | 0.799688 | 0.801508, 0.796677, 0.800880 | -0.016896 |
| multihop_news | kl_guard__standard | 0.823778 | 0.827068, 0.819558, 0.824708 | +0.007195 |
| multihop_news | kl_guard__reference_variance | 0.821813 | 0.827655, 0.820145, 0.817637 | +0.005229 |
| multihop_news | kl_guard__rrf60 | 0.801379 | 0.794535, 0.799347, 0.810255 | -0.015205 |
| multihop_news | dense_ndcg_guard__standard | 0.818203 | 0.818172, 0.818005, 0.818434 | +0.001620 |
| multihop_news | dense_ndcg_guard__reference_variance | 0.811184 | 0.810988, 0.811576, 0.810988 | -0.005400 |
| multihop_news | dense_ndcg_guard__rrf60 | 0.803826 | 0.805057, 0.806672, 0.799749 | -0.012758 |
| multihop_news | fusion_ndcg_guard__standard | 0.810063 | 0.810785, 0.810785, 0.808619 | -0.006520 |
| multihop_news | fusion_ndcg_guard__reference_variance | 0.807861 | 0.807437, 0.807779, 0.808366 | -0.008723 |
| multihop_news | fusion_ndcg_guard__rrf60 | 0.802215 | 0.800712, 0.803664, 0.802269 | -0.014369 |

### Primary paired contrasts

| Collection | Contrast | Mean delta | Joint seed/query-source 95% interval |
| --- | --- | --- | --- |
| musique | fusion_ndcg_guard__standard_vs_frozen | -0.000693 | [-0.012529, +0.011250] |
| musique | fusion_ndcg_guard__standard_vs_dense_ndcg_guard__standard | +0.001146 | [-0.005709, +0.007847] |
| musique | fusion_ndcg_guard__standard_vs_kl_guard__standard | +0.006160 | [-0.006979, +0.018766] |
| musique | fusion_ndcg_guard__standard_vs_kl_guard__reference_variance | +0.006749 | [-0.005284, +0.018439] |
| musique | fusion_ndcg_guard__standard_vs_kl_guard__rrf60 | +0.014557 | [-0.003509, +0.032908] |
| musique | fusion_ndcg_guard__standard_vs_positive_guard__standard | +0.006289 | [-0.006922, +0.019087] |
| musique | fusion_ndcg_guard__standard_vs_pooled__standard | +0.015501 | [-0.000278, +0.031202] |
| multihop_news | fusion_ndcg_guard__standard_vs_frozen | -0.006520 | [-0.026520, +0.007591] |
| multihop_news | fusion_ndcg_guard__standard_vs_dense_ndcg_guard__standard | -0.008140 | [-0.026796, +0.001952] |
| multihop_news | fusion_ndcg_guard__standard_vs_kl_guard__standard | -0.013715 | [-0.036236, +0.002275] |
| multihop_news | fusion_ndcg_guard__standard_vs_kl_guard__reference_variance | -0.011749 | [-0.030938, +0.002681] |
| multihop_news | fusion_ndcg_guard__standard_vs_kl_guard__rrf60 | +0.008684 | [-0.021961, +0.038500] |
| multihop_news | fusion_ndcg_guard__standard_vs_positive_guard__standard | -0.008567 | [-0.032946, +0.009843] |
| multihop_news | fusion_ndcg_guard__standard_vs_pooled__standard | -0.002344 | [-0.020036, +0.011998] |

Fused training adds +0.006160 over archived KL equal-z correction on MuSiQue and +0.001146 over the new dense-only pairwise control. Their intervals span zero. On news those contrasts are -0.013715 and -0.008140. Reference-variance inference yields a small MuSiQue mean increase for the fused model (+0.000267 versus frozen), with a news decline; this post-training control does not change the registered gate or become a selected submission policy. All three score rules remain in the table.

| Registered confirmation check | Passed |
| --- | --- |
| fusion_ndcg_guard__standard_vs_frozen_mean_at_least_0.002 | False |
| fusion_ndcg_guard__standard_vs_dense_ndcg_guard__standard_mean_at_least_0.002 | False |
| fusion_ndcg_guard__standard_vs_kl_guard__standard_mean_at_least_0.002 | True |
| fusion_ndcg_guard__standard_vs_kl_guard__reference_variance_mean_at_least_0.002 | True |
| fusion_ndcg_guard__standard_vs_kl_guard__rrf60_mean_at_least_0.002 | True |
| fusion_ndcg_guard__standard_vs_frozen_every_seed_positive | False |
| fusion_ndcg_guard__standard_vs_kl_guard__standard_every_seed_positive | True |
| news_mean_no_worse_than_minus_0.005 | False |

The decision is **end this comparison**. The reserved 48 MuSiQue plus 32 temporal-news questions remain unused. There is no best-seed choice, follow-up parameter sweep, new-dev claim or promoted correction.

## Native query-domain-excluded diagnosis

| Arm / rule | nDCG@10 | Step coverage@10 | nDCG queries | Step-annotated queries |
| --- | --- | --- | --- | --- |
| frozen | 0.300604 | 0.557414 | 450 | 405 |
| pooled__standard | 0.310749 | 0.553951 | 450 | 405 |
| pooled__reference_variance | 0.306193 | 0.536799 | 450 | 405 |
| pooled__rrf60 | 0.289939 | 0.536018 | 450 | 405 |
| positive_guard__standard | 0.308325 | 0.548232 | 450 | 405 |
| positive_guard__reference_variance | 0.310282 | 0.556485 | 450 | 405 |
| positive_guard__rrf60 | 0.289734 | 0.547582 | 450 | 405 |
| kl_guard__standard | 0.307241 | 0.543637 | 450 | 405 |
| kl_guard__reference_variance | 0.309098 | 0.553122 | 450 | 405 |
| kl_guard__rrf60 | 0.290986 | 0.547354 | 450 | 405 |
| dense_ndcg_guard__standard | 0.303092 | 0.556152 | 450 | 405 |
| dense_ndcg_guard__reference_variance | 0.303091 | 0.547775 | 450 | 405 |
| dense_ndcg_guard__rrf60 | 0.283590 | 0.534491 | 450 | 405 |
| fusion_ndcg_guard__standard | 0.299862 | 0.554986 | 450 | 405 |
| fusion_ndcg_guard__reference_variance | 0.298162 | 0.544930 | 450 | 405 |
| fusion_ndcg_guard__rrf60 | 0.284763 | 0.534976 | 450 | 405 |

The frozen native fusion scores 0.300604. Ordinary adaptation scores 0.310749, archived KL 0.307241, dense-only pairwise 0.303092 and fused pairwise 0.299862. Thus the new fused objective also stays near the frozen native result rather than improving that diagnosis. Step coverage for fused training is 0.554986 versus frozen 0.557414 (405 annotated queries), while nDCG uses 450 queries and thirteen equally weighted domains. This separates optimization/generalization evidence: the new target has not established a native gain that disappears only on external data. The new loss direction and its contrastive/KL balance deserve separate consideration; additional final-objective complexity is not promoted here.

![Matched final-ranking objective comparison](../results/analysis/query_fusion_objectives_20261130.svg)

## Matched-radius mechanism audit

[The post-assessment audit](FUSION_QUERY_RADIUS_AUDIT_20261130.md) was separately fixed before its interventions were calculated, then committed as `83f8eeb63e18afbf80303fa7896a44c3f534249f`. It uses assessed development questions and no additional fitting or labels. A unit-sphere construction holds query direction fixed while matching another model’s angular displacement. The maximum cosine-radius mismatch is 4.44e-16. All 1,536 original top-ten orders reproduce exactly across the frozen and three original model families/seeds. The interventions use three logical query inputs; original corrections use two. Cached vectors make actual additional neural inference zero.

| Collection | Direction / radius | Mean nDCG@10 | Seed values |
| --- | --- | --- | --- |
| musique | frozen | 0.536720 | 0.536720, 0.536720, 0.536720 |
| musique | kl_original | 0.529868 | 0.531581, 0.528195, 0.529827 |
| musique | dense_original | 0.534881 | 0.532012, 0.535606, 0.537025 |
| musique | fusion_original | 0.536027 | 0.535802, 0.535850, 0.536429 |
| musique | kl_at_fusion_radius | 0.531624 | 0.532418, 0.530923, 0.531530 |
| musique | dense_at_fusion_radius | 0.535121 | 0.532421, 0.535887, 0.537056 |
| musique | fusion_at_kl_radius | 0.537678 | 0.537090, 0.538818, 0.537126 |
| multihop_news | frozen | 0.816584 | 0.816584, 0.816584, 0.816584 |
| multihop_news | kl_original | 0.823778 | 0.827068, 0.819558, 0.824708 |
| multihop_news | dense_original | 0.818203 | 0.818172, 0.818005, 0.818434 |
| multihop_news | fusion_original | 0.810063 | 0.810785, 0.810785, 0.808619 |
| multihop_news | kl_at_fusion_radius | 0.826619 | 0.826619, 0.826619, 0.826619 |
| multihop_news | dense_at_fusion_radius | 0.818203 | 0.818172, 0.818005, 0.818434 |
| multihop_news | fusion_at_kl_radius | 0.799457 | 0.800634, 0.799535, 0.798202 |

| Collection | Matched-radius contrast | Mean delta | Joint 95% interval |
| --- | --- | --- | --- |
| musique | fusion_original_vs_kl_at_fusion_radius | +0.004403 | [-0.006048, +0.014862] |
| musique | fusion_original_vs_dense_at_fusion_radius | +0.000906 | [-0.005814, +0.007546] |
| musique | kl_at_fusion_radius_vs_kl_original | +0.001756 | [-0.005921, +0.009475] |
| musique | fusion_at_kl_radius_vs_kl_original | +0.007810 | [-0.005798, +0.021458] |
| musique | fusion_original_vs_frozen | -0.000693 | [-0.012529, +0.011250] |
| multihop_news | fusion_original_vs_kl_at_fusion_radius | -0.016556 | [-0.040264, +0.001102] |
| multihop_news | fusion_original_vs_dense_at_fusion_radius | -0.008140 | [-0.026796, +0.001952] |
| multihop_news | kl_at_fusion_radius_vs_kl_original | +0.002841 | [-0.001202, +0.013107] |
| multihop_news | fusion_at_kl_radius_vs_kl_original | -0.024321 | [-0.048833, -0.003996] |
| multihop_news | fusion_original_vs_frozen | -0.006520 | [-0.026520, +0.007591] |

At fused-training radius, its direction adds +0.004403 over KL on MuSiQue but -0.016556 on news; both intervals span zero. At KL radius, the fused direction adds +0.007810 on MuSiQue and loses -0.024321 on news, whose interval is wholly negative [-0.048833,-0.003996]. This local intervention shows collection-dependent direction effects; reducing update size alone is not a complete description. It supports retaining direction/transfer controls, rather than presenting a generally improved correction. The existing promotion gate is unchanged.

## Full cost record

| Seed | New fits | Training seconds | Query model inputs | Forward batches | Input tokens | Padded tokens | Peak tensor MiB |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 431 | 6 | 233.831 | 14400 | 7216 | 3911360 | 5179588 | 818.24 |
| 432 | 6 | 240.399 | 14400 | 7216 | 3911360 | 5167770 | 818.09 |
| 433 | 6 | 245.706 | 14400 | 7216 | 3911360 | 5194886 | 817.52 |

New training uses 719.936 measured RTX3090 seconds (0.199982 GPU-hours). Canonical target creation scores 45,000 documents / 154,875 windows, consuming 37,195,203 actual and 42,185,574 padded tokens. Scoring takes 566.678 summed GPU-seconds across two cards; the two complete CE jobs including loading/preparation sum to 745.910 seconds. Model generation/API calls are zero. All raw target profiles and newly measured encoding costs remain in the cost JSON.

| Fixed CE collection | Documents/q | Window inputs/q | Batch forwards/q | Input tokens/q | Padded tokens/q | Measured CE sec/q | CE throughput q/s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| musique | 100 | 107.98 | 4.00 | 18025 | 29776 | 0.3941 | 2.5374 |
| multihop_news | 100 | 1373.78 | 43.44 | 436084 | 446860 | 5.8312 | 0.1715 |

| Correction | Query inputs/q | Query tokens/q | Adapted encoder sec / batch128 | Stage-sum sec/q | Stage-sum throughput q/s | RTX3090 GPU-h/1000q |
| --- | --- | --- | --- | --- | --- | --- |
| pooled_s431 | 2 | 88.84 | 0.1363 | 1.7595 | 0.5683 | 0.488568 |
| pooled_s432 | 2 | 88.84 | 0.1374 | 1.7595 | 0.5683 | 0.488571 |
| pooled_s433 | 2 | 88.84 | 0.1866 | 1.7599 | 0.5682 | 0.488677 |
| positive_guard_s431 | 2 | 88.84 | 0.1367 | 1.7595 | 0.5683 | 0.488569 |
| positive_guard_s432 | 2 | 88.84 | 0.1379 | 1.7595 | 0.5683 | 0.488572 |
| positive_guard_s433 | 2 | 88.84 | 0.1392 | 1.7595 | 0.5683 | 0.488575 |
| kl_guard_s431 | 2 | 88.84 | 0.1369 | 1.7595 | 0.5683 | 0.488570 |
| kl_guard_s432 | 2 | 88.84 | 0.1377 | 1.7595 | 0.5683 | 0.488571 |
| kl_guard_s433 | 2 | 88.84 | 0.1379 | 1.7595 | 0.5683 | 0.488572 |
| dense_ndcg_guard_s431 | 2 | 88.84 | 0.1393 | 1.7595 | 0.5683 | 0.488575 |
| dense_ndcg_guard_s432 | 2 | 88.84 | 0.1386 | 1.7595 | 0.5683 | 0.488573 |
| dense_ndcg_guard_s433 | 2 | 88.84 | 0.1508 | 1.7596 | 0.5683 | 0.488600 |
| fusion_ndcg_guard_s431 | 2 | 88.84 | 0.1385 | 1.7595 | 0.5683 | 0.488573 |
| fusion_ndcg_guard_s432 | 2 | 88.84 | 0.1397 | 1.7595 | 0.5683 | 0.488576 |
| fusion_ndcg_guard_s433 | 2 | 88.84 | 0.1380 | 1.7595 | 0.5683 | 0.488572 |

All rows add the newly measured adapted-query profile to the original measured query/search and fixed-CE profiles. This is stage-profile accounting, not a newly timed single-process service. Query forward batches amortize to 0.125 per question (two batches of eight across 128 queries), with 88.84 actual / 117.25 padded query tokens. The common CE costs are 424.43 window inputs, 13.86 batch forwards, 122,539.73 actual and 134,047.05 padded tokens per question for the 96:32 mixture. Long news articles explain the corpus-specific timing difference. The native and radius audits add no neural inputs.

For representative fused seed 431, 1,000-question compute cost is **0.488573 × P3090 + 0.00018546 × P4060**, at actual hourly prices. API charge is zero; no currency rate is invented. Allocated tensor peaks are about 709.3 MiB for query encoding and 1346.8 MiB for CE; stages are separately loaded, CUDA context is additional, and CE reserved allocation was 2,682 MiB. CE total-job loading/preparation is retained in the reused raw profile, and index creation is outside amortized inference. Counterfactual matched-radius deployment needs three query inputs, which is a mechanism-audit budget rather than the trained correction's two.

## Official training-data inventory and next preparation

A train-only inventory finds 1211 official training questions, all with positive qrels. The query-adaptation branch currently fits 450; 1210 satisfy the unchanged complete-top100-plus-all-positives 128-document budget, leaving 760 additional eligible official questions. One question exceeds that pool budget and is recorded separately. The original CE's 1,071 groups are its own training set and are not replaced by these counts. This inventory neither trains a new model nor accesses dev labels.

| Domain | Official train queries | Current query fitting | Eligible full-128 pools | Gold in dense100 | Max union size |
| --- | --- | --- | --- | --- | --- |
| bitcoin | 70 | 31 | 70 | 53 | 107 |
| cardano | 36 | 29 | 36 | 31 | 105 |
| economics | 58 | 31 | 58 | 48 | 106 |
| genealogy | 80 | 34 | 80 | 61 | 104 |
| history | 561 | 91 | 560 | 526 | 131 |
| hsm | 105 | 54 | 105 | 92 | 104 |
| iota | 7 | 6 | 7 | 7 | 104 |
| law | 24 | 19 | 24 | 24 | 102 |
| monero | 46 | 31 | 46 | 38 | 104 |
| politics | 105 | 54 | 105 | 90 | 104 |
| quant | 24 | 19 | 24 | 19 | 103 |
| travel | 70 | 31 | 70 | 60 | 104 |
| workplace | 25 | 20 | 25 | 22 | 105 |

The eligible query-ID manifest and corpus-side source hashes are public. Predetermined domain-group training counts become 420/790 (full transfer 1,210), with domain weighting retained. The next independent training protocol should compare the strong KL recipe at 450 versus 1,210 official questions under matched optimizer-update budgets, with a separate longer-training arm to identify additional training-budget effects. Retain source/domain exclusions and keep confirmation predictions locked before grading. This provides a stronger reference before asking a new correction method to add value. That expanded-data training has not started in this completed comparison.

## Traceability and reproduction

| Object | SHA256 |
| --- | --- |
| Training CE target array | df9f14aebae1e5447c71c14ba54fac5fcfa1693939e59d0bd5edcaa3351e306c |
| Main correction predictions | 8e434645c6b48e881509bddc338f29890fa84255766e4d014b6b6d32d35b4e61 |
| Radius predictions | c76456cf174a190233fe64322a1c8cea44f5a45805973a7c295d990be4889d59 |
| Original fitting manifest | b690db70f7c131007dbbd4d5f63480f1b087b220cb8c4a80d4046c133eac371c |

Preparation/training/replay code was published as `ac4867b4eb4f1075b79a87c48531baecaf14ca27` before assessment. Original top-ten controls reproduce on 1,152 query/seed/family cases; 1,280 dot-product comparisons have maximum error 2.03e-7 against archived GPU scores. Query/vector manifests and all frozen vectors match, and the new objectives share exact within-seed fitting budgets. The full reproduction sequence is appended to [REPRODUCE](REPRODUCE.md). Public JSONs retain complete seeds, confidence intervals, costs, native diagnosis, radius interventions and the unused official-training inventory. Raw texts, checkpoints and prediction matrices remain outside Git; all earlier experiment records are retained.
