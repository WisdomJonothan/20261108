# Three-seed evidence protection and fixed-CE integration — 2026-11-30

Three seeds confirm that preserving previously attained evidence improves native Recall@100 and fresh MuSiQue retrieval relative to ordinary query adaptation. The final fixed-CE pipeline recovers much of the ordinary-adaptation loss on MuSiQue. KL preservation is a strong control, with the highest first-stage external means. The contribution supported by this round is a reproducible adaptation/availability/fusion tradeoff and an effective protection family; the strongest overall RETECO competition reference remains **0.40674178096988606**.

## Protocol and assessment roles

[The registered protocol](QUERY_PROTECTION_STABILITY_PROTOCOL_20261130.md) was committed as `3fddd3b4ffe7b245cf4d4eaa178a4303723e040b` before confirmation inference. All three objectives use eight epochs, the same 131,072-parameter query adapter, fixed document vectors, original official RETECO supervision, and seeds 431/432/433. The three objectives share initialization, updates and token/padding budgets within each seed. Seed 431 reuses nine original checkpoints after manifest/hash validation and adds zero training updates. Seeds 432/433 add eighteen fits, bringing the recent programme from 36 to 54 newly trained models. The 27 assessed checkpoints include the nine historical reuses.

All native query encodings exclude the complete target domain group from adaptation: two predetermined alternating domain groups fit on 221 or 229 original questions. Native panels were already assessed in preceding research rounds; this round checks stability on them. The transfer adapter fits all original 450 questions, without external question/answer labels. The external collection retains 21,100 Wikipedia passages for MuSiQue and 609 articles for temporal news, with author-provided support labels. These are fixed source-support retrieval collections, not published whole-benchmark leaderboard scores. The 191-question historical panel covers eight domains; 242 and 450 cover thirteen. No official-dev or test evaluation was performed in this round.

Fresh confirmation uses 32 MuSiQue questions per hop stratum after 352 previously reserved hash positions, plus 32 temporal-news questions at positions 232–263. A pre-inference normalized-text check found one MuSiQue repeat, `2hop__64175_90973`; the deterministic forward scan skipped it and retained 32 unique questions per hop. The manifest, skipped IDs and final positions are archived in the cost audit. All arms were predicted and frozen before the fresh block was graded. The four recent independent blocks total 384 MuSiQue and 128 temporal-news questions. Their assessment roles and baselines remain separate.

Metrics average the observed RETECO domains equally or the three MuSiQue hop strata equally; news uses its temporal stratum. Seed averages describe single-model runs, not a deployed three-model ensemble. Intervals use 10,000 paired bootstrap draws: resample seeds globally, then question-source clusters within each fixed domain/stratum, retaining query weighting for differently sized clusters. Three seed observations of the same question are never treated as independent questions. Intervals are pointwise 95% intervals; all declared contrasts and their signs are retained, without a family-wise multiplicity claim. The JSON includes seed standard deviations, conditional source-only intervals and per-domain/hop effects.

## Retrieval components: all means

| Panel | Objective | nDCG@10 | Recall@100 | Recall@1000 | Step coverage@100 |
| --- | --- | --- | --- | --- | --- |
| RETECO 450 / 13 domains | frozen | 0.242811 | 0.679516 | 0.914415 | 0.814336 |
| RETECO 450 / 13 domains | pooled | 0.269810 | 0.707428 | 0.918585 | 0.829971 |
| RETECO 450 / 13 domains | positive_guard | 0.268711 | 0.703581 | 0.922201 | 0.822767 |
| RETECO 450 / 13 domains | kl_guard | 0.268259 | 0.704908 | 0.922165 | 0.826114 |
| RETECO 242 / 13 domains | frozen | 0.201090 | 0.617989 | 0.895475 | 0.762171 |
| RETECO 242 / 13 domains | pooled | 0.235753 | 0.612596 | 0.913606 | 0.772028 |
| RETECO 242 / 13 domains | positive_guard | 0.234436 | 0.628304 | 0.907141 | 0.771498 |
| RETECO 242 / 13 domains | kl_guard | 0.234946 | 0.626237 | 0.907764 | 0.772272 |
| RETECO 191 / 8 domains | frozen | 0.214054 | 0.639273 | 0.856258 | 0.785255 |
| RETECO 191 / 8 domains | pooled | 0.230201 | 0.659968 | 0.848286 | 0.789373 |
| RETECO 191 / 8 domains | positive_guard | 0.232127 | 0.662082 | 0.854073 | 0.789019 |
| RETECO 191 / 8 domains | kl_guard | 0.233114 | 0.658302 | 0.850323 | 0.789001 |
| Fresh MuSiQue / 96 | frozen | 0.441423 | 0.776042 | 0.944444 | — |
| Fresh MuSiQue / 96 | pooled | 0.428125 | 0.754919 | 0.934896 | — |
| Fresh MuSiQue / 96 | positive_guard | 0.438900 | 0.768229 | 0.936632 | — |
| Fresh MuSiQue / 96 | kl_guard | 0.444439 | 0.777488 | 0.940104 | — |
| Fresh temporal news / 32 | frozen | 0.752470 | 0.963542 | 1.000000 | — |
| Fresh temporal news / 32 | pooled | 0.726621 | 0.968750 | 1.000000 | — |
| Fresh temporal news / 32 | positive_guard | 0.736931 | 0.968750 | 1.000000 | — |
| Fresh temporal news / 32 | kl_guard | 0.744785 | 0.968750 | 1.000000 | — |

## Registered paired effects and strong controls

| Panel | Metric | Contrast | Mean delta | Seed 431 / 432 / 433 | Joint 95% interval |
| --- | --- | --- | --- | --- | --- |
| RETECO 242 / 13 domains | ndcg10 | positive_guard_vs_pooled | -0.001317 | -0.001217, -0.002238, -0.000496 | [-0.007308, +0.004411] |
| RETECO 242 / 13 domains | ndcg10 | positive_guard_vs_kl_guard | -0.000510 | -0.001165, -0.000289, -0.000077 | [-0.004497, +0.003434] |
| RETECO 242 / 13 domains | ndcg10 | kl_guard_vs_pooled | -0.000807 | -0.000051, -0.001949, -0.000420 | [-0.005472, +0.003733] |
| RETECO 242 / 13 domains | recall100 | positive_guard_vs_pooled | +0.015708 | +0.019992, +0.014574, +0.012558 | [+0.000781, +0.034526] |
| RETECO 242 / 13 domains | recall100 | positive_guard_vs_kl_guard | +0.002066 | +0.005300, -0.000112, +0.001011 | [-0.005711, +0.010600] |
| RETECO 242 / 13 domains | recall100 | kl_guard_vs_pooled | +0.013642 | +0.014692, +0.014686, +0.011547 | [+0.000276, +0.030727] |
| RETECO 191 / 8 domains | ndcg10 | positive_guard_vs_pooled | +0.001926 | -0.001683, +0.005335, +0.002127 | [-0.005110, +0.010104] |
| RETECO 191 / 8 domains | ndcg10 | positive_guard_vs_kl_guard | -0.000987 | -0.004341, +0.003964, -0.002584 | [-0.006520, +0.006022] |
| RETECO 191 / 8 domains | ndcg10 | kl_guard_vs_pooled | +0.002914 | +0.002659, +0.001371, +0.004711 | [-0.001410, +0.008313] |
| RETECO 191 / 8 domains | recall100 | positive_guard_vs_pooled | +0.002114 | +0.003313, +0.000528, +0.002500 | [-0.006944, +0.011737] |
| RETECO 191 / 8 domains | recall100 | positive_guard_vs_kl_guard | +0.003780 | +0.003869, +0.000250, +0.007222 | [-0.003045, +0.011667] |
| RETECO 191 / 8 domains | recall100 | kl_guard_vs_pooled | -0.001667 | -0.000556, +0.000278, -0.004722 | [-0.008750, +0.004861] |
| Fresh MuSiQue / 96 | ndcg10 | positive_guard_vs_pooled | +0.010774 | +0.011542, +0.012439, +0.008342 | [+0.002132, +0.019822] |
| Fresh MuSiQue / 96 | ndcg10 | positive_guard_vs_kl_guard | -0.005539 | -0.005354, -0.003886, -0.007377 | [-0.011791, +0.000041] |
| Fresh MuSiQue / 96 | ndcg10 | kl_guard_vs_pooled | +0.016314 | +0.016897, +0.016325, +0.015720 | [+0.006881, +0.026359] |
| Fresh MuSiQue / 96 | recall100 | positive_guard_vs_pooled | +0.013310 | +0.013889, +0.017361, +0.008681 | [+0.003472, +0.026620] |
| Fresh MuSiQue / 96 | recall100 | positive_guard_vs_kl_guard | -0.009259 | -0.010417, -0.007812, -0.009549 | [-0.023148, +0.002894] |
| Fresh MuSiQue / 96 | recall100 | kl_guard_vs_pooled | +0.022569 | +0.024306, +0.025174, +0.018229 | [+0.008681, +0.038773] |
| Fresh temporal news / 32 | ndcg10 | positive_guard_vs_pooled | +0.010309 | +0.016536, +0.010439, +0.003953 | [-0.007767, +0.031873] |
| Fresh temporal news / 32 | ndcg10 | positive_guard_vs_kl_guard | -0.007855 | -0.002878, -0.013196, -0.007489 | [-0.025426, +0.007563] |
| Fresh temporal news / 32 | ndcg10 | kl_guard_vs_pooled | +0.018164 | +0.019414, +0.023635, +0.011443 | [-0.004048, +0.042678] |
| Fresh temporal news / 32 | recall100 | positive_guard_vs_pooled | +0.000000 | +0.000000, +0.000000, +0.000000 | [+0.000000, +0.000000] |
| Fresh temporal news / 32 | recall100 | positive_guard_vs_kl_guard | +0.000000 | +0.000000, +0.000000, +0.000000 | [+0.000000, +0.000000] |
| Fresh temporal news / 32 | recall100 | kl_guard_vs_pooled | +0.000000 | +0.000000, +0.000000, +0.000000 | [+0.000000, +0.000000] |

Positive protection improves 242-panel Recall@100 in every seed. On fresh MuSiQue, it improves both nDCG and Recall@100 over ordinary adaptation in all three seeds, with joint intervals above zero. KL protection also improves these MuSiQue metrics and has higher first-stage means than the positive guard. The positive-versus-KL intervals and all news outcomes are displayed directly above. Thus the observed benefit belongs to preservation rather than a demonstrated unique advantage of the aggregate-positive target. The original step-specific promotion gate remains failed and is not reopened by these comparisons.

### Every individual seed

| Panel | Objective | Seed | nDCG@10 | Recall@100 |
| --- | --- | --- | --- | --- |
| RETECO 450 / 13 domains | pooled | 431 | 0.271271 | 0.708077 |
| RETECO 450 / 13 domains | pooled | 432 | 0.270087 | 0.708093 |
| RETECO 450 / 13 domains | pooled | 433 | 0.268072 | 0.706113 |
| RETECO 450 / 13 domains | positive_guard | 431 | 0.270465 | 0.703330 |
| RETECO 450 / 13 domains | positive_guard | 432 | 0.267859 | 0.703161 |
| RETECO 450 / 13 domains | positive_guard | 433 | 0.267809 | 0.704251 |
| RETECO 450 / 13 domains | kl_guard | 431 | 0.270217 | 0.705033 |
| RETECO 450 / 13 domains | kl_guard | 432 | 0.268339 | 0.705911 |
| RETECO 450 / 13 domains | kl_guard | 433 | 0.266220 | 0.703781 |
| RETECO 242 / 13 domains | pooled | 431 | 0.237070 | 0.609451 |
| RETECO 242 / 13 domains | pooled | 432 | 0.235613 | 0.615740 |
| RETECO 242 / 13 domains | pooled | 433 | 0.234576 | 0.612597 |
| RETECO 242 / 13 domains | positive_guard | 431 | 0.235853 | 0.629443 |
| RETECO 242 / 13 domains | positive_guard | 432 | 0.233375 | 0.630313 |
| RETECO 242 / 13 domains | positive_guard | 433 | 0.234080 | 0.625155 |
| RETECO 242 / 13 domains | kl_guard | 431 | 0.237019 | 0.624143 |
| RETECO 242 / 13 domains | kl_guard | 432 | 0.233664 | 0.630425 |
| RETECO 242 / 13 domains | kl_guard | 433 | 0.234156 | 0.624143 |
| RETECO 191 / 8 domains | pooled | 431 | 0.231844 | 0.660468 |
| RETECO 191 / 8 domains | pooled | 432 | 0.228854 | 0.657718 |
| RETECO 191 / 8 domains | pooled | 433 | 0.229905 | 0.661718 |
| RETECO 191 / 8 domains | positive_guard | 431 | 0.230161 | 0.663782 |
| RETECO 191 / 8 domains | positive_guard | 432 | 0.234189 | 0.658246 |
| RETECO 191 / 8 domains | positive_guard | 433 | 0.232032 | 0.664218 |
| RETECO 191 / 8 domains | kl_guard | 431 | 0.234502 | 0.659913 |
| RETECO 191 / 8 domains | kl_guard | 432 | 0.230225 | 0.657996 |
| RETECO 191 / 8 domains | kl_guard | 433 | 0.234616 | 0.656996 |
| Fresh MuSiQue / 96 | pooled | 431 | 0.427692 | 0.754340 |
| Fresh MuSiQue / 96 | pooled | 432 | 0.429800 | 0.753472 |
| Fresh MuSiQue / 96 | pooled | 433 | 0.426884 | 0.756944 |
| Fresh MuSiQue / 96 | positive_guard | 431 | 0.439235 | 0.768229 |
| Fresh MuSiQue / 96 | positive_guard | 432 | 0.442239 | 0.770833 |
| Fresh MuSiQue / 96 | positive_guard | 433 | 0.435226 | 0.765625 |
| Fresh MuSiQue / 96 | kl_guard | 431 | 0.444589 | 0.778646 |
| Fresh MuSiQue / 96 | kl_guard | 432 | 0.446125 | 0.778646 |
| Fresh MuSiQue / 96 | kl_guard | 433 | 0.442603 | 0.775174 |
| Fresh temporal news / 32 | pooled | 431 | 0.719531 | 0.968750 |
| Fresh temporal news / 32 | pooled | 432 | 0.726603 | 0.968750 |
| Fresh temporal news / 32 | pooled | 433 | 0.733730 | 0.968750 |
| Fresh temporal news / 32 | positive_guard | 431 | 0.736067 | 0.968750 |
| Fresh temporal news / 32 | positive_guard | 432 | 0.737041 | 0.968750 |
| Fresh temporal news / 32 | positive_guard | 433 | 0.737684 | 0.968750 |
| Fresh temporal news / 32 | kl_guard | 431 | 0.738945 | 0.968750 |
| Fresh temporal news / 32 | kl_guard | 432 | 0.750237 | 0.968750 |
| Fresh temporal news / 32 | kl_guard | 433 | 0.745173 | 0.968750 |

## Final ranking: fixed-CE candidate/scoring factorial

The exact frozen paper pipeline reranks 100 candidates with the original task-tuned BGE checkpoint. Query handling is title mode with a 256-word/256-token query cap; document windows contain 250 BGE-tokenizer tokens at stride 192, pair length at most 510 tokens, maximum window-logit pooling, FP16, batch 32. Final fusion is equal-weight within-query z-normalized dense and CE scores on the chosen 100 candidates. The CE is unchanged and its shared score for each query/document is reused across all relevant arms. The current 0.40674 competition system has additional evidence/rank-agreement stages; that system is outside this factorial.

The four cells cross frozen/adapted candidate membership and frozen/adapted dense scoring. `score_only` keeps frozen candidates and changes dense scores; `candidate_only` changes membership and keeps frozen dense scoring; `joint` changes both. The two diagnostic off-diagonal cells require two query encodings at deployment; `joint` and the frozen reference require one. Each arm reranks 100 documents, with actual window counts varying with document length. The union cache is shared research execution and is never counted as one deployed arm’s budget. Candidate and scoring effects can interact, so their deltas are not additive.

| Panel | Objective | CE only | Scores only | Candidates only | Joint |
| --- | --- | --- | --- | --- | --- |
| Fresh MuSiQue / 96 | frozen | 0.507161 | 0.536720 | 0.536720 | 0.536720 |
| Fresh MuSiQue / 96 | pooled | 0.507263 | 0.520526 | 0.531494 | 0.520273 |
| Fresh MuSiQue / 96 | positive_guard | 0.515971 | 0.529738 | 0.531940 | 0.531073 |
| Fresh MuSiQue / 96 | kl_guard | 0.516762 | 0.529868 | 0.533983 | 0.530096 |
| Fresh temporal news / 32 | frozen | 0.769958 | 0.816584 | 0.816584 | 0.816584 |
| Fresh temporal news / 32 | pooled | 0.761706 | 0.812408 | 0.810099 | 0.818295 |
| Fresh temporal news / 32 | positive_guard | 0.761706 | 0.818630 | 0.809512 | 0.819654 |
| Fresh temporal news / 32 | kl_guard | 0.761706 | 0.823778 | 0.809512 | 0.822642 |

| Panel | Objective | Cell | Delta from matching frozen reference | Seed deltas | Joint 95% interval |
| --- | --- | --- | --- | --- | --- |
| Fresh MuSiQue / 96 | pooled | ce | +0.000102 | +0.001796, -0.003535, +0.002045 | [-0.018496, +0.019005] |
| Fresh MuSiQue / 96 | pooled | score_only | -0.016194 | -0.012821, -0.019144, -0.016618 | [-0.034109, +0.002332] |
| Fresh MuSiQue / 96 | pooled | candidate_only | -0.005226 | -0.005017, -0.005732, -0.004930 | [-0.014942, +0.004074] |
| Fresh MuSiQue / 96 | pooled | joint | -0.016447 | -0.016560, -0.017154, -0.015626 | [-0.033306, +0.001097] |
| Fresh MuSiQue / 96 | positive_guard | ce | +0.008810 | +0.009251, +0.012123, +0.005056 | [-0.010809, +0.029189] |
| Fresh MuSiQue / 96 | positive_guard | score_only | -0.006982 | -0.005379, -0.008521, -0.007048 | [-0.022579, +0.009228] |
| Fresh MuSiQue / 96 | positive_guard | candidate_only | -0.004781 | -0.004685, -0.003636, -0.006021 | [-0.011716, +0.001606] |
| Fresh MuSiQue / 96 | positive_guard | joint | -0.005647 | -0.002823, -0.006601, -0.007517 | [-0.021246, +0.010386] |
| Fresh MuSiQue / 96 | kl_guard | ce | +0.009600 | +0.013959, +0.009052, +0.005790 | [-0.008165, +0.028491] |
| Fresh MuSiQue / 96 | kl_guard | score_only | -0.006853 | -0.005139, -0.008525, -0.006894 | [-0.022634, +0.009648] |
| Fresh MuSiQue / 96 | kl_guard | candidate_only | -0.002737 | -0.000855, -0.002628, -0.004727 | [-0.009480, +0.003562] |
| Fresh MuSiQue / 96 | kl_guard | joint | -0.006624 | -0.005700, -0.007949, -0.006224 | [-0.021100, +0.008190] |
| Fresh temporal news / 32 | pooled | ce | -0.008252 | -0.008252, -0.008252, -0.008252 | [-0.024756, +0.000000] |
| Fresh temporal news / 32 | pooled | score_only | -0.004176 | -0.005539, -0.003959, -0.003030 | [-0.028102, +0.018356] |
| Fresh temporal news / 32 | pooled | candidate_only | -0.006485 | -0.006485, -0.006485, -0.006485 | [-0.021215, +0.001762] |
| Fresh temporal news / 32 | pooled | joint | +0.001712 | +0.002041, +0.000662, +0.002431 | [-0.017109, +0.023373] |
| Fresh temporal news / 32 | positive_guard | ce | -0.008252 | -0.008252, -0.008252, -0.008252 | [-0.024756, +0.000000] |
| Fresh temporal news / 32 | positive_guard | score_only | +0.002046 | +0.004599, -0.003060, +0.004599 | [-0.015468, +0.021360] |
| Fresh temporal news / 32 | positive_guard | candidate_only | -0.007072 | -0.007072, -0.007072, -0.007072 | [-0.021215, +0.000000] |
| Fresh temporal news / 32 | positive_guard | joint | +0.003070 | +0.003058, +0.002782, +0.003369 | [-0.013361, +0.021970] |
| Fresh temporal news / 32 | kl_guard | ce | -0.008252 | -0.008252, -0.008252, -0.008252 | [-0.024756, +0.000000] |
| Fresh temporal news / 32 | kl_guard | score_only | +0.007195 | +0.010485, +0.002975, +0.008125 | [-0.009215, +0.025343] |
| Fresh temporal news / 32 | kl_guard | candidate_only | -0.007072 | -0.007072, -0.007072, -0.007072 | [-0.021215, +0.000000] |
| Fresh temporal news / 32 | kl_guard | joint | +0.006059 | +0.004386, +0.006895, +0.006895 | [-0.009145, +0.023964] |

CE-only deltas use the frozen CE-only reference; all fusion cells use frozen equal-z fusion. The following paired comparisons use the same cell for both training objectives.

| Panel | Joint contrast | Mean delta | Seed deltas | Joint 95% interval |
| --- | --- | --- | --- | --- |
| Fresh MuSiQue / 96 | positive_guard vs pooled | +0.010800 | +0.013737, +0.010553, +0.008109 | [+0.002798, +0.018995] |
| Fresh MuSiQue / 96 | positive_guard vs kl_guard | +0.000977 | +0.002877, +0.001347, -0.001293 | [-0.002568, +0.005800] |
| Fresh temporal news / 32 | positive_guard vs pooled | +0.001358 | +0.001017, +0.002120, +0.000938 | [-0.002872, +0.005538] |
| Fresh temporal news / 32 | positive_guard vs kl_guard | -0.002989 | -0.001328, -0.004113, -0.003525 | [-0.008225, +0.000000] |

On MuSiQue, positive protection recovers 65.7% of the ordinary-adaptation fusion loss, with a paired +0.010800 gain over pooled training. Its joint score remains 0.005647 below the frozen pipeline. Its CE-only score improves by +0.008810 while fusion declines: the original standalone-versus-fused mismatch now recurs on independent data across three seeds. Temporal-news joint fusion has positive mean deltas for all three objectives, with broad joint intervals. The next method target is transferring retained evidence and improved component ordering into final fusion gains; this round does not replace the official competition reference.

![Three-seed component effects](../results/analysis/query_seed_stability_20261130.svg)

![Fixed-CE candidate/scoring factorial](../results/analysis/query_fusion_factorial_20261130.svg)

## Measured inference cost

There are zero generative model/API calls and zero generated tokens. “Input/Prompt tokens” below means actual encoder input tokens, including the query repeated across CE windows. A logical model input, a document, and a batched forward execution are different counts. All deployed joint arms encode the query once and rerank 100 documents. Exact logical counts for every seed and factorial cell are in the fusion JSON; actual uncached timing is measured for the frozen arm and representative positive-guard seed 431. Other cells are not assigned measured latency.

| Measured arm | Collection | Query inputs/q | CE docs/q | CE window inputs/q | CE forward batches/q | CE input tokens/q | CE padded tokens/q | CE scoring seconds/q | CE queries/s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| frozen | Fresh MuSiQue / 96 | 1 | 100 | 107.98 | 4.00 | 18025 | 29776 | 0.394 | 2.537 |
| frozen | Fresh temporal news / 32 | 1 | 100 | 1373.78 | 43.44 | 436084 | 446860 | 5.831 | 0.171 |
| positive_guard_s431 | Fresh MuSiQue / 96 | 1 | 100 | 106.98 | 4.00 | 17407 | 29360 | 0.388 | 2.581 |
| positive_guard_s431 | Fresh temporal news / 32 | 1 | 100 | 1335.53 | 42.25 | 423075 | 434031 | 5.683 | 0.176 |

Long news articles require many windows: 100 documents are about 1,336–1,374 model inputs on this cohort, compared with about 107–108 on MuSiQue. This explains the substantial cost difference despite the equal document budget. Query encoding adds 44.42 actual tokens per question (58.63 padded), and eight batch forwards across 128 questions. The separate frozen-only encoding pass starts a fresh process, while adapted transfer follows native encoding. Their 0.5625/0.1367-second observed batch times have different warm-up histories, so they carry no adapter-speedup interpretation.

| Measured arm, 96:32 mixture | Compute sec/q | Queries/s | RTX3090 GPU-h/1000q | RTX4060 search GPU-h/1000q | Query peak MiB | CE peak MiB |
| --- | --- | --- | --- | --- | --- | --- |
| frozen | 1.7584 | 0.5687 | 0.488272 | 0.00018546 | 701.2 | 1346.8 |
| positive_guard_s431 | 1.7128 | 0.5838 | 0.475716 | 0.00005843 | 700.9 | 1346.8 |

Compute time combines measured batched query encoding, local vector search and sequential per-question CE scoring, with model loading/preparation excluded. It is an amortized pipeline measurement, not a simultaneous online single-request benchmark. Baseline and guarded CE jobs including loading/preparation take 236.30 and 230.59 seconds for 128 questions. CUDA tensor peaks are shown above; CE reserved allocation peaks at 2,682/2,686 MiB. CUDA context is additional. Encoder/CE stages were loaded separately; the table is not a claim about simultaneous resident memory. Search runs on RTX 4060 Laptop, encoder/CE on RTX 3090. Index construction is reused and excluded from inference cost.

At actual hourly rates P3090 and P4060, the 1,000-question measured compute costs are **0.488272 × P3090 + 0.00018546 × P4060** for frozen, and **0.475716 × P3090 + 0.00005843 × P4060** for guarded seed 431. API charge is zero. No currency price is assumed. Cold-start loading/preparation, amortization policy and corpus-specific mixtures should be included when quoting a service price; the raw profiles retain those costs. The small observed time difference reflects candidate lengths and timing conditions rather than a demonstrated model acceleration.

| Seed | New fits | New training seconds | Peak training tensor MiB |
| --- | --- | --- | --- |
| 431 | 0 | 0.000 | 818.23 |
| 432 | 9 | 351.421 | 818.08 |
| 433 | 9 | 389.383 | 817.51 |

The eighteen new fits use 740.805 measured training seconds (0.205779 RTX3090 GPU-hours). Shared CE research execution uses 224.43 seconds for baseline plus 66.94 seconds for additional union documents, rather than rerunning the same document for every factorial arm. The representative uncached timing adds 219.07 seconds and is reported separately. Canonical verification scores 200 documents / 1,535 windows on two questions; encoder timing/precision checks and the full training/encoding/search metadata remain in the audit. These verification passes are research expense, not deployed calls.

## Implementation and numerical checks

All seed-source frozen vectors are bitwise equal. Re-encoding all 1,011 questions with the original BF16 batching reproduces the frozen vector bank bitwise. Encoding just the 128 external questions changes padding/batching and yields maximum coordinate error 0.00045434, mean cosine distance 4.94e-7; that pass supplies timing only. Every primary ranking retains the original locked vectors.

Server/local JSONL byte formatting differs, but the loaded IDs/texts match exactly under the same corpus loader (21,100/609 documents; sorted-content hashes in the audit). The original canonical reranking script matches the shared CE scorer on 100 documents from each collection, with maximum logit difference 5e-7 due to six-decimal TREC formatting. Uncached seed-431 timing changes FP16 packing: its maximum logit difference from the shared cache is 0.01171875, mean 0.000286. Replaying these timing logits reproduces the exact original top-ten order on **all 128 questions**. Primary results still use the locked cache.

## Probability versus actual candidate-boundary diagnostic

This exploratory post-assessment audit uses the original fixed 128-document fitting pools with whole-domain-excluded query vectors, not a new confirmation block. It checks whether increased probability for an annotated evidence step coincides with losing its actual complete-corpus top-100 support. It includes all 405 annotated questions / 944 usable steps represented in those fixed pools. Thresholds are 1e-6 for a positive log-mass change and 0.05 for the substantial-change count. No parameters or models are selected from this diagnostic.

| Objective | Seed | Steps | Lose top100 support | Gain top100 support | Mass rises but support lost | Increase ≥0.05 and support lost |
| --- | --- | --- | --- | --- | --- | --- |
| pooled | 431 | 944 | 16 | 29 | 2 | 2 |
| pooled | 432 | 944 | 16 | 30 | 2 | 2 |
| pooled | 433 | 944 | 16 | 25 | 3 | 2 |
| positive_guard | 431 | 944 | 15 | 20 | 1 | 1 |
| positive_guard | 432 | 944 | 15 | 21 | 1 | 1 |
| positive_guard | 433 | 944 | 14 | 20 | 1 | 1 |
| kl_guard | 431 | 944 | 15 | 24 | 1 | 1 |
| kl_guard | 432 | 944 | 15 | 25 | 1 | 1 |
| kl_guard | 433 | 944 | 15 | 21 | 1 | 1 |

The probability-up/top-100-loss case occurs in one of 944 protected steps per seed, versus two to three under ordinary adaptation. It is a concrete counterexample to treating a soft probability floor as a hard retrieval guarantee, but its observed frequency makes it a lower-priority explanation for this experiment. The next priority is the repeatedly observed component-to-fusion mismatch, with simple KL protection retained as a strong comparator.

## Research decision and next controlled comparison

Keep the official 0.40674 reference fixed. Carry the preservation family forward as a component improvement, with both positive and KL controls. Concentrate the next training comparison on the final dense+CE decision: ordinary query training, KL-protected query training, and a correction trained against the final fused ordering under the same complete candidate statistics. Maintain domain/source exclusions, a predetermined training budget, a fixed CE and at least three seeds. Calibration-only and unchanged-candidate controls must separate score-scale recovery from learned error correction. Freeze predictions on any new confirmation block before grading; these assessed blocks become research data for future decisions.

The previous [fusion-aware CE experiment](FUSION_AWARE_RANKING_20261125.md) trained a different reranker and stayed near its frozen reference. This follow-up hypothesis concerns query adaptation with a fixed index and fixed CE. “Fusion-aware learning” itself has prior work: [HLATR](https://arxiv.org/abs/2205.10569) combines retrieval/reranking features. Current query-side adaptation also has close precedents: [ERA, revised August 2026](https://arxiv.org/abs/2604.03403) aligns then adapts query representations without reindexing; [DEPT, August 2026](https://arxiv.org/abs/2608.17632) preserves document embeddings during unified expansion/retrieval training. These primary-source abstracts were checked on 2026-11-30. The proposed experiment is a mechanism-driven hypothesis, not an established novel method; its value will be measured against those simpler controls. The additional training comparison has not been launched in this completed round.

## Traceability and replay

| Frozen object | SHA256 |
| --- | --- |
| Query manifest | b3109112cbf9bb2e3e95d96ec51b4f0e2c47caeb0a5ee80012bd1599addf52e4 |
| Retrieval prediction rows | a7cfc0c2d9f695b75635e9371c90074f0e14d66d663bde05e21f2169bd486acc |
| Fusion prediction rows | 1f43af7ee72ae3deb67b8be30b78df9c0fd00cd47cf74cb09728a8ad7c4c6dd5 |
| CE score rows | d5d5a59d98c235acefa00e00792dc3378c60a51f5a54839a9e0d2a8303f45b18 |
| CE weights | 0227ff42dca10494dde631590b8a45fc659f1fa92e54a4aa25e87acacd24e682 |

Public artifacts: `results/analysis/query_protection_stability_20261130.json`, `query_protection_fusion_20261130.json`, `query_protection_cost_audit_20261130.json`, and `query_probability_boundary_20261130.json`. Raw corpora, private text-bearing inputs, vector banks, checkpoints and compressed prediction matrices remain under the separate local experiment directory. All older records and the failed initial empty preparation directory remain intact. The main paper snapshot is described in [the version note](PAPER_VERSION_NOTE_20261130.md); this report is a new research record rather than a revised paper score.

The complete command sequence is appended to [REPRODUCE](REPRODUCE.md). After obtaining original corpora/checkpoints and rebuilding the reserved manifests, train or reuse the three seeds, merge vector banks, freeze retrieval and CE factorial ranks, then grade. The cost and plot/report scripts reconstruct the public summaries from those artifacts. `check_claims.py` also covers the registered new headline numbers, separately from the older paper claims.

Unit clarification (2026-12-02): the previous wording called the 250/192 document window units words. The unchanged `windows_of` implementation slices BGE tokenizer token IDs. This corrects the description only; no input, score or experiment parameter changed. The separate 256-word query pre-cap remains as implemented.
