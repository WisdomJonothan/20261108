# Evidence-preserving query adaptation: complete five-way comparison

The study tests whether preserving previously attained evidence mass repairs the observed head-ranking/availability tradeoff. All original document embeddings stay fixed. Fifteen fits cover five objectives, two whole-domain-excluded native folds and full-450 transfer. They share seed 431, 131,072 trainable parameters, eight epochs, initialization, input tokens, padded tokens and update counts. The last embedding-distillation control is registered before any guard assessment and uses the same prepared fitting/evaluation manifests. [Protocol and amendment](EVIDENCE_PRESERVING_QUERY_PROTOCOL_20261130.md) · [Targeted related work](QUERY_ADAPTATION_RELATED_WORK_20261130.md)

## What the objectives test

Every arm uses the same pooled-positive base loss. KL preservation protects the original candidate-score distribution. The positive guard applies a one-sided floor to the total supplied-positive probability mass. The step guard applies the same floor separately to each evidence group and falls back to the positive guard without step annotations. The embedding control preserves the original normalized query vector using the existing cosine-logit scale. All coefficients and budgets are fixed before scoring. These are soft fitting penalties; actual corpus-wide retrieval remains the measured outcome.

The native 242 has thirteen observed domains and the historical 191 has eight. The third independent block contains 96 new MuSiQue questions at positions 320–351 per hop and 32 temporal-news questions at positions 200–231. These questions are disjoint in IDs and normalized texts from prior blocks. Every arm retrieves against the same unchanged 21,100- or 609-document corpus. Labels are excluded from fitting and checkpoint selection. All five arms and the frozen baseline are ranked before external assessment.

## Complete-corpus first-stage retrieval

| Objective | 242 nDCG | 242 R@100 | 191 nDCG | 191 R@100 | MuSiQue nDCG | MuSiQue R@100 | News nDCG | News R@100 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| frozen | 0.201090 | 0.617989 | 0.214054 | 0.639273 | 0.503884 | 0.812500 | 0.679154 | 0.984375 |
| pooled_e8 | 0.237070 | 0.609451 | 0.231844 | 0.660468 | 0.501684 | 0.780382 | 0.693945 | 0.968750 |
| kl_guard_e8 | 0.237019 | 0.624143 | 0.234502 | 0.659913 | 0.514552 | 0.797743 | 0.695110 | 0.968750 |
| positive_guard_e8 | 0.235853 | 0.629443 | 0.230161 | 0.663782 | 0.511626 | 0.791667 | 0.703810 | 0.968750 |
| step_guard_e8 | 0.234004 | 0.624315 | 0.230827 | 0.662385 | 0.513852 | 0.800347 | 0.700518 | 0.968750 |
| embedding_guard_e8 | 0.211956 | 0.621129 | 0.222548 | 0.650963 | 0.503788 | 0.812500 | 0.689255 | 0.984375 |

Complete aggregates also report the 450-question out-of-domain diagnostic panel, Recall@1,000, positive-query availability and annotated-step coverage in the top 100. Macro averages weight the observed domains or external hop strata equally. Intervals resample source clusters within those fixed groups.

## Primary step-versus-positive contrast and strong controls

| Panel | Reference objective | Step minus reference nDCG [95% CI] | Step minus reference R@100 [95% CI] |
| --- | --- | --- | --- |
| 242 | positive_guard | -0.001849 [-0.005628, +0.001372] | -0.005128 [-0.015385, +0.000000] |
| 242 | kl_guard | -0.003015 [-0.007561, +0.001042] | +0.000172 [+0.000000, +0.000515] |
| 242 | embedding_guard | +0.022047 [+0.006384, +0.039683] | +0.003186 [-0.006902, +0.013345] |
| 242 | pooled | -0.003066 [-0.010687, +0.004775] | +0.014864 [+0.000563, +0.033523] |
| 191 | positive_guard | +0.000666 [-0.000884, +0.002329] | -0.001397 [-0.007167, +0.003373] |
| 191 | kl_guard | -0.003675 [-0.008641, +0.000823] | +0.002472 [-0.002000, +0.008333] |
| 191 | embedding_guard | +0.008279 [-0.002161, +0.018592] | +0.011422 [-0.001161, +0.024732] |
| 191 | pooled | -0.001016 [-0.007404, +0.005180] | +0.001917 [-0.006972, +0.010972] |
| musique | positive_guard | +0.002227 [-0.005013, +0.009594] | +0.008681 [+0.000000, +0.019097] |
| musique | kl_guard | -0.000699 [-0.008093, +0.007239] | +0.002604 [+0.000000, +0.007812] |
| musique | embedding_guard | +0.010065 [-0.007941, +0.028243] | -0.012153 [-0.028646, +0.003472] |
| musique | pooled | +0.012169 [+0.000378, +0.024452] | +0.019965 [+0.002604, +0.039931] |
| multihop_news | positive_guard | -0.003292 [-0.017405, +0.007415] | +0.000000 [+0.000000, +0.000000] |
| multihop_news | kl_guard | +0.005408 [-0.004109, +0.021003] | +0.000000 [+0.000000, +0.000000] |
| multihop_news | embedding_guard | +0.011262 [-0.025003, +0.048854] | -0.015625 [-0.046875, +0.000000] |
| multihop_news | pooled | +0.006573 [-0.002081, +0.015304] | +0.000000 [+0.000000, +0.000000] |

## Registered advancement decision

| Condition | Met |
| --- | --- |
| 242_ndcg10_vs_frozen_nonnegative | True |
| 242_recall100_vs_frozen_nonnegative | True |
| 242_recall100_vs_positive_strictly_positive | False |
| 191_ndcg10_vs_frozen_nonnegative | True |
| 191_recall100_vs_frozen_nonnegative | True |
| 191_recall100_vs_positive_strictly_positive | False |
| musique_recall100_vs_positive_nonnegative | True |
| multihop_news_recall100_vs_positive_nonnegative | True |

The registered step-specific gate fails. All control outcomes remain part of the result. The official competition reference in this report is still 0.40674178096988606; no new system-dev score is claimed from these component diagnostics.

## Mechanism audit on fixed diagnostic pools

The separate audit uses the original 450 fixed 128-document pools with each query encoded by the model excluding its entire domain. It includes supplied positives and original hard negatives. This conditional probability diagnostic is separate from actual complete-corpus retrieval. A regression is a log-mass decrease above 1e-6, with per-query step averaging and equal-domain aggregation.

| Objective | Mean step log-mass violation | Fraction steps regressed | Fraction queries with any regression | Positive log-mass change | Query cosine distance |
| --- | --- | --- | --- | --- | --- |
| frozen | 0.000000 | 0.0000 | 0.0000 | +0.000000 | -0.000000 |
| pooled_e8 | 0.055571 | 0.3412 | 0.4715 | +0.135258 | 0.067477 |
| kl_guard_e8 | 0.044461 | 0.3198 | 0.4559 | +0.129552 | 0.054065 |
| positive_guard_e8 | 0.041198 | 0.3081 | 0.4454 | +0.124964 | 0.045337 |
| step_guard_e8 | 0.040465 | 0.3006 | 0.4332 | +0.121616 | 0.043480 |
| embedding_guard_e8 | 0.009394 | 0.2355 | 0.3335 | +0.041788 | 0.002186 |

## Complete measured cost

Each deployed retrieval query uses one model input and zero generated tokens. Training-only probability/vector references are cached before updates. The common reference query pass and the repeated reference pass for the separately added embedding control are retained in the raw summary provenance, rather than charged as recurring deployed inference. Document embedding is the unchanged setup cache.

The fifteen fits take 787.37 measured training seconds and 36,000 training query inputs. Peak training allocation is 818.2 MiB on the shared RTX 3090 with a 20% allocator cap.

| Objective | Inputs / batches per query | Tokens/query | Encode s/query | Encode queries/s | Encode peak MiB | Encode GPU h/1,000 | Search GPU h/1,000 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| frozen | 1 / 0.0633 | 244.1 | 0.00998 | 100.2 | 937.9 | 0.00277 | 0.00019 |
| pooled_e8 | 1 / 0.0633 | 244.1 | 0.00891 | 112.3 | 946.6 | 0.00247 | 0.00009 |
| kl_guard_e8 | 1 / 0.0633 | 244.1 | 0.00889 | 112.4 | 946.6 | 0.00247 | 0.00008 |
| positive_guard_e8 | 1 / 0.0633 | 244.1 | 0.00974 | 102.6 | 946.6 | 0.00271 | 0.00008 |
| step_guard_e8 | 1 / 0.0633 | 244.1 | 0.01034 | 96.7 | 946.6 | 0.00287 | 0.00008 |
| embedding_guard_e8 | 1 / 0.0633 | 244.1 | 0.01000 | 100.0 | 946.6 | 0.00278 | 0.00008 |

Encoding uses the RTX 3090 and vector search the RTX 4060 Laptop GPU, with hardware costs reported separately. These loop timings exclude model loading, process startup and file/cache setup. The profiling population is 1,011 questions, including long native queries. API monetary charges are zero. The inference monetary estimate per thousand questions is encoder GPU-hours times the 3090 hourly rate plus search GPU-hours times the 4060 rate. The machine-specific rates were not supplied, so measured GPU-hours are the reproducible cost unit. The raw audit includes padded tokens, actual batches, memory and every fitting hash.

## Artifacts and reproduction

Use `train_step_query_adapter.py --epochs 8 --objectives pooled kl_guard positive_guard step_guard embedding_guard` with the frozen prepared groups. The late control can be trained separately as in this study; merge only after query/fit manifests match and the frozen query vectors are verified bitwise identical. Run `eval_step_query_adapter.py rank` before `grade`, then `audit_query_evidence_preservation.py` on the retained experiment root. The three public JSONs have prefix `results/analysis/query_evidence_preservation` and include complete outcomes, checks, costs and diagnostic-pool metrics. Native and independent source traces, all fifteen adapters, manifests and original attempt logs remain in the local experiment directories.

