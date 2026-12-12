# Preserve native retrieval ranks for newly admitted candidates

The previous RETECO comparison gave each new retrieval candidate one of slots 81–100 before reranking. Two known relevant candidates climbed to CE ranks 4 and 6, then fell to fused ranks 25 and 26. A presentation slot is bookkeeping for a candidate budget. The source retrieval rank records where the new document was found. This follow-up fixes candidate membership and CE scores to measure the effect of using the original retrieval evidence. [Observed failure](OFFICIAL_QUERY_GUIDANCE_RETRIEVAL_20261212.md#reranking-results-on-183-train-questions)

RRF combines ranks from the input retrieval lists. Prior work analyzes the behavior of rank fusion and conventional score mixing in hybrid retrieval. Here the experiment compares source-list rank and reserved candidate slot for the same document, while the candidate set and the independent CE judgment stay fixed. [Original RRF](https://doi.org/10.1145/1571941.1572114) · [Hybrid fusion analysis](https://doi.org/10.1145/3596512)

## Registered comparison

- Start with the frozen raw-question top 100 and the frozen matched-token **both-prefix** guidance search from the earlier component experiment. Preserve the raw-query first 80 and use the archived alternate tail of 20. Keep exactly 100 documents in each pool. Freeze the actual source rank for every novel tail document. Model input is the original query capped at 256 tokens and the first 250 document tokens. Rerank the deduplicated union so both candidate pools share each common document score.
- Compare equal slot-based RRF, CE-only, half-weight slot-based RRF, best rank across the two retrieval sources for all documents, native rank for all new tail documents when better than their slot, and the proposed conditional rule. The conditional rule restores the strong native vote only for newly added documents in the CE top ten. All other documents retain their original fusion inputs. Use RRF constant 60, CE top ten as the fixed support threshold, and deterministic document-ID tie breaks. Also report slot-RRF on the unchanged raw-query pool for system context.
- Treat the prior 183 topics as discovery. The 1,022 remaining eligible TRAIN topics form a separate confirmation, with all 13 domains. Exclude every held-out question in the same positive-text or shared-positive connected component, or the same topic family, as one of the 183. These questions were part of retrieval-only comparisons. The fusion rankings use three existing BGE checkpoints, each restored for its own held-out fold. Their fits exclude positive evidence labels and query texts for the corresponding fold. Two IOTA topics remain. Report leave-one-domain-out effects. [Frozen out-of-fold BGE training](NATIVE_SUPPORT_DISJOINT_CROSSFIT_PROTOCOL_20261203.md) · [Candidate and checkpoint lock](../results/analysis/source_rank_fusion_lock_20261212.json.gz)
- Primary comparison is conditional source-rank fusion against equal slot RRF on identical candidates. A competition follow-up requires at least +.005 domain-macro nDCG@10, a positive paired shared-support 95% lower bound, positive results after omitting any one domain and a higher point estimate than the four simple controls and original-pool RRF. Record true-positive admissions and departures and evidence acquired by the alternate retriever. Grade only after freezing rankings for the claimed roster. Historical dev and hidden test are reserved.
- Measure actual union cost per run separately from each 100-document logical budget. The fusion variants themselves require zero additional model inputs. The 183-topic replay may reuse exact single-window BGE scores when they match the previous frozen measurement. No paid API calls.

## Reproduction

```bash
# See the prepare CLI for paths to the frozen retrieval, discovery and fold archives.
python scripts/eval_source_rank_fusion.py prepare --help

python scripts/score_query_fusion_ce.py --inputs "$WORK/fold0-inputs.private.json.gz" \
  --data-root "$DATA_ROOT" --model "$BASE_BGE" --single-window-full-query --stream-domains \
  --trainable-snapshot "$FOLD0_BF16_SNAPSHOT" --checkpoint "$WORK/fold0-checkpoint.private.json.gz" \
  --output "$WORK/fold0-measured.private.json.gz"

# Replay equivalent score commands on fold1 and fold2 with their own immutable snapshots.
python scripts/eval_source_rank_fusion.py predict --lock "$LOCK" --work "$WORK" \
  --panels fold0 fold1 fold2 --output "$WORK/confirmation-predictions.json.gz"
python scripts/eval_source_rank_fusion.py score --data-root "$DATA_ROOT" \
  --predictions "$WORK/confirmation-predictions.json.gz" --output "$WORK/confirmation-results.json.gz"
```


## Independent BRIGHT transfer

Apply the same locked fusion methods, including the CE top-ten threshold, to all 1,384 questions across 12 BRIGHT collections. Keep the first 80 documents from the archived frozen encoder and take the first 20 novel candidates from the archived adapted query encoder, with their full source ranks. Both searches cover the same full corpus with publisher-excluded document IDs removed. Reuse canonical RETECO-tuned CE scores from the existing cached union. The reranker inputs and document inclusion are fixed across fusion methods. BRIGHT supplies no training or configuration selection for this experiment.

Report equal-collection nDCG@10 and paired shared-positive-document intervals for all arms on both the 1,384 questions and the 1,377 questions remaining after the previously locked query-overlap audit. The independent transfer gate is +.005 or more versus slot fusion with a positive paired lower bound on both populations. Report the archived logical CE budget, incremental CPU and elapsed time, and the absence of fresh model inputs. BRIGHT is an independent reasoning task with previously evaluated questions. [Frozen BRIGHT backbone](BRIGHT_FULL_PIPELINE_RESULTS_20261203.md) · [Query overlap audit](BRIGHT_QUERY_SOURCE_OVERLAP_PROTOCOL_20261202.md)

```bash
python scripts/eval_bright_source_rank_fusion.py predict --work "$BRIGHT_WORK" \
  --archive results/analysis --output "$WORK/bright-predictions.json.gz"
python scripts/eval_bright_source_rank_fusion.py score --work "$BRIGHT_WORK" \
  --archive results/analysis --predictions "$WORK/bright-predictions.json.gz" --output "$WORK/bright-results.json.gz"
```


## Completed fixed-budget comparisons

| Fusion method | RETECO discovery, 183 TRAIN questions | Independent BRIGHT, 1,384 questions |
| --- | ---: | ---: |
| Equal RRF using candidate slots | .23287 | .16297 |
| CE only | .20892 | .15035 |
| Half-weight slot RRF | .23311 | .16668 |
| Best source rank for all documents | .23880 | .16511 |
| Restore source rank for every newly added document | .23405 | .16246 |
| Restore source rank for newly added documents supported by CE | .23398 | .16255 |
| Original-pool RRF | .23094 | .16306 |

**RETECO discovery.** With a fixed pool and fixed single-window zero-shot BGE scores, conditional restoration moved nDCG@10 by **+.00110**, with shared-support 95% interval **[−.00112, +.00491]**. It admitted one of the 11 novel labeled positives and displaced zero previously top-ten positives. Restoring all novel ranks admitted two positives and displaced one. Giving every document its best source rank produced **+.00593 [−.00360, +.01547]**, mostly from **+.00500** in repositioning retained positives. The 1,022-topic out-of-fold confirmation is reported below. [Frozen discovery rankings](../results/analysis/source_rank_fusion_discovery_predictions_20261212.json.gz) · [Discovery scores](../results/analysis/source_rank_fusion_discovery_results_20261212.json.gz)

**Independent BRIGHT.** The conditional rule admitted four of 124 novel labeled positives and displaced seven previously top-ten positives. nDCG@10 changed **−.00041 [−.00112, +.00025]**, below the transfer gate. Removing seven questions identified by the preexisting overlap audit yields **−.00042 [−.00112, +.00027]**. The strongest point estimate used the half-weight slot control, **+.00371 [+.00004, +.00768]** on all questions and **+.00375 [−.00006, +.00764]** after overlap removal. Its 100 positive admissions and 76 departures included two novel positives. The positive gain mostly came from changes involving documents already available to the original retriever. Giving every document its best source rank reached **+.00214 [−.00122, +.00574]**. These independent results retain their own BRIGHT collection-macro metric. [Frozen BRIGHT ranks](../results/analysis/bright_source_rank_fusion_predictions_20261212.json.gz) · [BRIGHT metrics and cost](../results/analysis/bright_source_rank_fusion_results_20261212.json.gz)

**Costs and verification.** Each RETECO discovery arm spent one window on each of 100 documents. The original and alternate pools used **35,197** and **35,361** input tokens per question. Reusing exact logits reduced fresh work to **578** inputs, **226,534** input tokens and **166** forwards across 183 questions. This was **3.16** new inputs and **1,238** new tokens per question. Scoring took **13.82** seconds and the end-to-end replay took **107.67** seconds, or **.0755** and **.588** seconds per question respectively. Scoring-phase throughput was **13.24 questions/second**, peak memory was **1.25 GiB** allocated and **1.50 GiB** reserved on the RTX 4060, and scoring-phase device time was **.0210 GPU-hours per thousand questions**. API cost was zero. The nDCG movements sum to each contrast and every top-ten result is a subset of its locked candidate pool.

The BRIGHT replay took **9.54** seconds elapsed and **8.50** CPU seconds, or **6.89 ms/question** and **145.1 questions/second**. It used zero new model calls, prompt tokens, GPU memory or GPU time. Each alternate-pool question reused **186.41** CE window calls and **65,004** input tokens from the original scorer. The archived source pipeline has its own measured GPU bill. A separate `pytrec_eval` check reproduced **9,688** arm-question nDCG scores with maximum absolute error **2.22 × 10⁻¹⁶**. [Archived BRIGHT inference budget](BRIGHT_FULL_PIPELINE_RESULTS_20261203.md#measured-cost)

## Cross top-ten membership and ordering

Earlier movements attribute each ranked relevance change to admissions, removals or retained positions. This fixed-score replay directly intervenes on ranking output. For each challenger, construct two extra runs:

1. Use the challenger’s top-ten membership. Keep every document retained from the baseline in its original slot. Put the challenger's entrants into the newly vacated slots in their challenger order.
2. Keep the baseline’s ten documents. Sort only those documents using the challenger’s complete 100-document ranking.

Compare both with slot RRF and with the full challenger. For each query the residual interaction is full gain minus the two isolated gains. The two factor contributions divide this residual equally, so they add to the full gain. This keeps an actual policy replay separate from a bookkeeping decomposition of nDCG.

Replay the three fixed challengers from the preceding tables: half-weight slot RRF, best source rank for all documents, and conditional restoration for CE-supported novel documents. Use the 183-question discovery roster and all 1,384 BRIGHT questions, with the existing 1,377-question BRIGHT sensitivity population. The two most informative diagnostics are half-weight slot RRF on BRIGHT and best-source RRF on RETECO, identified by the earlier observed results. Treat the analysis as retrospective on them. Reconstruct their full scores before opening the judgment files. Use the same design on the full 1,022-question RETECO roster once the three already-fixed score banks finish. Preserve the published confirmation gate for the main source-rank experiment. No new model calls or tokens.

```bash
python scripts/cross_source_rank_roles.py freeze --dataset "$DATASET" \
  --source "$FROZEN_SOURCE_RANK_PREDICTIONS" --work "$SCORE_BANK_ROOT" --output "$WORK/roles-predictions.json.gz"
python scripts/cross_source_rank_roles.py score --predictions "$WORK/roles-predictions.json.gz" \
  --data-root "$JUDGMENT_ROOT" --archive results/analysis --output "$WORK/roles-results.json.gz"
```

### Matched membership and order results

All changes below are relative to slot RRF. The membership-only arm preserves exact retained positions. The order-only arm uses exactly the ten baseline documents.

| Dataset and challenger | Membership only | Order only | Full challenger | Interaction |
| --- | ---: | ---: | ---: | ---: |
| RETECO TRAIN 183, half-weight slots | −.00566 | +.00576 | +.00023 | +.00013 |
| RETECO TRAIN 183, best source rank | +.00041 | +.00576 | +.00593 | −.00024 |
| RETECO TRAIN 183, conditional source rank | +.00148 | .00000 | +.00110 | −.00038 |
| BRIGHT 1,384, half-weight slots | +.00210 | +.00153 | +.00371 | +.00009 |
| BRIGHT 1,384, best source rank | −.00030 | +.00230 | +.00214 | +.00014 |
| BRIGHT 1,384, conditional source rank | −.00038 | .00000 | −.00041 | −.00003 |

On RETECO the half-weight challenger alone was almost flat. Its order-only and membership-only effects nearly cancel, with shared-support 95% intervals **[−.00077, +.01305]** and **[−.01546, +.00324]**, respectively. Best-source ranking gave an order-only effect of **+.00576 [−.00070, +.01301]**. On BRIGHT its order-only effect was **+.00230 [+.00013, +.00466]**, compared with **−.00030 [−.00250, +.00203]** for immediate membership replacement. Excluding the seven overlap-audit queries left the order-only change at **+.00227 [+.00005, +.00475]**. These comparisons give the same direction for best-source ordering across both benchmarks. They show a distinct cause for the different full results of half-weight fusion across the two populations. The BRIGHT half-weight run had positive point estimates for both components.

The conditional rule changes only votes for documents outside the baseline top ten on these two cohorts, so its order-only effect is exactly zero. It can change rankings only by introducing or removing documents and by the remaining displacement interaction. This verifies the intended scope of the rule on the observed data.

A separate replay verified unchanged membership in every order-only run, exact retained positions in each membership-only run, and exact reproduction of every earlier full gain. The full baseline and each component used the same score bank and no additional model calls. Prediction CPU wall time was **0.418 seconds** for native discovery, or **2.28 ms per question**, and **6.10 seconds** for BRIGHT, or **4.41 ms per question**. Incremental model inputs, prompt tokens, GPU time and API cost were all zero. [RETECO frozen crossing](../results/analysis/reteco_source_rank_roles_discovery_predictions_20261212.json.gz) · [RETECO role scores](../results/analysis/reteco_source_rank_roles_discovery_results_20261212.json.gz) · [BRIGHT frozen crossing](../results/analysis/bright_source_rank_roles_predictions_20261212.json.gz) · [BRIGHT role scores](../results/analysis/bright_source_rank_roles_results_20261212.json.gz)

For the 1,022-question confirmation, the registered protocol designates best-source **order only** as the primary contrast for this separate ranking-role follow-up. Freeze every crossing on the complete roster, then compare it with slot RRF and the full best-source challenger. Advance the order-only rule to a locked competition-system comparison if it gains at least +.005 against slot RRF, the shared-support lower bound is positive, the effect remains positive when omitting any collection, and its point estimate stays within .001 of the full best-source challenger or exceeds it. This choice uses the retrospective role results above. The earlier primary comparison for conditional source rank is unchanged.

### Rank-one replay

The following retrospective policy test uses the rank-one concentration from the influence audit. Freeze four variants of the same ten documents: use the complete best-source reranking order, swap its first document with the baseline first document while leaving eight positions fixed, insert its first document and shift only the documents that preceded it, or keep the baseline first document while applying the adjusted ordering to the other nine. Compare each against the original order and compare the single exchange with the complete reorder. Report corrected and displaced judged positives at rank one and paired macro results on the same native discovery and independent BRIGHT rosters. No new scoring. The fixed-membership primary comparison on the already-running 1,022-query confirmation remains the full best-source order within the ten.

**Influence and cutoff audit.** The best-source fixed-membership gain stays positive after dropping any one query, shared-positive component or domain in each benchmark. The lowest leave-one-component point estimates are **+.00388** for RETECO discovery and **+.00177** for BRIGHT. The lowest leave-one-domain estimates are **+.00410** and **+.00163**. Re-expressing nDCG as a weighted sum of cumulative relevance at each cutoff gives a rank-one contribution of **+.00528** out of **+.00576** on RETECO and **+.00119** out of **+.00230** on BRIGHT. The ratios are **92%** and **52%**. RETECO has 19 query gains and 15 losses. BRIGHT has 96 gains and 112 losses. The positive BRIGHT macro therefore reflects the size and domain weighting of changes. The audit uses the existing ranked documents and no inference. [RETECO influence and cutoffs](../results/analysis/reteco_source_rank_influence_discovery_20261212.json.gz) · [Independent BRIGHT influence and cutoffs](../results/analysis/bright_source_rank_influence_20261212.json.gz)

| Fixed-membership action | RETECO discovery, 183 | Independent BRIGHT, 1,384 |
| --- | ---: | ---: |
| Only swap first place | +.00577 | +.00179 |
| Insert the new first document | +.00577 | +.00167 |
| Preserve first place, reorder the other nine | +.00079 | +.00104 |
| Reorder all ten | +.00576 | +.00230 |

The one-swap action changes the first document on **20** RETECO topics and **192** BRIGHT topics. It corrects rank one on **7** and **17** queries and displaces a judged positive from rank one on **2** and **10** queries, respectively. Its paired shared-support 95% intervals are **[−.00017, +.01272]** on RETECO and **[−.00009, +.00391]** on BRIGHT. Relative to the full reorder the respective changes are **+.000004** and **−.00051**. This makes the single-swap operation a low-edit diagnostic while the full reorder remains the frozen confirmation comparison. All rankings use the same ten documents and cost zero extra prompts, tokens or GPU time. [Native predictions](../results/analysis/reteco_source_top_position_discovery_predictions_20261212.json.gz) · [Native rank-one scores](../results/analysis/reteco_source_top_position_discovery_results_20261212.json.gz) · [Independent predictions](../results/analysis/bright_source_top_position_predictions_20261212.json.gz) · [Independent rank-one scores](../results/analysis/bright_source_top_position_results_20261212.json.gz)

The first confirmation fold completed all **350** questions with **40,314** single-window inputs and **15,035,046** input tokens. Its held-out checkpoint state, question order, input fingerprint and output row hash are verified before any fold labels are opened. Actual scoring time was **608.58 seconds** and end-to-end wall time was **936.49 seconds** on the RTX 4060, with **1.42 GiB** allocated and **2.33 GiB** reserved at peak. This is **1.74 scoring seconds per question**, **0.575 questions per scoring second** and **0.483 scoring-phase GPU hours per thousand questions**. The other two folds continue in the original queue.


The maintained submission uses a different four-list start and a separate verified swap criterion. Its archived 95 exchanges on 519 official dev queries improve the official domain-equal metric by +.00274 and change the equal-query sensitivity metric by −.00311. History contributes .00394 of the .00585 gap between weightings. The 186 archived TRAIN holdout topics are close to flat under both weightings. These differences motivate checking per-domain effects and leaving out one domain at a time for the independent source-rank confirmation. [Archived submission head-exchange audit](MAINTAINED_HEAD_EXCHANGE_IMPACT_20261212.md)

The confirmation packet will also report the fixed best-source ordering gain with equal weight per question and the paired difference from the official equal-domain gain. These two diagnostics hold the query sets and predictions fixed. The registered decision continues to use the official equal-domain metric.


## Confirmatory results on 1,022 official TRAIN questions

All three out-of-fold score banks were complete and matched the locked query orders, input fingerprints and checkpoint states. The rankings were committed before scoring. The 183-topic discovery comparison and independent BRIGHT transfer retain their own reports.

| Policy | nDCG@10 | Change from equal slot RRF | Shared-support 95% interval |
| --- | ---: | ---: | ---: |
| Equal slot RRF | .23002 | — | — |
| Conditional source rank on CE-supported newcomers | .23026 | +.00024 | [−.00094, +.00181] |
| Best source rank, fixed original ten | .23619 | +.00616 | [−.00076, +.01576] |
| Best source rank, unrestricted within the 100 | .23905 | +.00903 | [−.00193, +.02174] |

The earlier 183-topic estimate for best-source ordering was +.00576. In confirmation its direction stays positive after deleting each domain, with a minimum of +.00213 without Workplace. Giving each question the same weight yields +.00384 [+.00095, +.00693] in the secondary paired sensitivity. The fixed-ten rule misses its preregistered gate because the official domain-macro interval includes zero and its point estimate is .00287 below the full best-source policy. Conditional restoration also misses its separate gate. Full best-source fusion was a comparison arm and its interval includes zero. No competition-policy choice is made from these outcomes.

Holding original positions fixed while taking best-source membership contributes **+.00239**. Holding membership fixed while using best-source order contributes **+.00616**. The interaction contributes **+.00047**, giving the full +.00903. All values use identical model inputs. [Frozen main rankings](../results/analysis/source_rank_fusion_confirmation_predictions_20261212.json.gz) · [Main comparisons](../results/analysis/source_rank_fusion_confirmation_results_20261212.json.gz) · [Frozen crossed rankings](../results/analysis/reteco_source_rank_roles_confirmation_predictions_20261212.json.gz) · [Crossed scores and sensitivities](../results/analysis/reteco_source_rank_roles_confirmation_results_20261212.json.gz)

On the RTX 4060, three folds together used **117,740** model inputs, **43,529,925** input tokens and **4,088** batches. The average was **115.21** distinct union inputs and **42,593** tokens per query. Each logical arm used 100 inputs. Scoring took **1,780.55** seconds, or **1.74** seconds/query and **0.574** queries/second. End-to-end wall time summed to **2,782.54** seconds, or **2.72** seconds/query. Peak allocation was **1.42 GiB** and peak reservation was **2.33 GiB**. Scoring cost was **0.484 GPU-hours per thousand queries**. Fusion variants add zero model calls, tokens or paid API charges.

## Protect incumbents with a CE veto

Begin with the fixed-ten best-source order in each existing 100-document pool. The unrestricted best-source top ten nominates entrants and identifies departed documents. Allocate entrants in challenger order to the vacated slots in baseline order. This is the all-admissions comparison. It preserves the exact positions of common documents. The veto preserves an incumbent when it is in the CE top ten and the paired entrant lacks strictly better CE rank. CE absence is sufficient to remove the protection from the incumbent. The rule requires no labels, tuned weights or additional model inputs.

To isolate the veto from the reduction in edit count, compare with admitting the first equally many proposals under the original challenger order, with identical document pools and edit counts for every query. Keep the full best-source rankings and the no-admission fixed-ten order as reference policies. Report domain-macro nDCG@10, paired shared-support intervals and the numbers of judged positives added and lost. The primary comparison is against the matched-count control. Use the previously evaluated 1,022 RETECO TRAIN confirmation questions and the separate 1,384-question BRIGHT archive, with the 1,377-question overlap-removed sensitivity. This is a new policy replay on previously used cohorts. Freeze its rankings before joining labels and report the estimates as research diagnostics.

### Matched-budget results and ideal limits

| Cohort | Equal-count swaps per policy | CE veto nDCG@10 | Matched control nDCG@10 | CE veto minus matched control, shared-support 95% interval |
| --- | ---: | ---: | ---: | ---: |
| RETECO TRAIN 1,022 | 1,155 | .23823 | .23812 | +.00010 [−.00135, +.00160] |
| Independent BRIGHT 1,384 | 1,620 | .16531 | .16568 | −.00037 [−.00104, +.00016] |
| BRIGHT, seven overlaps removed | 1,614 | .16570 | .16608 | −.00037 [−.00104, +.00017] |

Against the fixed-ten baseline, taking every proposal and applying the veto respectively gives **+.00203** and **+.00204** on RETECO, and **−.00031** and **+.00004** on BRIGHT. The veto preserves some prior positives and also blocks useful admissions. RETECO has **56** strictly useful and **59** harmful swaps among 1,460 fixed proposals. The veto rejects **8** useful and **10** harmful proposals. BRIGHT has **49** useful and **66** harmful swaps among 1,972 proposals. It vetoes **7** useful and **16** harmful proposals.

With labels, choosing exactly the beneficial pair swaps from these independent vacated slots would improve the order-only baseline by **+.00870** on RETECO and **+.00498** on BRIGHT. The bound permits any number of beneficial swaps among the fixed proposals and does not charge an edit quota. It measures the entire remaining opportunity from this proposal list, before errors in the veto. The original 100-document scorer ran unchanged across the replay. There is no consistent advantage over matched selection at the evaluated budget. These results favor developing a proposal source with a larger evidence opportunity before spending more on these fixed veto decisions.

The native freeze and score took **.71** and **2.30** wall seconds. BRIGHT took **.85** and **10.48** seconds. Added model calls, input tokens, GPU time and API cost were zero. An independent check verified the equal swap counts on every query and exhaustively enumerated valid subsets in a small example to verify the additive oracle. Rerunning the ranking comparison with the oracle audit retained all earlier estimates. [Native frozen rankings](../results/analysis/reteco_incumbent_ce_veto_predictions_20261212.json.gz) · [Native results](../results/analysis/reteco_incumbent_ce_veto_results_20261212.json.gz) · [BRIGHT frozen rankings](../results/analysis/bright_incumbent_ce_veto_predictions_20261212.json.gz) · [BRIGHT results](../results/analysis/bright_incumbent_ce_veto_results_20261212.json.gz)

```bash
python scripts/replay_incumbent_ce_veto.py freeze --source "$SOURCE_RANK_PREDICTIONS" \
  --cross "$MEMBERSHIP_ORDER_PREDICTIONS" --output "$WORK/veto-predictions.json.gz"
python scripts/replay_incumbent_ce_veto.py score --archive results/analysis --data-root "$JUDGMENT_ROOT" \
  --predictions "$WORK/veto-predictions.json.gz" --output "$WORK/veto-results.json.gz"
```

## Four nominations for the tenth slot

The preceding veto replay held the proposal list fixed. This follow-up holds each 100-document pool, archived CE scores, and the first nine positions fixed. Every policy nominates exactly four distinct documents outside the same starting ten. The starting ten is the slot-RRF membership in best-source order. The primary contrast compares the four best fused outsiders with a directional list that keeps the top two fused outsiders and then takes one outsider favored most by CE and one favored most by retrieval, measured by the signed difference between their reciprocal-rank votes. Further controls nominate four by CE rank, four by best retrieval rank, or alternate between CE and retrieval. Nomination neither reads a new document nor uses judgments.

The primary endpoint is the paired difference in the ideal nDCG@10 increment from replacing only rank ten with at most one of the four nominees. Also report the ideal increment if any of the 90 outsiders were available, the number of questions with a useful nominee, and a decision replay that swaps in the highest-CE nominee only if its CE rank beats the incumbent. CE-only nomination necessarily includes the top-CE outsider, so its decision replay serves as a reference for the existing score. The oracle measures opportunity under the proposal budget. Evaluate this retrospective on the 1,022 official TRAIN questions with out-of-fold CE scores and on the 1,384 independently scored BRIGHT questions, with a 1,377-question overlap-excluded sensitivity. Freeze both slates before recomputing any scores. No official dev or test questions enter this experiment.

### Four-nomination results

| Nomination policy | RETECO TRAIN ideal gain | Useful TRAIN questions | BRIGHT ideal gain | Useful BRIGHT questions |
| --- | ---: | ---: | ---: | ---: |
| Best fused outsiders | +.01627 | 145 | +.01080 | 113 |
| CE rank | +.01511 | 147 | +.01295 | 149 |
| Best retrieval rank | +.01633 | 159 | +.00678 | 81 |
| Alternate CE and retrieval | +.01827 | 175 | +.01163 | 132 |
| Two fused, one favored by each scorer | +.01684 | 152 | +.01102 | 123 |
| Any of the 90 eligible outsiders | +.07308 | — | +.05386 | — |

The primary oracle contrast over the fused slate is **+.00057** [−.00174, +.00298] on RETECO and **+.00022** [−.00178, +.00212] on BRIGHT, with intervals resampling shared-positive components. The BRIGHT overlap-excluded point is **+.00028** [−.00164, +.00222]. Alternating has the highest TRAIN oracle and CE rank has the highest BRIGHT oracle. Each captures about a quarter of the available rank-ten gain. Using the CE score itself to choose the swap, directional nomination yields **+.00058** and **+.00084** versus leaving rank ten alone. Both CE-only and alternating yield **+.00102** on RETECO and **+.00141** on BRIGHT because both always include the best-CE outsider. The directional rule gives little additional opportunity over fused nomination. The gap to the 90-document oracle makes candidate nomination a measurable bottleneck even before the decision about accepting a swap.

Freezing and scoring consumed **2.39 + 1.97** wall seconds on RETECO and **6.61 + 9.64** on BRIGHT. All comparisons reuse existing score banks. Incremental model calls, prompt tokens, GPU time and paid API calls are zero. The archive contains each four-document slate, rank-ten decision and per-query metric. A second pass checked both prediction hashes, the fixed pool and candidate budget on every query, and the row-level oracle bounds. [TRAIN frozen slates](../results/analysis/reteco_directional_nomination_predictions_20261212.json.gz) · [TRAIN scores](../results/analysis/reteco_directional_nomination_results_20261212.json.gz) · [BRIGHT frozen slates](../results/analysis/bright_directional_nomination_predictions_20261212.json.gz) · [BRIGHT scores](../results/analysis/bright_directional_nomination_results_20261212.json.gz)

## Choose which incumbent a novel candidate displaces

To test whether much of the recovered evidence is lost because of the document taken out, hold the starting ten, 100-document pools, CE outputs, and edit counts fixed. The starting ten has the slot-RRF membership in best-source order. An entrant must be present only in the guidance or adapted pool, and outside that ten. Fit a domain-balanced logistic model to binary judgments on the 183 discovery topics using two log rank features: CE rank and the best actual source rank. Use every document in each fixed hundred, with L2 regularization C=1. Train this low-capacity model once on the zero-shot discovery score bank, then apply the same coefficients to the 1,022 component-disjoint official TRAIN questions with out-of-fold CE scores and to independent BRIGHT. This is a new decision rule on previously evaluated rankings.

For each query with a novel candidate, pick the one with the largest fitted probability. For each possible slot 8, 9 or 10, estimate its gain as the rank discount times the difference between the entrant's and incumbent's probabilities. Take at most one action and only when the best estimated gain is positive. In the primary matched control, use the same entrant on exactly the same questions and choose which incumbent leaves by maximizing the discounted difference in raw best-source RRF votes. Further controls put that entrant in slot ten or use RRF for both the entrant and the victim. All arms use exactly one exchange per edited query. This isolates the cost of choosing an incumbent and separates it from the eligibility decision. Report domain-macro nDCG, paired shared-support intervals, judged relevant documents added and lost, and three label-aware upper bounds: any eligible entrant on all queries, any eligible entrant on the edited queries, and the fixed nominated entrant on the edited queries. Score the seven-overlap-removed BRIGHT subset separately. Freeze the full predictions before joining evaluation labels. Advance the fitted rule only if it improves over both the primary control and the unchanged top ten in both datasets, with a positive paired 95% lower bound against the primary control on RETECO. New CE calls, input tokens, and GPU time are zero.

### Matched displacement results

| Cohort | Edited queries, all arms | Unchanged | Calibrated | Same entrant, RRF selects slot | Same entrant, slot ten | RRF selects entrant and slot |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RETECO TRAIN 1,022 | 264 | .23619 | .23659 | .23629 | .23630 | .23604 |
| Independent BRIGHT 1,384 | 355 | .16527 | .16458 | .16502 | .16502 | .16502 |

The primary effect of calibration with the entrant and edit count held fixed is **+.00030** [−.00081, +.00197] on RETECO and **−.00044** [−.00099, −.00002] on BRIGHT, with shared-support paired intervals. Removing seven flagged BRIGHT questions gives **−.00044** [−.00098, −.00001]. On RETECO, the calibrated and same-entrant RRF arms both add 7 judged positives and remove 10, with small discounted differences from slot selection. On BRIGHT, the calibrated arm removes **14** judged positives versus **9** for the same-entrant RRF arm. Both again add the same number, **5**. The fitted policy misses the registered progression criterion.

| Ideal gain over the unchanged ten | RETECO TRAIN | Independent BRIGHT |
| --- | ---: | ---: |
| Any eligible new document on every query | +.01234 | +.00719 |
| Any eligible new document on the edited queries | +.00351 | +.00228 |
| The selected entrant on those edited queries | +.00116 | +.00036 |

The first row still permits only one edit into slots eight through ten. The drop to the second row measures the loss from the edit trigger. The drop to the last row measures opportunity lost by choosing the entrant before judging its relevance. With the edited queries and entrant fixed, the remaining opportunity for selecting a victim is small. More ambitious gains require a change to candidate or evidence quality, or to the set of ranks open to intervention.

The two-feature fit used 18,300 documents with **355** judged positives from the 183 discovery topics. Loading the RETECO scores and fitting took **6.21 seconds**. Policy evaluation after loading scores took **.193 seconds** for RETECO and **.242 seconds** for BRIGHT, about **.189 ms** and **.175 ms per query**. Score evaluation took **1.80** and **9.77 seconds** respectively. The replay added zero CE calls, prompt tokens, GPU time or API charges. A separate verification reconstructed the paired macro differences from the per-query scores and checked every edit count, slot, and oracle inequality. [RETECO frozen edits](../results/analysis/reteco_displacement_predictions_20261212.json.gz) · [RETECO scoring](../results/analysis/reteco_displacement_results_20261212.json.gz) · [BRIGHT frozen edits](../results/analysis/bright_displacement_predictions_20261212.json.gz) · [BRIGHT scoring](../results/analysis/bright_displacement_results_20261212.json.gz)

```bash
python scripts/eval_novel_displacement.py freeze --discovery "$NATIVE_DISCOVERY" --heldout "$NATIVE_HELDOUT"   --work "$SOURCE_RANK_WORK" --data-root "$NATIVE_DATA" --bright-source "$BRIGHT_SOURCE"   --bright-work "$BRIGHT_WORK" --output "$WORK"
python scripts/eval_novel_displacement.py score --predictions "$FROZEN_EDITS"   --data-root "$JUDGMENT_ROOT" --archive results/analysis --output "$WORK/displacement-scores.json.gz"
```
