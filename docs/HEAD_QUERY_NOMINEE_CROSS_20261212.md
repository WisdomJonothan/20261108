# Cross the choice of queries and candidates for first-place changes

The preceding trial found that positive event–time verification picked the relevant side on 196 of 235 unequal-relevance MuSiQue comparisons, while allocating first-place changes with that signal lost .03262 nDCG@10 against the previous policy. Decompose this gap experimentally with the same ten documents and two possible challengers. Reconstruct every query's preferred challenger from the archived fitted models, including queries each model chose to leave unchanged. Verify each model's original complete policy before using its unexecuted choices.

For each of broad support, entity linkage, and time linkage, cross its query-selection mask and its chosen challenger with the original policy's mask and challenger. Hold the exact number of edits in every domain, allow only ranks two and three to move to first, and keep every document in the original ten. The main comparisons fix the original query mask and change the nominee, or fix the original nominees and change the query mask. Report the interaction between the two choices, the first-rank corrections and losses, and the ideal gain from letting labels settle the query choice alone, the candidate choice alone, or both. The oracle uses qrels only after freezing and is an upper bound on these actions under the same quotas.

Also compare two ways to spend the same quota using agreement among previously measured signals. Fix each query's nominee to the original policy's preferred challenger. In a domain, transform each of the archived, temporal-linkage and entity-linkage expected swap scores into within-domain percentile ranks for those nominees, averaging ties. Select queries on their worst percentile across the three views. The equal-weight mean of the same percentiles is the matched control. The test asks whether favoring jointly supported decisions reduces harmful edits. Either approach consumes the same two additional three-call readers if deployed. This comparison reuses all scores and runs no additional model calls.

The native evaluation uses the opposite-cohort fits and the separate target-domain-exclusion fits as already registered. The independent MuSiQue and temporal-news evaluations use the unchanged pooled native fit. The primary mode is opposite-cohort fitting. Archive predictions before scoring. A candidate-only, query-only, or consensus rule merits a fresh confirmation only with a point gain of at least +.002 on one native cohort, a positive shared-support interval there, and positive movement on both native cohorts against the archived policy. Consensus also needs a positive point estimate against its matched mean-percentile control in both native cohorts. This is an allocation diagnosis on reused panels. Official dev and hidden test are outside the experiment.

## Crossed results

Values are changes in nDCG@10 relative to the archived policy under the same per-domain quotas.

| Panel | Edits per arm | Time chooses nominee only | Time chooses query only | Time chooses both | Interaction | Broad support chooses query only |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RETECO TRAIN 183 | 79 | −.00161 | +.00044 | −.00128 | −.00011 | +.00052 |
| RETECO TRAIN 242 | 115 | −.01202 | −.00273 | −.01633 | −.00158 | +.00301 |
| Independent MuSiQue 192 | 44 | −.01351 | −.02182 | −.03262 | +.00272 | −.01961 |
| Independent temporal news 42 | 20 | −.04062 | +.00191 | −.04621 | −.00750 | +.00604 |

The interaction is the joint effect minus the two isolated effects. On MuSiQue, replacing the query-selection rule while retaining the original nominees changes correct/harmful first places from **19/5 to 9/13**. The shared-support 95% interval for that effect is **[−.03412, −.00952]**. On the temporal-news questions, retaining the original queries and replacing the nominees changes **6/8 to 4/12**, with an interval of **[−.10730, −.01383]**. These crossed comparisons test the source of the loss by actually keeping each decision fixed in turn.

On RETECO 242 the nominee-only effect has interval **[−.01488, −.00951]** under fixed-domain weighting. One IOTA decision switched the promotion from rank three to rank two on that domain's only question. Omitting IOTA changes the nominee-only effect to **−.00042**. With target domains excluded from fitting, nominee-only gives **−.00222** and **−.01641** on the two native panels. Omitting IOTA in the latter gives **−.00517**. Broad support's query-only point gain on 242 has interval **[−.00430, +.01114]** and becomes **−.00312** under target-domain exclusion. No arm reaches the advancement rule.

The worst-percentile rule relative to its mean-percentile control gives **−.00174** and **−.00104** on RETECO, **+.00368** on MuSiQue and **−.00412** on temporal news. The MuSiQue point gain accompanies three fewer harmful edits at the same 44 edits, and the policy remains **.01221** below the original. Cross-reader agreement at this budget does not recover the archived performance.

## Ideal gains within the same action space

| Panel | Perfect nominees on archived edit queries | Perfect query choice with archived nominees | Perfect query and nominee choice |
| --- | ---: | ---: | ---: |
| RETECO TRAIN 183 | +.01433 | +.02690 | +.04880 |
| RETECO TRAIN 242 | +.01499 | +.02105 | +.03691 |
| Independent MuSiQue | +.01467 | +.02586 | +.03701 |
| Independent temporal news | +.03382 | +.05158 | +.07107 |

The three upper bounds are gains above the archived policy at exactly the original edit count, with at most one edit per query. In the primary fit, redistributing the same edits with fixed nominees offers more ideal gain than improving nominees alone in all four panels. This is a distinct result from the temporal-news intervention: the supplied temporal model primarily harms nomination there, even though the larger theoretical gain lies in selecting the right queries. Taken together these results favor keeping the original head policy and studying admission of newly recalled evidence at the cutoff.

The replay took **1.25 seconds** to reconstruct and freeze choices and **4.56 seconds** for native and independent scoring and intervals, or **.0088 seconds per question** across the 659-question packet. It used zero added model calls, prompt tokens, GPU time, GPU memory and API spend. If deployed, the two consensus variants consume the same additional readers, six calls and about **2,880** prompt tokens per question, **.3945 GPU seconds per query**, peak **1.83 GiB** sequentially, and **.1096 GPU-hours per thousand**. The deployment numbers come from the earlier measurements on the same questions. An independent replay verified the complete document roster, all original actions, the six component substitutions, and the exact quotas for all 12 policies. A second calculation reproduced the native bounds directly from the discount formula and exhaustively checked the allocation on domains with up to ten questions.

[Frozen rankings and utility vectors](../results/analysis/head_query_nominee_cross_predictions_20261212.json.gz) · [Per-query outcomes, intervals, oracle, and cost](../results/analysis/head_query_nominee_cross_results_20261212.json.gz)

## Reproduction

```bash
python scripts/eval_head_query_nominee_cross.py freeze \
  --source results/analysis/head_pair_consistency_predictions_20261212.json.gz \
  --gate results/analysis/head_query_gate_predictions_20261212.json.gz \
  --prior results/analysis/head_action_access_predictions_20261212.json.gz \
  --relation results/analysis/head_relation_binding_predictions_20261212.json.gz \
  --archive results/analysis --output "$WORK/cross-predictions.json.gz"
python scripts/eval_head_query_nominee_cross.py score \
  --predictions "$WORK/cross-predictions.json.gz" --archive results/analysis \
  --data-root "$RETECO_DATA" --external "$INDEPENDENT_DATA" --output "$WORK/cross-results.json.gz"
```
