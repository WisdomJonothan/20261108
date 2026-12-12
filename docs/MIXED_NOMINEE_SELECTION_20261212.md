# Select within and between sources at fixed reading cost

The mixed slate contains two candidates found by the original retriever and two found only through the expanded retrieval route. Read exactly the same four challengers and original rank-ten incumbent as in the prior experiment. Hold every previously chosen replacement question, the set of nine retained results, and the removed document fixed to allocated mixed Yuanbao. Use no new model scores. The intervention decides only which of the same four documents takes tenth.

Cross the choice of best candidate within each source with the final choice across the two sources. Both can use the cached BGE ranking or Yuanbao logits. The four-arm cross separates misranking similar proposals within a source from miscalibration when comparing the best proposal from each source. Reproduce the original scores and admissions when Yuanbao makes both decisions. Compute oracle nomination within the four and among each reader's two source winners at this same exact edit mask. Preserve all four nominees and the winner identities.

Keep the Yuanbao winner in each source for two calibration controls. Fit the first to model whether the original-source winner is judged relevant given that exactly one winner is judged relevant. Use the difference in Yuanbao logits and log BGE rank, with an intercept. Fit the second with the same inputs plus the difference between the two source winners' margins over their own second candidate. The margin tests whether a clear source winner should be trusted over a winner from a nearly tied pair. Use one set of features and no domain-specific models. Weight informative pairs by inverse domain count and use standardized logistic regression with C=1 in both fits. A pair whose two judgments agree gives no binary nDCG difference and is excluded from fitting. This excludes pairs with two unjudged documents. Report fit sample sizes and the same-origin and cross-origin diagnostics separately.

Use the existing three native splits and prove that shared-support components do not cross into the current fitting folds. Use all 1,022 native TRAIN questions for one fit applied unchanged on the independently scored 1,384 BRIGHT questions. Both datasets had prior research exposure, and the model sees native binary query-level judgments only at fitting. No official dev, official test, external labels or step labels enter fitting. Freeze all nominations before scoring, including the seven previously flagged BRIGHT overlaps for the pre-specified sensitivity. Score per-domain macro nDCG@10, judged admissions and losses, and native step gains and losses. The primary contrast is the sibling-margin rule against the raw Yuanbao policy. Advance only with a native gain of at least +.002 and a positive shared-support lower bound, a positive effect on full and overlap-removed BRIGHT, and a positive native effect against the two-feature calibration control. Without that evidence the crossed experiment remains a diagnosis of where the choice fails.


## Measured results

Each policy replaces the same documents at position ten on **264** of 1,022 RETECO TRAIN questions and **355** of 1,384 BRIGHT questions. The other nine documents are untouched.

| Nominate within each source, then choose between sources | RETECO TRAIN nDCG@10 | Independent BRIGHT nDCG@10 |
| --- | ---: | ---: |
| Keep the original ten | .23619 | .16527 |
| BGE, then BGE | .23666 | .16661 |
| BGE, then Yuanbao | .23717 | .16685 |
| Yuanbao, then BGE | .23711 | .16607 |
| Yuanbao, then Yuanbao | .23756 | .16719 |
| Yuanbao nominees, two-feature calibration | .23755 | .16719 |
| Yuanbao nominees, calibration with within-source margin | .23756 | .16719 |

Full Yuanbao selects **26** relevant entrants on RETECO and **33** on BRIGHT. The incumbent losses of nine and ten are identical in all admission arms. When Yuanbao still produces the two finalists but BGE chooses between them, the gains over full Yuanbao are **−.00045 [−.00121, +.00018]** and **−.00112 [−.00186, −.00049]**. On BRIGHT the BGE decision admits **20** rather than **33** judged positives. Removing the seven flagged BRIGHT overlaps gives **−.00113 [−.00189, −.00050]**. Keeping Yuanbao for the final decision and using BGE for each source's nominee gives **−.00040 [−.00114, +.00022]** native and **−.00034 [−.00116, +.00046]** independent.

The margin fit changes 13 native and 17 independent entrants. Every per-query nDCG score equals the original Yuanbao counterpart. Native step gains and losses are also unchanged in aggregate, **25 gained and 7 lost**, an equal-domain increase of **0.638 percentage points** over keeping the original ten. The two-feature fit loses one native relevant admission and is identical to the original on independent BRIGHT. The native held-out fits use 67 to 75 informative pairs and the transferred model uses 105, of which 84 favor the originally retrievable finalist. The margin fit misses the registered advance criterion.

| Label-guided selection after freezing the candidates, above raw Yuanbao | RETECO TRAIN | Independent BRIGHT |
| --- | ---: | ---: |
| From Yuanbao's two source finalists | +.00020 | +.00005 |
| From all four assessed candidates | +.00304 | +.00094 |
| Queries with a beneficial change in the two finalists | 4 | 1 |
| Queries with a beneficial change in all four candidates | 14 | 12 |

The available gain with the raw finalists is **6.7%** of that in all four candidates on native and **4.8%** on independent BRIGHT. At the same cutoff and edited queries, most remaining opportunities require retaining an alternate contestant within a source. Choosing those documents perfectly would still leave a small absolute gain at rank ten. The data support widening the action to include earlier positions when the evidence is strong, with a fixed read budget and a measured cost for moving existing relevant documents down. [Matched-placement limits](CUTOFF_ADMITTED_PLACEMENT_20261212.md)

## Reproduction and cost

Preparation and fitting took **2.38 elapsed seconds** and scoring **11.72 seconds**. The aggregate processor time was **12.16 CPU seconds**. Across both panels, this is **.00586 elapsed seconds per question** or **5.86 elapsed seconds per thousand** for the replay. The comparison reuses five prompt inputs per logical policy from the [original measured score bank](CUTOFF_PROVENANCE_READER_20261212.md#completed-scoring-costs-and-independent-verification). New model calls, prompt and generation tokens, GPU memory, GPU time and paid API cost are zero. An independent pytrec_eval replay reproduced all **16,842** scores and every original per-domain edit count, including all original rank-ten Yuanbao decisions.

Run `freeze` with `--archive results/analysis`, `--native-data` and `--output`. Run `score` with the same archive and native source, the original `--bright-work`, `--predictions` and a fresh `--output`.

[Frozen nominations and fold fits](../results/analysis/mixed_nominee_selection_predictions_20261212.json.gz) · [Paired predictions and metrics](../results/analysis/mixed_nominee_selection_results_20261212.json.gz) · [Reproduction script](../scripts/eval_mixed_nominee_selection.py)
