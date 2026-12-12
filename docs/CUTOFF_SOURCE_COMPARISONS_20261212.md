# Read same-source and cross-source candidate pairs

Retain the 264 edited questions in the 1,022-query RETECO TRAIN replay and the 355 in the 1,384-query independent BRIGHT replay. Each scored question keeps both original-source candidates, both new-source candidates and the initial decision to replace the original tenth document. Use the four identical excerpts from the prior pointwise reading experiment. For each of the four candidates once, use the frozen Yuanbao 0.6B checkpoint to judge if its evidence is better than a comparison passage. Keep the full query and the existing excerpt inputs. No labels or original rank positions enter the prompts.

Use two four-call arms. In the same-source arm, arrange the two candidates from each retrieval source into a pair and judge both directions. In the cross-source arm, match the archived pointwise winners to each other and the two runners-up to each other, again judging both directions. Each document occupies the target position and the comparison position once in each arm. Use the same instruction and role ordering, model, BF16 precision and length-bucket schedule. Measure the exact input lengths and synchronized batch times separately. Both arms preserve the same text volume with possible small tokenization differences across boundaries.

For each source select the challenger with the higher new yes–no logit, using the archived pointwise score and then BGE rank for ties. For the final cross-source choice use only the archived pointwise order. This isolates the effect of which document survives from a source. Within-source pair accuracy on the edited questions and full-roster domain-macro nDCG@10 are assessed separately. Keep the raw pointwise policy at tenth and the no-edit ten as references. Report relevant admissions, uniquely gained and lost native steps, timed cost and the independent overlap-excluded sensitivity. Use the complete roster in the metric denominator.

The primary contrast is the same-source arm against the cross-source arm. Advance if it has a positive shared-support lower bound on native, improves raw pointwise by at least +.002 on native, and improves both comparison policies on independent BRIGHT, including the pre-specified overlap-excluded set. Both evaluation rosters have prior exposure. This test fits no parameters and never uses official dev or test. A positive result needs a subsequent component-disjoint verification. A stable insertion to earlier ranks is a separate intervention because it changes the positions of retained results. [Previously measured placement](CUTOFF_ADMITTED_PLACEMENT_20261212.md) · [Previously measured calibration](MIXED_NOMINEE_SELECTION_20261212.md)


## Results

| Selection of the document entering tenth | RETECO TRAIN, 1,022 questions | Independent BRIGHT, 1,384 questions |
| --- | ---: | ---: |
| Original ten | .23619 | .16527 |
| Archived pointwise comparison | .23756 | .16719 |
| Same-source paired reading | .23573 | .16547 |
| Cross-source paired reading | .23755 | .16715 |

Against cross-source paired reading, same-source changes nDCG@10 by **−.00182 [−.00334, −.00060]** on RETECO TRAIN and **−.00168 [−.00261, −.00080]** on BRIGHT. The independent overlap-excluded difference is **−.00169 [−.00266, −.00082]**. Relative to pointwise, same-source changes **−.00184** native and **−.00172** independent, while cross-source changes **−.00002** and **−.00004**. The registered gate fails.

At exactly 264 and 355 edits, same-source admits **7 vs 26** relevant documents on RETECO TRAIN and **11 vs 33** on BRIGHT compared with pointwise. All three active policies remove nine and ten relevant incumbents on the two panels, respectively. On native step judgments, same-source adds **10** steps and loses **7**. The pointwise rule adds **25** and loses **7**. Cross-source adds **24** and loses **7**. With one relevant document within a source pair, pointwise identifies it for **29/40** native and **34/45** independent pairs. Same-source yields **9/40** and **12/45**. Cross-source yields **27/40** and **33/45**.

## Direction of the paired judgments

The same-source prompt marks one passage Target and the following passage Comparison. A post-freeze label-free audit compares the scores for the two directions of each same-source pair. Among strictly non-tied comparisons for both score banks, the pair context reverses the original order in **299/495 (60.4%)** RETECO cases and **435/674 (64.5%)** BRIGHT cases. Correlation between the directed logit difference and the pointwise difference is **−.241** and **−.296**. In pooled observations the same-source score is also more correlated with the comparison passage's separate pointwise score (**.793**, **.841**) than with the target's (**.741**, **.786**). These observations motivate a position intervention. Preserve the passage identities and Target and Comparison labels, and move the Target after the Comparison. That intervention will isolate the effect of location even though the current paired scores also reflect conditioning on a different document. [Paired score direction and hashes](../results/analysis/cutoff_source_comparison_direction_20261212.json.gz)

## Inference costs and verification

Each arm has four calls per edited question. The exact input token count matches between arms in both panels. Time is the sum of synchronized batch intervals, including padding and host preparation inside the batch.

| Panel and arm | Calls | Prompt tokens | Batches | Scoring seconds per edited query | Edited queries per scoring second | Peak allocated GiB | Device hours per 1,000 edited queries |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RETECO same-source | 1,056 | 945,022 | 178 | .351 | 2.850 | 2.51 | .097 |
| RETECO cross-source | 1,056 | 945,022 | 177 | .362 | 2.765 | 3.82 | .100 |
| BRIGHT same-source | 1,420 | 985,528 | 187 | .301 | 3.327 | 4.39 | .083 |
| BRIGHT cross-source | 1,420 | 985,528 | 188 | .300 | 3.335 | 4.42 | .083 |

Average prompt volume per arm is **3,580 tokens** per edited RETECO question and **2,776** per edited BRIGHT question. Across both arms there are **4,952** fresh model inputs and **3,861,100** tokens. The RTX 4060 Laptop uses **401.22** scoring seconds, peak **4.42 GiB** allocated and **6.02 GiB** reserved. The full measurement process takes **428.59 seconds**. Eight inputs longer than 4,096 tokens, with a maximum of 4,710, run as singletons with the original full query. Generation and paid API costs are zero. To estimate currency cost multiply the measured hours by the equipment hourly price. These rates are incremental over the already available pointwise system and use the edited subset as the denominator.

An independent pytrec_eval run reproduces **9,624** score values, confirms the exact edit masks, and checks the frozen input and token totals.

[Input lock](../results/analysis/cutoff_source_comparison_lock_20261212.json.gz) · [Measured GPU outputs](../results/analysis/cutoff_source_comparison_measurement_20261212.json.gz) · [Frozen predictions](../results/analysis/cutoff_source_comparison_predictions_20261212.json.gz) · [Paired results and stage ledger](../results/analysis/cutoff_source_comparison_results_20261212.json.gz) · [Input and measurement script](../scripts/measure_cutoff_source_comparisons.py) · [Evaluation script](../scripts/eval_cutoff_source_comparisons.py)
