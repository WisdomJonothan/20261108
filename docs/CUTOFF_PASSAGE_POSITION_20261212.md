# Isolate passage position in paired evidence judgments

On the complete verified evidence-pair roster, exchange the positions of the Target and Comparison paragraphs while preserving the role labels, instruction, exact passages, full query, and original assignment of documents to the two roles. Apply the same operation to the two source-pairing arms. The active edit masks retain the original 264 RETECO TRAIN questions and 355 independent BRIGHT questions. Include 1,022 native and 1,384 independent topics in the respective domain-macro denominators. No official dev or test topics enter the comparison. Rebuild and verify every target-first token sequence against its original hash before any new scoring.

Freeze the four cells of the two-by-two design using new target-last logits and shape-matched target-first logits. Keep the original batch members in the same order. Moving the passages changes 2,342 individual token counts, by at most two tokens, because token boundaries differ. In the 160 of 730 batches that need a longer pad shape after the move, re-score the original target-first tokens at the same padded length as target-last. In other batches, pad both layouts to the original length and reuse the archived target-first scores. Keep the pinned BF16 checkpoint, tokenizer, candidate pool, and edit budget. Report the 1,165 extra control reads separately. The scores are yes-minus-no logit margins, and each source's higher-scored candidate survives. Use the unchanged archived pointwise order to choose between the two source finalists. Include two layout-averaged policies that take the mean logit difference across the two positions before selecting each source's nominee. Each positional policy uses four calls per edited query, and each layout-averaged policy uses eight. Compare the latter only with equally averaged controls when the desired contrast is pairing policy at matched inference budget.

The main intervention compares moving Target to the final block against the frozen target-first same-source policy. State how many of the directed comparisons flip when only the position changes, and how many agree with the original pointwise order in either layout. Keep dual-non-tie and one-layout-tie counts. For each pair whose judgments differ, report the accuracy in each layout. Report the full-roster domain-macro nDCG@10, the native net gained and lost annotated steps, and the independent overlap-excluded sensitivity. The source-by-position interaction measures how changing placement affects the two prior pairing policies. Compare the prediction changes by query with shared-support intervals. The primary mechanism result uses the existing rosters and the precommitted position intervention. Promote a new reader only if it improves over the archived pointwise policy by at least +.002 on RETECO TRAIN with a positive paired lower bound and a positive independent BRIGHT effect on both overlap settings. Score each policy against the original unedited ten as a reference. No fitting or hyperparameter search.

The same-source raw comparison from the previous experiment remains frozen throughout. Measuring new positions, rather than interpreting pooled score correlations, provides the controlled intervention needed to test which span position contributes to the observed reversals. [Previous controlled source-pair experiment](CUTOFF_SOURCE_COMPARISONS_20261212.md)


## Matched-position results

| Candidate selection | RETECO TRAIN nDCG@10 | Independent BRIGHT nDCG@10 |
| --- | ---: | ---: |
| No edit | .23619 | .16527 |
| Original pointwise | .23756 | .16719 |
| Same-source, Target first, matched batch | .23574 | .16547 |
| Same-source, Target last, matched batch | .23775 | .16716 |
| Same-source, average the two layouts | .23773 | .16704 |
| Cross-source, Target first, matched batch | .23755 | .16720 |
| Cross-source, Target last, matched batch | .23755 | .16714 |
| Cross-source, average the two layouts | .23755 | .16714 |

With same-source pairing, moving Target to the end recovers **+.00200 [+.00072, +.00357]** on RETECO TRAIN and **+.00168 [+.00064, +.00277]** on independent BRIGHT. The sensitivity excluding the seven previously flagged BRIGHT overlaps is **+.00170 [+.00065, +.00278]**. With cross-source pairing the corresponding change is **.00000** native and **−.00006** independent. The difference between the two placement effects is **+.00200 [+.00072, +.00357]** native and **+.00174 [+.00073, +.00280]** independent. These are shared-support 95% paired intervals.

Among cases with one judged relevant document within a source, giving Target the final position raises same-source accuracy from **10/40 to 30/40** on RETECO and from **12/45 to 35/45** on BRIGHT. The edited lists admit **8 → 27** and **11 → 33** relevant documents, with the displaced document fixed. RETECO newly covers **11 → 24** released steps, with seven steps lost in both layouts. The layout-only contrast reproduces the large drop and shows that which text is placed last explains most of the observed failure under same-source pairing. It provides a position effect for the tested checkpoint, prompts and edited queries.

Relative to original pointwise ranking, the target-last same-source policy changes **+.00018 [−.00009, +.00068]** on native and **−.00003 [−.00064, +.00051]** on BRIGHT. Averaging doubles the logical calls and leaves both results close to pointwise. Neither positional policy reaches the promotion gate. Pairwise Ranking Prompting and permutation self-consistency already use order changes to address sensitivity. The contribution here is the fixed-source factorial and exact batch-matched attribution in a cutoff decision, with ranking and evidence changes evaluated on two datasets. [Pairwise Ranking Prompting](https://aclanthology.org/2024.findings-naacl.97/) · [Permutation self-consistency](https://aclanthology.org/2024.naacl-long.129/) · [Study of reranking input composition](https://doi.org/10.1145/3805713.3820410)

## Preferred document reversals

Among within-source comparisons that produce strict decisions in both positions, switching the position of Target reverses the selected document in **355/474 (74.9%)** native comparisons and **535/650 (82.3%)** independent comparisons when the prompt pairs candidates from the same source. With cross-source pairing, the same measurement on the source winners gives **24/520 (4.6%)** and **37/695 (5.3%)**. The extra target-first reruns at matched pad lengths alone change native same-source nDCG by **+.00002** and independent same-source nDCG by **.00000**.

## Measured costs and verification

| Panel and newly measured layout | Model inputs per edited query | Input tokens per edited query | Scoring seconds per edited query | Edited queries per scoring second | Peak allocated GiB | Device hours per 1,000 edited queries |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RETECO same-source, Target last | 4 | 3,580 | .353 | 2.833 | 2.51 | .098 |
| RETECO cross-source, Target last | 4 | 3,580 | .364 | 2.748 | 3.82 | .101 |
| BRIGHT same-source, Target last | 4 | 2,776 | .292 | 3.423 | 4.39 | .081 |
| BRIGHT cross-source, Target last | 4 | 2,776 | .291 | 3.442 | 4.42 | .081 |

The target-last layout uses **4,952** inputs and **3,861,100** tokens in **396.15** synchronized scoring seconds. Shape-matching controls add **1,165** target-first reads, **876,125** tokens, and **81.69** scoring seconds. The new run therefore uses **6,117** inputs, **4,737,225** tokens and **477.84** scoring seconds. Peak local RTX 4060 Laptop allocation is **4.42 GiB**, peak reservation is **6.02 GiB**, and end-to-end measurement wall time is **504.44 seconds**. Timed batch intervals include host-side padding and synchronized forward execution. Layout averaging uses two four-input layouts at inference. The added shape controls are part of experimental verification. API charges and generated tokens are zero. To obtain device cost, multiply the measured hours by the local equipment hourly price.

An independent pytrec_eval run reproduces all **24,060** per-query scores and all original per-domain edit budgets. A regression replay reproduces the preceding source comparison's **9,624** scores and complete dataset summaries.

[Frozen position input manifest](../results/analysis/cutoff_position_lock_20261212.json.gz) · [Measured margins and separate cost ledger](../results/analysis/cutoff_position_measurement_20261212.json.gz) · [Frozen position decisions](../results/analysis/cutoff_position_predictions_20261212.json.gz) · [Results and paired intervals](../results/analysis/cutoff_position_results_20261212.json.gz) · [Position comparison code](../scripts/freeze_cutoff_position_comparisons.py)
