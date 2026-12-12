# Follow the admitted documents through a held-out BGE

Rebuild each 100-document BGE ranking from the released out-of-fold logits and the original mxbai scores. Restrict the same inputs to the first 30 documents and recompute equal-weight z fusion on those 30. Report the observed final nDCG@10 with 30 and 100 candidates, as well as each pool's direct CE ranking. Use all 1,211 official TRAIN questions with 13 equally weighted domains. This establishes the amount of final-rank quality that a 30-document limit actually loses before any new admission. The 100-document controls are a wider reference and have a different reading budget. [Earlier out-of-fold BGE and separation of evidence](NATIVE_SUPPORT_DISJOINT_CROSSFIT_RESULTS_20261203.md)

## Observed effect of the original candidate width

| Held-out ranking | Raw mxbai top 30 | Raw mxbai top 100 | Change |
| --- | ---: | ---: | ---: |
| BGE alone | .25644 | .24314 | −.01330 |
| Equal-z fusion | .26242 | .27169 | +.00928 |
| Step coverage of fused top ten | 50.59% | 52.34% | +1.75 percentage points |

Widening the pool adds **.15698** to the label-guided ideal score. The observed fused gain is **.00928** with a shared-evidence interval of **[+.00450,+.01501]**. Fusion adds 63 positives to its top tens while removing 25 incumbent positives. BGE alone adds 186 and removes 254, and also loses .01696 from moving previously retained positives. The fused gain combines +.00790 from entrants, −.00208 from departures and +.00346 from position changes among retained positives. These components use domain-macro scaling and the same full-gold denominator. [Depth oracle](TRAIN_DEEP_CANDIDATE_COMPRESSION_20261212.md) · [Frozen rankings](../results/analysis/deep_cutoff_bge_base_20261213.json.gz) · [Scores and rank attribution](../results/analysis/deep_cutoff_bge_base_results_20261213.json.gz)

The 30- and 100-document arms use respectively **130,512 and 472,424** logical BGE window inputs, and **31,467,981 and 114,901,262** input tokens. The complete check reproduces **4,844** nDCG values through a second scorer. Both arms reuse the archived BGE measurements. This replay incurs zero new model calls, prompt tokens, GPU seconds, or API charges. The wider pool takes about 3.6 times the logical BGE input count for the observed +.00928 fused gain.

## Independent BRIGHT width comparison

Keep the frozen mxbai order and the same BGE scores used in the earlier full-corpus transfer. Apply the 30- and 100-document budgets to all **1,384** questions in all **12** BRIGHT collections and recompute fusion within each pool. The scores use BRIGHT's own collection-macro nDCG@10 and relevance judgments.

| BRIGHT ranking | Top 30 | Top 100 | Change |
| --- | ---: | ---: | ---: |
| Original BGE and dense fusion | .14901 | .15212 | +.00311 |
| RETECO-tuned BGE and dense fusion | .15895 | .16732 | +.00837 |
| Label-guided ideal rank | .31323 | .46717 | +.15394 |

Removing the seven recognized overlap queries gives +.00839 for widening with the tuned BGE. The tuning gain is .00994 at 30 and .01520 at 100. The difference of **+.00526** has a shared-support interval of **[+.00247,+.00817]**. On both retrieval tasks, opening the larger pool expands the ideal gain by about .15, while the tuned fused ranking delivers about .009. This comparison uses fixed transferred BGE scores. The newly measured deep candidate policy has its own native evaluation. [Existing full-corpus transfer](BRIGHT_FULL_PIPELINE_RESULTS_20261203.md) · [Frozen independent rankings](../results/analysis/bright_bge_width_predictions_20261213.json.gz) · [Scores, overlap check and costs](../results/analysis/bright_bge_width_results_20261213.json.gz)

The two widths use **81,581 and 264,997** logical BGE window inputs and **28,770,009 and 93,069,354** input tokens per model, averaged across the full collection evaluation. The paired archive replay spends 11.75 seconds freezing rank lists and 10.69 seconds scoring, and independently checks **5,536** nDCG values. The replay adds zero new GPU inputs, GPU seconds or paid calls.

## Conditional test of matched thirty-document lists

The registered semantic admission criterion applies before fresh BGE scoring. When it passes, reuse the same question mask, candidates and replacement identities from the frozen comparison. Score each unique new document and the original rank-30 incumbent with the corresponding held-out BGE checkpoint. Use the archived title prompt, max pooling across 250-token chunks with stride 192, and FP16 inference with scores retained for individual windows. Combine fresh scores for the challengers with the existing scores for documents 1–29. Check that the remeasured incumbent has the same input count and token count as the archive and report the largest logit difference and whether replacing the incumbent's cached score would change an original top ten.

The primary comparison is the final domain-macro nDCG@10 of the semantic200 candidate pool against the lexical pointwise pool. Also report both against the unchanged raw top 30. Recompute the same fusion within each pool with the **actual dense score** of its selected candidate. For diagnosis, run the same candidate selections through CE-only ranking and add a synthetic comparison for semantic200 that assigns the displaced document's dense score to its replacement. This controls how much the dense score itself pushes the same admitted document down. The final 30-document lists, question mask and BGE score bank are shared across their respective comparisons. No threshold or mixing weight is selected from final scores.

All new comparisons include the 1,085 unchanged queries. Freeze every ordered top-ten list before evaluation. Report paired effects, positive documents gained, positive documents displaced, the contribution of positives retained at other ranks, and annotated step coverage in the final ten. Measure actual new BGE inference and count the logically reused model inputs from the archive. Keep these TRAIN scores and costs separate from the published official dev numbers and independent corpora. [Upstream candidate experiment](DEEP_CUTOFF_READER_20261212.md)
