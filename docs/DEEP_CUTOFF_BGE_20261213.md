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

## Candidate access and score standardization

The usual width comparison changes which documents may enter the top ten and the score spread used to mix dense and BGE scores. Cross those two choices with the same archived logits on all 1,211 topics.

| Candidates allowed | Score spread from 30 | Score spread from 100 |
| --- | ---: | ---: |
| 30 | .26242 | .26694 |
| 100 | .26575 | .27169 |

Using the 100-document scale with the same 30 eligible documents gains **+.00452** [+.00072,+.00919]. Allowing 100 eligible documents at the original 30-document scale gains **+.00333** [+.00099,+.00613]. The two changes together add a further **+.00142** beyond the additive point estimates. The wider scale itself requires the 100-document BGE score bank for this diagnostic. [Frozen crossing](../results/analysis/deep_cutoff_normalization_predictions_20261213.json.gz) · [Verified results](../results/analysis/deep_cutoff_normalization_results_20261213.json.gz)

The corresponding fixed-cost comparison computes the 100-document dense score spread from the original retrieval, and uses only the first 30 BGE scores. Test the observed BGE spread over 30, a ratio estimated from the median of the other two folds, and a ridge predictor of the log ratio of 100- to 30-document BGE spread. Its four inputs are the spread of 30 scores, front-to-back score difference, the dense spread ratio, and the highest score's distance from the median. Fit using other folds' archived scores with no relevance judgments. Keep the same 30 candidates for all three alternatives and preserve the two original matched conditions. This compares an immediately available dense correction against estimation of the missing BGE scale.

| Fusion on the same raw 30 candidates | RETECO TRAIN nDCG@10 | Independent BRIGHT nDCG@10 |
| --- | ---: | ---: |
| Standardize both sources over 30 scores | .26242 | .15895 |
| Dense spread over 100, BGE spread over 30 | .26522 | .16169 |
| Dense spread over 100, median correction of BGE spread | .26506 |  |
| Dense spread over 100, predicted BGE spread | .26565 | .15997 |

The simple dense correction gains **+.00281** on RETECO and **+.00274** on BRIGHT. The empirical RETECO interval is [−.00110,+.00656] and the independent BRIGHT interval is [+.00080,+.00472]. The score-only predictor gains **+.00323** on RETECO with [+.00051,+.00631] and **+.00102** on BRIGHT with [−.00045,+.00258]. The BRIGHT model fits on the complete RETECO out-of-fold score bank using only its scores. The simple dense correction achieves the better external point estimate. Both approaches use the original retriever's scores and the same 30 BGE-scored documents. There are zero new BGE inputs and GPU calls. The scorers independently verify **10,899** native and **8,304** external nDCG values. [Native scale experiment](../results/analysis/deep_cutoff_scale_estimation_results_20261213.json.gz) · [BRIGHT transfer and overlap sensitivity](../results/analysis/bright_bge_scale_transfer_results_20261213.json.gz)

With the larger 100-document BGE pool held fixed, expanding the dense standardization range from 100 to 300 moves RETECO TRAIN from **.27169 to .26982**. A 1,000-document dense range moves it to **.26659**. These controls establish that the gain with 30 candidates depends on the original scoring and candidate ranges. They support keeping the original 100-document fusion configuration. [Frozen top-100 width controls](../results/analysis/deep_cutoff_top100_scale_predictions_20261213.json.gz) · [Verified top-100 scores](../results/analysis/deep_cutoff_top100_scale_results_20261213.json.gz)

## Independent BRIGHT width comparison

Keep the frozen mxbai order and the same BGE scores used in the earlier full-corpus transfer. Apply the 30- and 100-document budgets to all **1,384** questions in all **12** BRIGHT collections and recompute fusion within each pool. The scores use BRIGHT's own collection-macro nDCG@10 and relevance judgments.

| BRIGHT ranking | Top 30 | Top 100 | Change |
| --- | ---: | ---: | ---: |
| Original BGE and dense fusion | .14901 | .15212 | +.00311 |
| RETECO-tuned BGE and dense fusion | .15895 | .16732 | +.00837 |
| Label-guided ideal rank | .31323 | .46717 | +.15394 |

Removing the seven recognized overlap queries gives +.00839 for widening with the tuned BGE. The tuning gain is .00994 at 30 and .01520 at 100. The difference of **+.00526** has a shared-support interval of **[+.00247,+.00817]**. On both retrieval tasks, opening the larger pool expands the ideal gain by about .15, while the tuned fused ranking delivers about .009. This comparison uses fixed transferred BGE scores. The newly measured deep candidate policy has its own native evaluation. [Existing full-corpus transfer](BRIGHT_FULL_PIPELINE_RESULTS_20261203.md) · [Frozen independent rankings](../results/analysis/bright_bge_width_predictions_20261213.json.gz) · [Scores, overlap check and costs](../results/analysis/bright_bge_width_results_20261213.json.gz)

Across all 1,384 questions, the two widths use **81,581 and 264,997** logical BGE window inputs and **28,770,009 and 93,069,354** input tokens per model. The paired archive replay spends 11.76 seconds freezing rank lists and 10.69 seconds scoring, and independently checks **5,536** nDCG values. The replay adds zero new GPU inputs, GPU seconds or paid calls.

## Conditional test of matched thirty-document lists

The registered semantic admission criterion applies before fresh BGE scoring. When it passes, reuse the same question mask, candidates and replacement identities from the frozen comparison. Score each unique new document and the original rank-30 incumbent with the corresponding held-out BGE checkpoint. Use the archived title prompt, max pooling across 250-token chunks with stride 192, and FP16 inference with scores retained for individual windows. Combine fresh scores for the challengers with the existing scores for documents 1–29. Check that the remeasured incumbent has the same input count and token count as the archive and report the largest logit difference and whether replacing the incumbent's cached score would change an original top ten.

The primary comparison is the final domain-macro nDCG@10 of the semantic200 candidate pool against the lexical pointwise pool. Also report both against the unchanged raw top 30. Recompute the same fusion within each pool with the **actual dense score** of its selected candidate. For diagnosis, run the same candidate selections through CE-only ranking and add a synthetic comparison for semantic200 that assigns the displaced document's dense score to its replacement. This controls how much the dense score itself pushes the same admitted document down. The final 30-document lists, question mask and BGE score bank are shared across their respective comparisons. No threshold or mixing weight is selected from final scores.

All new comparisons include the 1,085 unchanged queries. Freeze every ordered top-ten list before evaluation. Report paired effects, positive documents gained, positive documents displaced, the contribution of positives retained at other ranks, and annotated step coverage in the final ten. Measure actual new BGE inference and count the logically reused model inputs from the archive. Keep these TRAIN scores and costs separate from the published official dev numbers and independent corpora. [Upstream candidate experiment](DEEP_CUTOFF_READER_20261212.md)
