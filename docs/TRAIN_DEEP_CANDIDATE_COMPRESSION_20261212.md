# Move deeper native candidates into a fixed thirty-document budget

The historical development audit measured .63230 for the ideal ranking of its constructed 30-document shortlist, .74462 from pure mxbai top 100, and .85132 from pure mxbai top 300. The first gap compares different candidate construction policies. Recompute a nested depth curve for raw mxbai on all 1,211 official TRAIN topics, with equal domain weights, and report the relevant documents and first useful hits from each depth band. This experiment draws no new conclusion from official dev. [Historical audit](RERANKING_HEADROOM_20261125.md#locate-the-larger-gaps)

Restrict all contenders to the original mxbai depth 100 or 300. Compare raw mxbai, offset-60 reciprocal rank fusion combining the archived mxbai rank with the mean rank credit across five official-guidance views, and a regularized logistic scorer using original log-rank and standardized score plus visible guidance rank and presence in each view. Fit once per held-out component fold on the other two folds, giving each domain equal influence. Apply the same fitted scores at depths 100 and 300 so the contrast changes only the available documents. The full auxiliary BGE and BM25 TRAIN banks are unavailable. Use the released cached guidance ranks, with missing rank entries contributing zero and no additional corpus retrieval. The guidance ranks come from the official query-side files. A matched protection control keeps the original mxbai first ten and fills the remaining 20 places with the same learned scores. Run the same comparisons at fixed 60-document width as a secondary analysis. No learned scoring uses document-ID characteristics.

Before scoring, freeze the output identities. The primary opportunity measure is ideal nDCG@10 from 30 selected candidates with the official normalizer. Report domain-macro Recall@30, number of labels recovered from original ranks 101–300, and actual nDCG@10 of the cheap ranking as diagnostics. Train only on official TRAIN with evidence-disjoint folds. Continue to an expensive fixed-width reader if the strongest deep-scope selection increases the primary measure by at least .015 over the otherwise identical depth-100 selection and the paired interval lower bound is positive. Report recall point estimates alongside this criterion. External benchmarks and the maintained submission configuration stay outside fitting and candidate selection. A provisional positive ranking can justify a fresh isolated confirmation.


## What stays available as the raw list grows

| mxbai depth | Domain-macro Recall | Ideal nDCG@10 | Questions with no judged positive | Cumulative relevant query-document pairs |
| --- | ---: | ---: | ---: | ---: |
| 30 | .49634 | .55468 | 261 | 2,055 |
| 60 | .59761 | .65246 | 184 | 2,529 |
| 100 | .66109 | .71166 | 140 | 2,876 |
| 150 | .70448 | .74981 | 110 | 3,131 |
| 200 | .74188 | .78383 | 90 | 3,295 |
| 300 | .79134 | .82696 | 71 | 3,473 |
| 1,000 | .90343 | .92115 | 30 | 3,880 |

Raw depth 30 to 100 adds **.15698** of ideal nDCG@10. Depth 100 to 300 adds **.11530** and 597 judged-relevant pairs, including the first hit for 69 questions. Of the 597, 255 fall at ranks 101–150, 164 at 151–200 and 178 at 201–300. These counts apply to raw nested mxbai on TRAIN. The historical dev gap of .11232 compared a constructed shortlist of 30 against raw depth 100. The nested raw depth-100-to-300 gap on that dev audit is .10670.

## Fixed-width held-out compression

| Cheap selector and available scope | Recall@30 | Ideal nDCG from 30 | Cheap ranking nDCG@10 | Relevant pairs promoted from 101–300 into 30 / 60 |
| --- | ---: | ---: | ---: | ---: |
| Original mxbai | .49634 | .55468 | .23498 | 0 / 0 |
| Multi-view RRF over 100 | .48580 | .54644 | .23069 | 0 / 0 |
| Multi-view RRF over 300 | .48448 | .54546 | .23069 | 8 / 55 |
| Fitted scores over 100 | .51061 | .56935 | .24402 | 0 / 0 |
| Same fitted scores over 300 | .51186 | .57066 | .24402 | 10 / 48 |
| Same scores over 300, protect original ten | .51217 | .57112 | .23498 | 10 / 48 |

For the same fitted scores, opening ranks 101–300 contributes **+.00130 [+.00015, +.00358]** in ideal nDCG from 30 and **+.00125 [+.00013, +.00353]** in Recall@30. The position within the shallow pool accounts for most of the fitted improvement. At depth 300, fitted scoring improves the top-30 oracle by **+.01597 [+.00046, +.03330]** over raw mxbai. It improves by **+.02520 [+.01178, +.04032]** over the multi-view RRF control. The relevant pairs found below 100 enter the 60-width shortlist more often than the 30-width shortlist. The primary extra-depth gain misses the .015 threshold. A model aimed explicitly at bringing useful deep candidates above the reading cutoff is the next comparison. The same raw-vs-compressed control can detect whether it improves the front of the queue.

Preparation and three fits use **21.43 elapsed seconds** and **19.75 CPU seconds**. Scoring takes **7.33 elapsed seconds**. This replay uses archived queries and retrieval ranks with zero new model calls, prompt tokens, GPU time and API charges. An independent pytrec_eval implementation reproduces **35,119** score values across the depth curve, cheap rankings and fixed-width oracles.

[Frozen held-out lists and coefficients](../results/analysis/train_deep_candidate_predictions_20261212.json.gz) · [Per-query outcomes and paired intervals](../results/analysis/train_deep_candidate_results_20261212.json.gz) · [Preparation and scoring](../scripts/eval_train_deep_candidate_compression.py)
