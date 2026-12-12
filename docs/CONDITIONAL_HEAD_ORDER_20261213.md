# Learn which small reorderings improve a fixed top ten

On the 183-question RETECO TRAIN panel, a label-guided ordering of the existing ten documents can add .16152 nDCG@10. The earlier agreement rule changed the final score by −.00053 at the same membership. It reduced harmful inversions relative to an unguarded mean grade, leaving the stronger maintained ranking in place. The deep-candidate audit, by comparison, offers an additional +.00530 of ideal candidate score when choosing among ten semantic challengers on its fixed 126-query mask. These estimates concern different intervention spaces. They motivate investing first in the already measured evidence inside the strongest available reference head. [Fixed-membership experiment](FIXED_TEN_INVERSIONS_20261212.md) · [Deep-candidate survival](DEEP_CUTOFF_READER_20261212.md#measured-semantic-nomination)

Fit three predictors from the same six features for each existing document. Inputs are original rank discount, within-query standardized direct and verified grades, its ranks in the upstream and pointwise lists, and its quotation flag. A pooled logistic loss predicts relevance for each document separately. A pairwise loss compares the two documents with different judgments. The conditional loss gives the observed marked subset probability proportional to `exp(sum of document logits)` among all subsets of the same observed size. Training uses original qrels only in the applicable fitting pool. The fixed L2 penalty is .05, and each domain has equal total training weight. The number of relevant documents in evaluation is withheld from all choices.

At prediction time, all three methods marginalize over the empirical training distribution of marked subset sizes. Exact enumeration converts each model's scores to ten expected relevance values. Maximize the resulting expected discounted gain over the 209 permutations within three inversions of the original order. The primary comparison fixes the number of inverted pairs on each query to the existing guarded rule's count. Also report the bounded policy that may use fewer inversions or leave the query unchanged. Candidate and grade membership stay fixed. Lower scoring new documents never enter this comparison.

Fit on the opposite RETECO TRAIN panel after excluding each held-out positive-support component. Transfer the fit from both RETECO TRAIN panels to the existing MuSiQue and temporal MultiHop-RAG panels. The external results use their own labels and aggregation. Archived ranking, raw guard, pooled and pairwise targets provide controls. Advance the conditional objective only if at the same inversion counts it gains at least .005 on the 183-question panel against the unchanged ranking, with a positive shared-support lower bound and higher scores than both fitted controls. The 242-question panel must also move positively against the original order. Report leave-domain-out estimates, corrected and damaged pairs and first positions, and independent transfer. This is a reused-cohort comparison. A success requires separate confirmation before considering official dev. Exact shortlist enumeration and loss fitting are CPU replays without new model calls.

## Matched inversion results

| Dataset | Original | Previous guard | Pooled objective | Pairwise objective | Conditional objective |
| --- | ---: | ---: | ---: | ---: | ---: |
| RETECO TRAIN 183 | .33591 | .33538 | .32731 | .32821 | .32720 |
| RETECO TRAIN 242 | .27935 | .27856 | .28487 | .28562 | .28446 |
| Independent MuSiQue 192 | .66967 | .67270 | .65475 | .65556 | .65325 |
| Independent MultiHop-RAG temporal 42 | .77152 | .77489 | .78057 | .78057 | .78057 |

Each row uses the original comparison's inversion counts on every query, totaling 317, 480, 385, and 69 respectively. On RETECO 183, replacing the guard's changes with the conditional model changes corrected/harmed relevance pairs from **25/20 to 20/48**. On MuSiQue the counts change from **27/14 to 21/68**. On RETECO 242 the conditional arm improves nDCG by .00512 against the original order, and the simpler pairwise arm improves by .00627. All three objectives produce the same judged nDCG on temporal news. Letting the conditional method abstain still changes the original score by −.00954 on 183 and −.02456 on MuSiQue. All weighted comparisons and domain omissions are archived. The conditional method misses its advancement criterion.

The native refits use 242 and 183 fitting queries, respectively, with no shared held-out component. The external fit uses all 425 RETECO TRAIN queries and no independent qrels. The second scorer checks **5,272** nDCG values across the four panels. Freezing costs **2.99 CPU seconds** and grading **2.58 CPU seconds**. This is **8.45 CPU seconds per thousand queries** across the study. Added model calls, input tokens, GPU hours and paid API calls are zero. [Frozen fits and rankings](../results/analysis/conditional_head_order_predictions_20261213.json.gz) · [Scores and rank-change counts](../results/analysis/conditional_head_order_results_20261213.json.gz)

## Cross the learning objective with the original pair guard

Keep each fitted score and the exact same per-query inversion count. Give it the same eligible inversions as the earlier guard: both reader grades support the reversal and the two upstream sources do not jointly favor the original pair order. The old guarded ranking remains feasible for every query. This crossed replay uses unchanged scores and adds no model calls.

| Dataset | Conditional objective alone | Conditional objective with the original guard | Previous guard |
| --- | ---: | ---: | ---: |
| RETECO TRAIN 183 | .32720 | .33579 | .33538 |
| RETECO TRAIN 242 | .28446 | .27936 | .27856 |
| Independent MuSiQue 192 | .65325 | .67234 | .67270 |
| Independent MultiHop-RAG temporal 42 | .78057 | .77298 | .77489 |

The guard reduces harmful relevance inversions from **48 to 16** on the 183-topic panel and from **68 to 16** on MuSiQue. It also removes some useful inversions on the 242-topic and news panels. Adding the fitted objective to the original guard changes its score by **+.00041, +.00080, −.00036, and −.00191**, respectively. Thus the protection explains most of the difference in the two panels where unrestricted learning harms order. It does not supply a transferable benefit from the conditional objective itself. **7,249** nDCG values pass the independent scorer for this comparison. [Frozen same-count choices](../results/analysis/conditional_head_guard_cross_predictions_20261213.json.gz) · [Guard crossing results](../results/analysis/conditional_head_guard_cross_results_20261213.json.gz)

```bash
python scripts/eval_conditional_head_order.py freeze --archive results/analysis --work "$EXTERNAL_WIDTH_RUNS" \
  --data-root "$RETECO_DATA" --output "$WORK/conditional-head-predictions.json.gz"
python scripts/eval_conditional_head_order.py score --archive results/analysis --data-root "$RETECO_DATA" \
  --external "$EXTERNAL_LABELS" --predictions "$WORK/conditional-head-predictions.json.gz" \
  --output "$WORK/conditional-head-results.json.gz"
```
