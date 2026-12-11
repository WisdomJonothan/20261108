# Check whether archived scores can replace a new evidence vote

On the 109-query TRAIN reserve, 62 of the 82 newly readable judged positives are outside the top ten under both versions of the 4B evidence ballot. The project already has two other score streams over exactly those sixty documents. Test how much evidence they recognize and whether that signal improves the fixed final ranking. This comparison uses archived pointwise models. The separately running Qwen3-8B instruction-model reader answers the matched prompt and checkpoint-capacity question. [4B exposure result](WIDE_READER_POSITION_PRIOR_20261211.md#discovery-results) · [Live 8B comparison](MATCHED_WIDE_READER_MODELS_20261211.md)

## Fixed comparison before evaluation

- Fix all 109 TRAIN questions, their full 60 documents in the existing reading order, the fourteen-document scale reference, both upstream votes, and the archived 4B direct bank. Extract the original Qwen3-Reranker-8B and Yuanbao-Reranker-0.6B score arrays with their checkpoint hashes and match all candidate IDs. The pointwise archives reuse the original dispersed-evidence scoring setup. Model heads and relevance instruction differ from the live ordinal reader. Both complete score banks already exist.
- Leave one of the two 4B ballots in the original four-vote ranking. For the other evidence ballot, use its original duplicate, an exact copy of the existing 8B pointwise vote, a vote built from the raw 8B specialist scores with the same position term and prefix scaling as 4B, or the corresponding Yuanbao vote. All four outcomes use the same candidate budget, RRF60 and direct-only export. This tests score reuse separately from adding more weight to the existing pointwise ranking. The small pointwise vote is the primary replacement contrast because it is the source absent from the original final four votes.
- After freezing, classify the 82 known positive question–document pairs beyond the original fourteen by their original grade-only and position-aware evidence membership. For every positive missing from the 4B grade-only top ten, count the number of strictly better 4B grades and grades tied with it. Separate ties at the cutoff from documents strictly below it. Check how many of those misses enter each archived reader's raw or position-aware ballot, and the final ten under each substitution. Report all original and substituted scores, paired shared-support intervals, the decomposition of positive admissions, removals and retained ranks, and the comparison excluding Genealogy.
- This is a reused discovery population. Only the Yuanbao replacement could motivate a disjoint confirmation, with a primary gain of at least .010, a positive lower shared-support bound, and a positive point estimate after omitting Genealogy. Retain all observed outcomes and mark no change to the submission recipe. The cache replay adds zero model calls, inputs, GPU time and API charges. Report the historical cost of the archived streams separately from current replay cost.

## Results

Among the 82 labeled positives newly exposed beyond fourteen, twenty reach the 4B grade-only top ten. For the 62 that miss both the grade-only and position-aware 4B ballots, **60** have at least ten strictly higher 4B grades. Only **two** miss on an exact cutoff tie. The historical 8B specialist and Yuanbao raw scores each recover **three** of the 62. Their position-aware ballots recover zero and one, respectively. Neither substituted ballot brings any of these 62 particular positives into the final ten. Duplicating the existing pointwise ballot brings in two, and only three of the original 82 are in its final rankings. [Frozen ranks](../results/analysis/cached_wide_reader_control_predictions_20261211.json.gz) · [Per-positive trace](../results/analysis/cached_wide_reader_control_results_20261211.json.gz)

| Evidence ballot replacing the second direct vote | Macro nDCG@10 | Paired change against the direct vote, 95% interval | Newly visible positives in final top ten |
| --- | ---: | --- | ---: |
| Original 4B direct | .28630 | Reference | 3 |
| Duplicate existing 8B pointwise ballot | .28594 | −.00037 [−.01194, +.01245] | 3 |
| Cached 8B specialist with position term | .28819 | +.00188 [−.00725, +.01139] | 2 |
| Cached Yuanbao with position term | .28599 | −.00032 [−.00974, +.01031] | 1 |

The primary replacement fails the advancement rule. Most newly read positives that miss the evidence ballot score strictly below its cutoff. The cached 8B specialist contrast combines **+.00260** from positive membership with **−.00072** from the movement of retained positives. The live 8B ordinal comparison keeps the same candidate texts and tests a different judgment signal from these historical pointwise scores. [Live comparison protocol](MATCHED_WIDE_READER_MODELS_20261211.md)

The replay and scoring steps each take .22 CPU seconds. Additional model calls, input tokens, GPU time and API cost are zero. Both archived streams used sixty pointwise judgments per query at acquisition. The archived workload and what can be recovered from its resumed clocks are recorded separately. [Historical workload](RESERVE_EVIDENCE_SLOTS_20261211.md#results)

```bash
python scripts/audit_cached_wide_reader_control.py freeze --archive results/analysis \
  --output "$WORK/cached-reader-ranks.json.gz"
python scripts/audit_cached_wide_reader_control.py score --archive results/analysis --data "$DATA_ROOT" \
  --predictions "$WORK/cached-reader-ranks.json.gz" --output "$WORK/cached-reader-results.json.gz"
```
