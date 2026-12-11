# Separate stable evidence preference from the combined layout effect

In the rank-eight decision trace, direct relevance benefits seven of the 43 queries with a judged-positive replacement available. Twelve further queries contain a positive that wins just one display order. Reversing the original prompt changes both the document's screen position and whether its answer token is A or B. This audit measures their combined effect and checks two simple, order-invariant ways to combine the same probabilities at the original edit volume. [Decision trace](RANK8_JUDGE_DECISION_PATH_20261211.md) · [Independent passage-order and answer-label crossing on VitaminC](REVISION_EVIDENCE_AND_PRESENTATION_20261130.md#presentation-sensitivity)

## Fixed comparison

- For all 1,404 direct-relevance pairs, count the model winners across both presentations, keeping abstention separate. Map each unique winner to physical passage A or B or abstention. Count the direction of one-order preferences among the 43 repairable questions, and also across all judged-positive challenger and benchmark-zero incumbent pairs. Contrast the two position-aligned log odds against their arithmetic mean to describe the combined layout effect. The two original presentations confound placement and answer token.
- Use the published direct edits as the control. At identical per-domain and per-reserve edit counts, rank the available offers using either the mean of aligned probabilities or the mean of the aligned log probabilities. In both variants the margin is challenger minus the stronger of incumbent and abstention under the pooled scores. Use the largest margin per query, choose the original number of edit queries by margin with the frozen query order as tie-breaker, and place the selected document at rank eight. The quotas come from the original predictions without relevance labels. The candidate lists, model output and inference budget stay fixed.
- Freeze the two resulting rankings before scoring. Report domain-equal nDCG@10, helpful and harmful edits, paired shared-evidence intervals, and the score by each disjoint reserve. Adoption would require improvement in both reserves and a positive pooled lower confidence bound over both the original consensus and the probability pool. A favorable TRAIN replay would motivate an independent matched check before any dev run. No additional LLM calls, prompt tokens, GPU time or paid API charges enter this test.

## Results

Across the 1,404 pairs, 246 comparisons switch from choosing one document to choosing the other when the pair is reversed, with no abstention or ties in either direction. Of those, **198 favor passage A in both displays** and **48 favor B in both displays**. Among the 12 repairable queries with a positive winning in just one order, nine win when the challenger is A and three win when it is B. The 47 positive-challenger/benchmark-zero-incumbent pairs give 10 A-only and three B-only wins, with 10 positive challengers winning in both layouts. The letter A and the first visible position always coincide in these prompts. [Pair layouts, scores and exact counts](../results/analysis/rank8_order_and_label_results_20261211.json.gz)

| Policy at matched volume | 109 TRAIN questions | 242 TRAIN questions | 351 TRAIN questions | Helpful / harmful edits |
| --- | ---: | ---: | ---: | ---: |
| Original two-order gate | .29458 | .28077 | .27401 | 7 / 2 |
| Mean probabilities | .29458 | .28077 | .27401 | 7 / 2 |
| Mean log probabilities | .29360 | .28256 | .27565 | 8 / 2 |

Mean log probabilities change 39 rank-eight document IDs. On the 242, they recover three already approved positive candidates that previously lost to another offer. On the 109, they lose two of the previously selected positives. The paired differences are **−.00098** [−.00259, .00000] on 109 and **+.00180** [.00000, +.00569] on 242. Pooled, the difference is **+.00164** [−.00016, +.00548]. None of the 12 one-order opportunities is recovered. The averaging rule falls short of the advancement criterion. [Frozen policies and equal action counts](../results/analysis/rank8_order_and_label_predictions_20261211.json.gz)

An independent calculation verifies all 1,404 nDCG values, rank-eight-only edits and matching quotas in 17 domain/reserve groups. Scoring and resampling take 1.58 CPU seconds. Model calls, input tokens, GPU time and paid API charges are zero for the replay.

## Reproduction

```bash
SOURCE=results/analysis/retained_evidence_pair_pinned_predictions_20261211.json.gz
python scripts/audit_rank8_order_and_label.py freeze --input "$SOURCE" \
  --output "$WORK/rank8-layout-predictions.json.gz"
python scripts/audit_rank8_order_and_label.py score --input "$SOURCE" \
  --predictions "$WORK/rank8-layout-predictions.json.gz" --data-root "$DATA_ROOT" \
  --output "$WORK/rank8-layout-results.json.gz"
```
