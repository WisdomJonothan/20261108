# Cross explained evidence admissions with direct-score placement

The sixty-document banks show whether quoting and regrading change which documents enter the final ten and how they displace the documents already ranked. Apply the project's vacancy-filling rule to the whole-list effect of explanations. This diagnoses the contribution of each order while keeping the two alternative membership sets fixed. The candidate and compute budgets remain identical within the diagnostic. [Prior vacancy placement](VACATED_RANK_PLACEMENT_20261211.md) · [Explanation allocation contrast](EXPLANATION_ADMISSION_BUDGET_20261212.md)

## Frozen comparison

- Use the 109 and 242 native TRAIN three-pass archives after their explanation allocation replay. Hold the resulting final ten from direct grades and from all sixty explanations fixed. Where the lists disagree, form two crossed orders. For the primary order, use the explained membership and keep every retained document at its original absolute direct rank. Fill each vacancy with the newly admitted documents in explained rank order. The symmetric control takes direct membership and preserves absolute explained ranks where possible. Both rules can be computed at inference from the same grades and the same candidates.
- Preserve the two original rankings and compare with both crossed orders. Attribute entry, departure and retained-position changes by the same ideal DCG as the official nDCG. Freeze all ranks before joining any judgments. Report domain-macro nDCG@10, paired shared-support intervals and the discounted mechanisms separately on the two discovery cohorts. These comparisons were selected after observing the score of the earlier explanation-budget results. They use no new prompts or paid calls.
- For the support-disjoint 183-topic confirmation, repeat the same frozen rules. Require the explained-membership and direct-position rule to beat each complete input system by at least +.005 and have positive paired 95% lower bounds on both differences before considering a competition evaluation. Measure actual device timings only for additional physical inference schedules. The study adds no new neural calls to the shared sixty-document inference bank.

## Discovery results

| Final membership and placement | 109 TRAIN queries | 242 TRAIN queries |
| --- | ---: | ---: |
| Direct grades, complete rank | .28630 | .29251 |
| Explain all sixty, complete rank | **.29650** | .29066 |
| Explained membership, direct absolute positions for retained documents | .28953 | **.30033** |
| Direct membership, explained absolute positions for retained documents | .29289 | .28312 |

On 242, explained membership placed into the direct ranking gains **+.00782** [−.00109,+.01665] over the complete direct ranking and **+.00967** [−.00065,+.02269] over the complete explained rank. Omitting IOTA reduces the gain over direct to **+.00007** and leaves the gain over the explained rank at **+.01002**. The point gain over direct is concentrated in the single IOTA topic. On 109 the same crossing is **+.00322** [−.00777,+.01574] over direct and **−.00697** [−.01984,+.00491] versus full explanations. The locked 183-topic test uses its own decision criterion. [Frozen 109 rankings](../results/analysis/explanation_rank_retention_109_predictions_20261212.json.gz) · [109 outcomes](../results/analysis/explanation_rank_retention_109_results_20261212.json.gz) · [Frozen 242 rankings](../results/analysis/explanation_rank_retention_242_predictions_20261212.json.gz) · [242 outcomes](../results/analysis/explanation_rank_retention_242_results_20261212.json.gz)

Going from direct to fully explained on 242 brings in fourteen judged positives and loses nineteen. Discounted admissions and departures together contribute **+.00751**. Moving the retained judged positives costs **.00935**. On 109 the corresponding contributions are **+.00378** and **+.00641**. The membership term is positive in both panels and the retained-position term changes sign. Fixing retained direct positions on 242 preserves all admitted and departing IDs and removes the largest negative term. Direct and explained membership differ on 84 of the 109 and 188 of the 242 questions.

All four arms use the shared saved scores. The two crossed rankings impose both the requested membership and exact retained positions on every question. An independent metric calculation reproduces 1,404 scores. Predictions were frozen in `30c02d5` before scoring. The replay adds zero neural calls, prompt tokens and GPU time. Its full scoring cost remains that of the sixty-document job, which produces both input lists.

```bash
python scripts/audit_explanation_rank_retention.py freeze --source "$ADMISSION_PREDICTIONS" \
  --output "$WORK/rank-retention-predictions.json.gz"
python scripts/audit_explanation_rank_retention.py score --predictions "$WORK/rank-retention-predictions.json.gz" \
  --data-root "$DATA_ROOT" --output "$WORK/rank-retention-results.json.gz"
```
