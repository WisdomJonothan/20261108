# Allocate costly evidence reading by its expected contribution to the final ten

The 242-topic study attributes nearly all the benefit of widening three-pass evidence reading to relevant documents entering the final ten. Use the new, support-disjoint cohort to ask whether that benefit can be concentrated on a subset of questions. Fit one rule to discounted membership gains and another to total nDCG gains. Both have the same inputs, model capacity and reading budget. Keep the registered 183-topic full-width comparison separate and unchanged. [Admission results](READING_CONFIRMATION_20261212.md#wider-reading-brings-additional-positives-into-the-final-ranking) · [Independent native cohort protocol](SUPPORT_DISJOINT_WIDTH_20261212.md)

## Protocol before confirmation grades or relevance outcomes

- Fit on all 351 earlier TRAIN topics, from the completed 109 and 242 three-pass width studies. Give each domain equal weight and each topic within its domain equal weight. Reuse the exact former 14-to-60 changes in scores and membership. The evaluation cohort excludes every topic family or judged-positive component shared with either fit cohort.
- Use six query-level variables available after fourteen assessments: the number of pointwise votes outside the fourteen, agreement of the two fixed upstream lists at five, the number of results outside the scored fourteen in their current fusion, the count of verified grades at least two, the dispersion of verified-or-direct grades, and overlap at ten between the two evidence votes. Standardize with fitting data only. Fit two ridge models with penalty one in the domain-weighted mean squared error, an unpenalized intercept, and identical standardization. The membership target subtracts the discounted loss of departing relevant documents from the discounted gain of admissions. The total target is the full nDCG difference. Neither model sees held-out judgment labels or reader grades beyond document fourteen.
- For each domain extend to sixty on the top floor(n/3) questions by the selected model score. Read fourteen on the remainder. Break ties by query ID. Compare the membership model to an identical regression on total nDCG and to selecting by how many documents in the pointwise vote were left unread. Report uniform selection at the exact domain quota in expectation. Also report fixed 14, 30 and 60 reading. The policy sees only the fourteen-document result even when all sixty scores are available for the replay. Freeze allocations before joining the confirmation qrels.
- Advance only if the membership rule improves over the unread-count rule by at least +.003 in official domain-macro nDCG@10 with a positive shared-support paired 95% lower bound. Require at least the point score of both the total model and fixed 30, and no more input tokens than fixed 30 in executable accounting. Keep official dev/test outside the fit and confirmation. The logical counts in the replay include all actual stages that would be triggered by the policy. Measure a physical adaptive schedule separately if a variant advances.

## Frozen fit

Both models completed on 351 discovery questions across 13 domains. The variable counting ungraded documents in the narrow final list is zero throughout the fitting data and receives weight zero. The other fitted coefficients and normalizations are frozen before the new cohort has outcomes. Their fitted coefficient cosine is .9986. Under the per-domain quotas, all three selective arms widen exactly **60 of 183** questions and account for **87.25** logical model calls per question on average. Fixed reading of thirty accounts for 90 calls. The confirmation compares their actual selected questions and budgets. [Fitted coefficients and source hashes](../results/analysis/expected_membership_width_fit_20261212.json.gz)

```bash
python scripts/audit_width_allocation.py fit --archive-dir results/analysis \
  --lock "$WORK.lock.json.gz" --output "$WORK/width-model.json.gz"
python scripts/audit_width_allocation.py freeze --predictions "$WORK/predictions.json.gz" \
  --fit "$WORK/width-model.json.gz" --output "$WORK/allocations.json.gz"
python scripts/audit_width_allocation.py score --predictions "$WORK/predictions.json.gz" \
  --choices "$WORK/allocations.json.gz" --results "$WORK/results.json.gz" \
  --data-root "$DATA_ROOT" --output "$WORK/allocation-results.json.gz"
```
