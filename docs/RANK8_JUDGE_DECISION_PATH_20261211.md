# Trace relevant candidates through the rank-eight judge

The fixed four-offer rank-eight test has 43 RETECO TRAIN questions where replacing the incumbent can add a judged positive. The existing excerpt audit groups these opportunities by whether an annotated event appears in the text sent to the model. The three existing 4B prompt variants make between three and seven beneficial replacements. This retrospective audit joins those frozen records and locates where each opportunity leaves the decision path. [Excerpt visibility](RANK8_EXCERPT_VISIBILITY_20261211.md) · [Frozen 4B comparisons](RETAINED_EVIDENCE_PAIR_20261211.md)

## Analysis fixed before the join

- Use the same 351 TRAIN questions, four offers and incumbent. Require exact agreement between document IDs in the two source bundles. Recompute decisions from the published two-order probabilities and reproduce all previously exported rankings. The experiment makes no new model calls and does no fitting.
- On a question with a benchmark-zero incumbent and a judged-positive offer, trace the best available evidence through the actual approval rule. Its mutually exclusive outcomes are that no positive wins in either presentation, at least one positive wins once but none wins both orders, a positive wins both orders but all such positives fail the average probability threshold, an approved positive loses to a different approved offer, or the selected offer is positive. Membership after the last stage is checked against the published evaluated rankings.
- Count these outcomes by the existing visible-event, event-outside-excerpt, and unannotated-event query groups. Weight each repairable question by its exact ideal rank-eight gain and report domain-equal contributions with all original queries in the denominator. Separately verify the realized helpful and harmful changes against the published evaluation. Report this as an attribution of the original system decisions. Any change to the gates or text shown requires its own matched comparison before adoption.

## Results

| 4B prompt | Positive wins neither order | Positive wins just one order | Agrees in both, below probability threshold | Approved positive loses selection | Positive selected |
| --- | ---: | ---: | ---: | ---: | ---: |
| Direct relevance | 21 | 12 | 0 | 3 | 7 |
| Relevance with retained excerpts | 18 | 17 | 0 | 2 | 6 |
| Added evidence with retained excerpts | 30 | 9 | 0 | 1 | 3 |

The direct relevance prompt loses **33 of 43** opportunities before candidate selection. In 21 questions, no judged positive wins even once. Another 12 have a positive win in one display order only. The remaining selection step misses three. Across all three prompts, no repairable question is blocked solely by the mean-probability threshold. Adding the retained excerpts shifts some questions from rejection in both orders to disagreement between orders. Asking explicitly for additional evidence increases the number rejected in both orders to 30. [Per-question decisions and domain-macro accounting](../results/analysis/rank8_judge_decision_path_20261211.json.gz)

The excerpt shows a grounded event for at least one relevant offer on 20 of these questions. With the direct prompt, nine of those questions still reach neither-order rejection, eight reach only one order, and three make a helpful swap. On six questions with grounded events outside the excerpt, five reach neither-order rejection and one makes a helpful swap. Released event grounding is unavailable for the other 17 questions. The visible-event group therefore identifies cases where literal access has already been achieved and the pairwise decision remains challenging.

In domain-macro nDCG units, the **.01259** fixed-offer ceiling for direct relevance splits into .00323 with neither order, .00417 with just one order, .00174 lost during selection, and .00345 realized by helpful edits. Two separate harmful edits cost **.00283**, leaving a net **+.00062**. The .00417 opportunity is calculated with relevance labels and excludes any new harms that a more permissive policy might cause. The paired display outcomes identify where to measure improvement when testing a replacement judgment.

An independent recomputation from the official TRAIN qrels and raw probabilities checks 1,053 rank-eight choices across the three prompts. The archive replay takes .20 CPU seconds and adds zero model calls, input tokens, GPU time or paid API charges.

The subsequent layout audit finds a preference for passage A among pairs that reverse their decision. Pooling both log scores under matched edit counts changes the choice among already approved candidates, with opposite effects on the two reserves. [Two-order outcomes and matched replay](RANK8_ORDER_AND_LABEL_20261211.md)

## Reproduction

```bash
python scripts/audit_rank8_judge_decision_path.py \
  --visibility results/analysis/rank8_excerpt_visibility_20261211.json.gz \
  --predictions results/analysis/retained_evidence_pair_pinned_predictions_20261211.json.gz \
  --evaluation results/analysis/retained_evidence_pair_pinned_results_20261211.json.gz \
  --output "$WORK/rank8-judge-decision-path.json.gz"
```
