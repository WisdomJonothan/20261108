# Spend eight extra explanations on candidates that could enter the top ten

The 242-topic width analysis attributes most of its gain to relevant documents entering the final ten. Earlier work selected extra explanations by how much they could change positions. Here the policy estimates whether an explanation can help a candidate enter, and whether that candidate appears more relevant than the documents that would leave. This is a decision about expensive assessment after cheap direct scoring. [242-topic admission evidence](READING_CONFIRMATION_20261212.md#wider-reading-brings-additional-positives-into-the-final-ranking) · [Earlier sensitivity rule](SELECTIVE_EXPLANATION_REPLAY_20261211.md)

## Locked comparison

- Use all sixty direct grades and the original fourteen explanations for each query. Reproduce the original position-aware reasoned and verified votes, fused ranking, and head rule. Select eight further documents only from the as-yet unexplained tail and outside this initial final ten. Preserve the same candidate pool and upstream votes. The 109 and 242 panels are discovery replays. Use the same policy without tuning on the support-disjoint 183-topic confirmation when its bank is available.
- For each eligible candidate hypothetically assign one grade unit above its direct score, clipped at three, and allow its verification flag. Keep all other available measurements unchanged. Recompute the native fusion, including the head rule. Assign zero if the candidate still misses the final ten. Otherwise collect the appearing and departing document sets and their DCG discounts. Give each appearing document its new discount times its original direct grade divided by three, and subtract each departing document's old discount times its direct grade divided by three. Use this estimated change in membership value to prioritize the eight additional calls. Tie by direct grade and then original candidate order. All simulated selection inputs are available at this stage of inference.
- Compare identical eight-extra-call allocations by original tail order, highest direct grade, and estimated admission discount unweighted by grades or displaced documents. For the last control, use the sum of the new discounts for admitted candidates in the same simulation and use the same tie break. Recompute each actual final ranking using only the revealed real grades and their quote flags. Direct sixty, direct sixty with original fourteen explanations, and full sixty explanations provide fixed reference points. The full output and its token count must reproduce exactly.
- Compare estimated membership value against admission discount on the 183 as the primary test. Require at least +.003 nDCG@10 with a positive shared-support paired 95% lower bound, at least the point score of the other same-budget controls and both cheap baselines, and a lower confidence bound of at least −.003 against full explanations. Report all effects on both discovery panels and the held-out panel, using domain-macro scoring, judged admissions and departures, retained-positive position changes and annotated step coverage. Freeze all selections and rankings before reading labels for this comparison. Official dev and test remain outside the study.
- Each restricted arm accounts for 60 direct ratings and 22 explanations with their follow-up ratings, for 104 logical calls per query. This is a replay of the same bank. Report unpadded prompt token counts and the separately measured full job cost. Physical latency and memory for a selective schedule require a fresh run. Replay adds no neural inference or paid API calls.

## Discovery on the finished 109 and 242 TRAIN panels

| Explanation policy after 60 direct grades | Calls per query | 109-query macro nDCG@10 | 242-query macro nDCG@10 |
| --- | ---: | ---: | ---: |
| Direct grades only | 60 | .28630 | **.29251** |
| Original 14 | 88 | .29476 | .28050 |
| Original 14 plus eight in shortlist order | 104 | .29597 | .28827 |
| Original 14 plus eight by direct grade | 104 | .29613 | .28333 |
| Original 14 plus eight by simulated admission discount | 104 | .29613 | .28333 |
| Original 14 plus eight by estimated net membership value | 104 | .29545 | .28104 |
| All 60 | 180 | .29650 | .29066 |

Compared with simulated admission discount, estimated net value changes the result by **−.00068** [−.00243,+.00075] on 109 and **−.00230** [−.00712,+.00003] on 242. The selectors change their extra explanation sets on 44 and 74 questions, respectively. Admission discount selects a different set from direct grade on 11 and 29 questions. Their nDCG scores are equal on every question in both panels, even though three and two final orders differ.

On 242, explaining eight more documents in shortlist order improves over the original fourteen by **+.00778** [+.00684,+.00933]. Omitting the single IOTA question lowers the domain-macro difference to **+.00047**. The new documents include **51** judged positives versus **57** under estimated net membership value. The shortlist rule admits two judged positives and drops zero. The estimated-value rule admits three and drops three. Their discounted net membership terms are **+.00800** and **+.00124**, respectively. The simple policy recovers about **77%** of the observed gap from fourteen to all explanations. The direct-only reference remains the highest observed score on these questions. The new 183-topic comparison follows the earlier frozen criteria. [109 predictions](../results/analysis/explanation_admission_budget_109_predictions_20261212.json.gz) · [109 scores](../results/analysis/explanation_admission_budget_109_results_20261212.json.gz) · [242 predictions](../results/analysis/explanation_admission_budget_242_predictions_20261212.json.gz) · [242 scores](../results/analysis/explanation_admission_budget_242_results_20261212.json.gz)

The eight-extra selectors use 104 logical calls and 68,355–68,689 input tokens per question on the 242 cohort in the replay. The complete bank uses 180 calls and 119,903 input tokens. The cost of the isolated selective schedule remains unmeasured. The eligibility simulation changes no measured scores. An independent computation reproduces all 2,457 nDCG scores in the two panels, and the shared helper reproduces every rank in the earlier 109-topic experiment. The predictions were frozen in `1f89d42` before this label join.

```bash
python scripts/audit_explanation_admission_budget.py freeze --source "$FULL_PREDICTIONS" \
  --output "$WORK/admission-predictions.json.gz"
python scripts/audit_explanation_admission_budget.py score --predictions "$WORK/admission-predictions.json.gz" \
  --data-root "$DATA_ROOT" --output "$WORK/admission-results.json.gz"
```
