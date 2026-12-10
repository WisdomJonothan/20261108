# Does an evidence score change survive consensus?

An evidence grader can rank a useful document higher while the final consensus leaves it outside the top ten. A promotion that survives can also move or displace other documents. Prior single swaps edited the final ranking directly. Here the intervention edits an upstream evidence list, then runs the maintained consensus and rank-one check again. The same edit space supports an oracle accounting and a comparison of two label-free decision rules. [Prior final-list swaps](PAIRED_MEMBERSHIP_20261127.md) · [Maintained ranking rule](EVIDENCE_REASONER_20261125.md#let-two-scorers-justify-a-change-at-rank-one)

## Protocol frozen before this experiment

- Use the archived 155-, 109-, and 242-question RETECO TRAIN panels with disjoint query IDs and all four original votes. Reconstruct the final ten for each question before fitting. Both evidence votes have grades for the same 14 documents. Fixed inputs and candidates are the same for all policies. These panels have appeared in previous project experiments.
- Promote one of the 14 graded documents to an earlier position in the reasoned vote, verified vote, or both, preserving the relative order of the other documents in each edited vote. For the coupled edit, use the same position in both votes and leave a vote alone if it already ranks the document at or above that position. Shorten each edited vote to ten. Keep the two other votes fixed, rerun RRF at 60 and the original verified rank-one exchange, and keep actions that raise the selected document in the final output. Exhaust the ten destination indices. Use no change as an available action and avoid duplicate final orders for the same proposed document.
- Measure the best possible gain in official binary nDCG@10 under each fixed action set. Separately report the chance that a known positive outside the original final ten can enter with one vote or two, and the ceiling for a direct promotion of the same graded documents in the final ten. Compute the ideal order using all 14 graded documents plus every original final document as a wider reference.
- For a deployable replay, fit one fixed logistic model on the other training domains in each holdout. Use four rank contributions, evidence-grade presence, direct and reasoned grades, and quote verification. Weight domains equally and give each query equal training weight within its domain. Use the same degree of regularization for all fits. Fit once per domain. Both decision rules use the same model and candidate actions. The paired rule values the proposed document against the document originally at its resulting position, multiplied by the change in its rank discount. The full-list rule values every discounted position that changes. Either rule abstains when its largest estimated gain is nonpositive. Evaluate coupled edits as the primary comparison and individual edits as secondary checks. Freeze predicted orders before scoring them.
- Report fixed domain-macro scores, paired within-domain and domain-resampling intervals, net gain from entering and departing positives, gain from position shifts of retained positives, and the three panel outcomes. Advancement requires a positive full-list-minus-pair difference with a positive within-domain interval lower bound, plus positive full-list-minus-current change on each of the three panels. Official dev and independent benchmarks are outside this experiment.
- Record CPU fitting and inference time, allocations used by the replay, and incremental model calls and tokens. All evidence grades and ranking signals come from archived inference. Earlier model compute remains part of any deployed pipeline.

The result also reports a primary-contrast sensitivity interval with training questions clustered by shared positive document or topic family within each domain. The advancement criterion above is unchanged.

## Results on 506 RETECO TRAIN questions

| Fixed vote edit | Paired local objective | Full output objective |
| --- | ---: | ---: |
| Current final rank | .28712 | .28712 |
| Reasoned vote | .28828 | .29170 |
| Verified vote | .28798 | .29088 |
| Both evidence votes | .28687 | **.29242** |

With both votes editable, valuing the full output improves by **+.00555** over valuing the pair, with a within-domain paired 95% interval **[+.00092, +.01215]** and a shared-positive/topic-family interval **[+.00083, +.01279]**. The change against the current final rank is **+.00530** [−.00062, +.01288]. The fixed full-list changes on the 155-, 109- and 242-question panels are **+.00334**, **−.00096** and **+.01025**. It passes the comparison against the matched pair policy and fails the prespecified requirement to improve over the current rank on all three panels.

The two objectives have almost identical net contribution from positives entering and leaving the top ten, **+.00233** for the pair objective and **+.00230** for the full-list objective. The difference comes from the positions of positives that stay in the ten. That term is **−.00258** under the pair objective and **+.00299** under the full-list objective. The same calibration makes both decisions. [Frozen ranks and fit counts](../results/analysis/consensus_promotion_predictions_20261211.json.gz) · [Per-query scores, attribution and uncertainty](../results/analysis/consensus_promotion_results_20261211.json.gz)

Ideal decisions on the same actions reach **.30696** with the reasoned vote, **.30665** with the verified vote, **.34152** with the two votes together, and **.45643** with a direct single-document promotion in the final list. Under the two-vote intervention, 76 of the 80 graded positives outside the final list can enter at some position, versus 42 when at most one vote can change. These ceilings use official training judgments to choose the action. Their difference measures the ranking freedom the consensus permits around its current output.

After seeing that difference, we matched final-list promotions to the exact document and destination reachable through the two-vote edit, preserving the other documents' relative order. This lowers the direct-edit ceiling from .45643 to **.33651**. Rebuilding consensus at those attainable destinations gives .34152. Of the 76 entering positives, **57 reach only rank 9 or 10**, and **4 can reach ranks 1–5**. Thus the loss of opportunity in this action set comes chiefly from where the positive can enter. This follow-up is exploratory and uses the same frozen inputs. [Matched ceilings and per-document ranks](../results/analysis/consensus_promotion_results_20261211.json.gz)

The 13 CPU fits total **0.83 seconds**. Replaying all six fitted policies takes **6.92 seconds** across the 506 questions, equivalent to **13.68 ms per question**, **73.10 questions per CPU-second**, or **13.68 CPU seconds per thousand questions** for the six policies together. The whole process peaks at **528 MiB** of working set. The replay adds zero neural model calls, zero input tokens, zero GPU time and zero paid API cost. It uses the precomputed evidence grades and rankings.

## Reproduction

```bash
python scripts/audit_consensus_promotion.py --step predict --archive-dir results/analysis \
    --data-root "$data" --predictions "$work/promotion-predictions.json.gz"
python scripts/audit_consensus_promotion.py --step evaluate --archive-dir results/analysis \
    --data-root "$data" --predictions "$work/promotion-predictions.json.gz" \
    --output "$work/promotion-results.json.gz"
```

A separate scorer reproduced the 3,542 nDCG values and their membership-plus-position decompositions. Repeating the fit reproduced all seven rankings and decision scores for every question.
