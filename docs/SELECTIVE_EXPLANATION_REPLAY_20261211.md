# Allocate fourteen explanations by their possible effect on the final ten

The completed width experiment spends 92 GPU seconds per query to generate and grade explanations for sixty documents. Its point gain over the fourteen-document prefix is .00072. A separate trace finds relevant candidates both with visible events and with events available in other windows. This comparison retains broad direct evidence scores and limits the expensive explanation and regrading stages. It tests whether a ranking-based rule can choose which documents need additional assessment. [Measured reading width and effect](EVIDENCE_READING_WIDTH_20261211.md#completed-109-query-three-pass-comparison) · [Earlier fixed budget reallocation](GRADE_BUDGET_REALLOCATION_20261211.md)

## Comparison locked before scoring the new rankings

- Use the complete 109-query TRAIN three-pass archive. Preserve all 60 candidates, both upstream votes, the ordinal grades, quote flags and exact prompt lengths. Every restricted arm sees the same 60 direct scores and may reveal exactly 14 already measured explanations and follow-up grades. Construct selections with direct scores alone. Use the known fourteen-document prefix, the highest 14 candidates in the direct evidence ballot, the 14 closest to the direct ballot's ten-document cutoff, and the ranking-sensitivity rule below. The observed score-based prefix, membership and width baselines are already known on this discovery set.
- To estimate the sensitivity of a candidate, change just its direct ordinal grade up or down by one rubric level, clipped to [0, 3]. Hold the original direct normalization reference mean and variance fixed in this simulation. Recompute the direct-only consensus with both evidence ballots reflecting the hypothetical grade. Record the larger of the two possible changes in discounted positions. For two orders, this change is half the sum of absolute differences in each candidate's DCG discounts, with zero outside the ten. It is the maximum absolute DCG change over binary label assignments on the two orders. Select the 14 candidates with the largest such values and break ties by the original direct evidence ballot. The sensitivity comparison itself uses no labels or new explanation outputs.
- In each restricted run, the reasoned ballot uses follow-up grades for selected candidates and direct grades for the rest. The verified ballot additionally requires a matching quote, and uses the direct grade when one is absent. Apply the unchanged discounted-position prior, normalizing each ballot on the original fourteen as above. Fuse the four votes with RRF60. Apply the original verified rank-one exchange only when the two relevant grades are available from the selected documents. The all-direct baseline uses no verified exchange and the all-explanation baseline must reproduce the published full run.
- Save all rankings before joining TRAIN relevance judgments and step labels. Report domain-macro nDCG@10 and paired shared-support intervals, membership and position effects, and the exact logical and input-token workload by policy. The 14-explanation arms use 60 direct ratings, 14 generations and 14 follow-up grades per query. These exact counts come from a score replay. Wall time, throughput and peak memory for those restricted policies require a physical run. Report the measured clocks of the prior fourteen- and sixty-document runs separately.
- Advance the sensitivity policy to a disjoint confirmatory experiment only if its gain is at least +.005 over the fixed-prefix fourteen-explanation rule with a positive lower paired bound, it beats the two simpler fourteen-explanation selections, and its point estimate is at least the full sixty-document three-pass reference. The studies that produced the archive and this comparison are all TRAIN-side. The competition and independent-corpus scores remain distinct.

## Results

| Explain after directly grading 60 | Explanations / query | Logical calls / query | Nonpadding input tokens / query | Domain-macro nDCG@10 |
| --- | ---: | ---: | ---: | ---: |
| None | 0 | 60 | 40,750 | .28630 |
| The original 14 | 14 | 88 | 60,664 | .29476 |
| Highest direct ballot positions | 14 | 88 | 60,780 | .29470 |
| Closest to the direct ballot cutoff | 14 | 88 | 60,622 | .28788 |
| Largest possible discounted rank changes | 14 | 88 | 60,433 | .28997 |
| All 60 | 60 | 180 | 125,393 | .29650 |

The sensitivity rule gains +.00366 over the direct-only control and loses **.00480** [−.01964, +.00944] against the fixed prefix. It replaces 539 of the 1,526 original explanation slots. Relative to the fixed prefix, the same number of judged positives enter and leave. Discounted membership costs **.00137** and the movement of retained positives costs **.00342**. This selector falls below the advancement rule. Merely being able to change the top ten under one plausible grade adjustment does not identify where explanations are most beneficial. [Frozen selected document IDs, rankings and costs](../results/analysis/selective_explanation_replay_predictions_20261211.json.gz) · [Scores and paired rank attribution](../results/analysis/selective_explanation_replay_results_20261211.json.gz)

The original fourteen-explanation prefix retains **83%** of the observed point improvement of the full three-pass path over scoring sixty directly. Its difference against the full path is **−.00174** [−.00504, +.00114]. This outcome uses **51% fewer logical calls** and **52% fewer input tokens** in the replay. For deployment, the original physical fourteen-document system by itself scores .29541 on this reserve, with only 42 logical calls and 29,445 input tokens per query. The restricted explanation workload retains broad direct grades and has a distinct cost profile. Physical timing for the restricted workload is pending. [Physical fourteen- and sixty-document comparison](EVIDENCE_READING_WIDTH_20261211.md#completed-109-query-three-pass-comparison)

Freezing and scoring take .95 and .28 CPU seconds. A second binary nDCG calculation reproduces all 654 query-policy scores. This replay adds zero model calls, input tokens, GPU time or paid API cost.

```bash
python scripts/audit_selective_explanation_replay.py freeze \
  --source results/analysis/evidence_reading_width_109_three_pass_predictions_20261211.json.gz \
  --output "$WORK/selective-explanation-ranks.json.gz"
python scripts/audit_selective_explanation_replay.py score --predictions "$WORK/selective-explanation-ranks.json.gz" \
  --data-root "$DATA_ROOT" --output "$WORK/selective-explanation-results.json.gz"
```
