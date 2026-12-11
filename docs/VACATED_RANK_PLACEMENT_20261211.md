# Admit the same documents while preserving absolute ranks

Removing inherited position credit from both evidence ballots increased discounted positive membership on two 14-read RETECO cohorts, while the movement of retained positives reduced their final scores. This descriptive follow-up asks how much loss comes from moving those retained documents and how much comes from where the same newly admitted documents land. The two complete cohorts are the previously scored 186 and 155 TRAIN questions. [Published three-pass comparison](CROSSED_BALLOTS_THREE_PASS_20261211.md)

## Frozen comparison

- Use the original top ten and the same prior-free challenger top ten from the previous comparison. The latter determines exactly which IDs enter and leave. In the new ranking all surviving documents keep their original absolute positions. Fill the vacated positions from first to last in the order in which entrants appear in the challenger ranking. This rule uses neither qrels nor an extra model. The final head decision is already present in the input rankings.
- Compare the frozen placement rule with both input rankings. Their fixed-membership comparison isolates the combined effect of mover and entrant positions. Attribute both effects relative to the same original list, using the official binary DCG discount and normalization. Count retained positives crossing the top-three boundary. As a diagnostic upper bound, assign judged positive entrants to the highest vacated positions while leaving the survivors fixed.
- Report the full 186 and 155 separately, with domain-equal nDCG@10 and paired shared-support intervals. The cohorts and the prior-free variant were selected based on the published ablation, so treat the result as follow-up evidence. For a new-cohort checkpoint, require the placement rule to beat the original on both splits, gain at least .005 in one, and have a positive paired lower bound on the 155. The 109- and 242-question experiments and official dev remain outside this comparison.

## Results

| Domain-macro nDCG@10 | 186 questions, 13 domains | 155 questions, 12 domains |
| --- | ---: | ---: |
| Original | .33821 | .32381 |
| Prior-free challenger, unrestricted placement | .33494 | .32313 |
| Same challenger members, survivors in their original positions | .33990 | .32421 |
| Oracle entrant order within the same vacated positions | .34000 | .32421 |

The challenger changes which documents appear in the top ten on 107 and 72 questions. With those admissions fixed, preserving survivor positions gains **+.00496** [−.00731, +.01771] and **+.00108** [−.00785, +.01066] over the challenger. Relative to the original ranking, the resulting gains are **+.00169** [−.00154, +.00488] and **+.00040** [−.00575, +.00585]. The fixed-placement rule falls short of the advancement criterion. [Frozen rankings](../results/analysis/vacated_rank_placement_predictions_20261211.json.gz) · [Per-query scores and intervals](../results/analysis/vacated_rank_placement_results_20261211.json.gz)

In the first cohort, moving retained positives costs .00481 of the .00496 gap; entrant placement accounts for .00015. In the second cohort, the corresponding costs are .00091 and .00017. Across both cohorts, 36 retained positives fall out of the top three and 22 enter it. No judged positive entrant reaches the top three under either placement rule. The oracle can add only **.00009** and **.00000** over the frozen placement. Within this intervention, improving which documents are admitted offers a more substantial opportunity than choosing among the slots already vacated. This finding concerns the fourteen-document three-pass reader; the wide direct and wide citation-based readers have separate fixed tests.

The archive replay takes .03 CPU seconds and scoring .69 seconds. This follow-up adds zero model calls, input tokens, GPU time or paid API charges. An independent recomputation verifies all 1,364 per-query scores and enumerates all 417 entrant permutations over the vacated positions.

## Reproduction

```bash
SOURCE=results/analysis/crossed_three_pass_ballots_predictions_20261211.json.gz
python scripts/audit_vacated_rank_placement.py freeze --input "$SOURCE" \
  --output "$WORK/vacated-rank-predictions.json.gz"
python scripts/audit_vacated_rank_placement.py score --input "$SOURCE" \
  --predictions "$WORK/vacated-rank-predictions.json.gz" --data-root "$DATA_ROOT" \
  --output "$WORK/vacated-rank-results.json.gz"
```
