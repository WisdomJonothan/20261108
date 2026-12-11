# Admit the same documents while preserving absolute ranks

Removing inherited position credit from both evidence ballots increased discounted positive membership on two 14-read RETECO cohorts, while the movement of retained positives reduced their final scores. This descriptive follow-up asks how much loss comes from moving those retained documents and how much comes from where the same newly admitted documents land. The two complete cohorts are the previously scored 186 and 155 TRAIN questions. [Published three-pass comparison](CROSSED_BALLOTS_THREE_PASS_20261211.md)

## Frozen comparison

- Use the original top ten and the same prior-free challenger top ten from the previous comparison. The latter determines exactly which IDs enter and leave. In the new ranking all surviving documents keep their original absolute positions. Fill the vacated positions from first to last in the order in which entrants appear in the challenger ranking. This rule uses neither qrels nor an extra model. The final head decision is already present in the input rankings.
- Compare the frozen placement rule with both input rankings. Their fixed-membership comparison isolates the combined effect of mover and entrant positions. Attribute both effects relative to the same original list, using the official binary DCG discount and normalization. Count retained positives crossing the top-three boundary. As a diagnostic upper bound, assign judged positive entrants to the highest vacated positions while leaving the survivors fixed.
- Report the full 186 and 155 separately, with domain-equal nDCG@10 and paired shared-support intervals. The cohorts and the prior-free variant were selected based on the published ablation, so treat the result as follow-up evidence. For a new-cohort checkpoint, require the placement rule to beat the original on both splits, gain at least .005 in one, and have a positive paired lower bound on the 155. The 109- and 242-question experiments and official dev remain outside this comparison.

## Reproduction

```bash
SOURCE=results/analysis/crossed_three_pass_ballots_predictions_20261211.json.gz
python scripts/audit_vacated_rank_placement.py freeze --input "$SOURCE" \
  --output "$WORK/vacated-rank-predictions.json.gz"
python scripts/audit_vacated_rank_placement.py score --input "$SOURCE" \
  --predictions "$WORK/vacated-rank-predictions.json.gz" --data-root "$DATA_ROOT" \
  --output "$WORK/vacated-rank-results.json.gz"
```
