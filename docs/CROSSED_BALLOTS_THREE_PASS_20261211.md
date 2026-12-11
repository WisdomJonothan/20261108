# Test one prior-free evidence vote with the maintained three-pass reader

Using one direct-grade-only ballot and one ballot with the inherited position term gained .01447 on the exploratory 109-question reserve. Its shared-support interval crosses zero. The aligned 242-question direct confirmation is queued. This experiment tests the same principle on the already archived full evidence reader, at its original fourteen-document budget. [Direct ballot assessment](WIDE_READER_POSITION_PRIOR_20261211.md)

## Frozen comparison

- Use the archived 186- and 155-question TRAIN cohorts with both evidence views and their original fourteen assessments. Require disjoint query IDs from each other and from both reading-width reserves. Reproduce every original ballot and final ranking before changing the scoring rule. Retain the original document identities, standardized log-discount prior, two upstream votes, RRF offset 60, and verified head rule. The scoring variants reuse the exact original grade values and quote flags.
- In the four core cells, independently allow the reasoned and verified ballot to include or omit the position prior. Keep the meaning of each grade fixed. In the secondary direct-grade controls, replace the reasoned grade with the archived direct grade, with and without the same prior. Keep the original verified ballot in both direct-grade controls. Break ties in the original assessed-document order. The primary comparison drops the prior from the reasoned ballot and retains it in the verified ballot.
- Observe judged positive membership, retained-positive rank changes and annotated evidence-step changes, as well as each ballot's standalone score. Freeze predictions before joining TRAIN qrels. Report domain-macro nDCG@10 and paired confidence intervals by shared positive document or query family. To advance the primary rule, require improvement in both cohorts, at least +.005 in one cohort, and a positive shared-support lower bound on the 155. Include the original 65-question exact-reference subset as a secondary check. Neither pending reading-width cohort nor official dev/test contributes to this decision.
- The comparison adds no new inference. Record replay time and reuse the measured historical costs of the fourteen-document reader. A grade may improve the consensus through changed positions or membership, so report both pieces even when overall gains are small.

## Results

The original ballot and final order replay for every question. The first two columns cover all 341 distinct questions and share no query IDs with the 109- or 242-question reading-width reserves. The original 65-question exact-reference check is a subset of the 186. All columns report domain-macro nDCG@10 within the stated cohort.

| Four-vote rule | 186 holdout | 155 confirmation | 65 exact-reference subset |
| --- | ---: | ---: | ---: |
| Original | .33821 | .32381 | .33558 |
| Remove position term from reasoned vote | .33530 | .32322 | .33938 |
| Remove position term from verified vote | .33926 | .32352 | .33975 |
| Remove position term from both evidence votes | .33494 | .32313 | .33914 |
| Substitute direct grade with the position term in reasoned vote | .33585 | .32251 | .34028 |
| Substitute direct grade without the position term in reasoned vote | .32738 | .32766 | .32997 |

Dropping position credit from the reasoned vote changes the original score by **−.00291** [−.01186, +.00591] on the 186 and **−.00059** [−.00944, +.00803] on the 155. Its secondary 65-question effect is +.00380 [−.00365, +.01277]. The primary rule fails the frozen advancement threshold. Direct grading without the position term changes signs across the two complete cohorts, with −.01083 [−.02169, −.00139] and +.00385 [−.00832, +.01752] relative to the maintained full rule. The paired intervals cluster by shared support or question family. [Six frozen candidate rankings](../results/analysis/crossed_three_pass_ballots_predictions_20261211.json.gz) · [Cohort outcomes](../results/analysis/crossed_three_pass_ballots_results_20261211.json.gz)

Removing both position terms admits six judged positives and displaces two on the 186. Discounted membership contributes **+.00154**, and changes to retained positives contribute **−.00481**. On the 155 the corresponding changes are +.00024 and −.00091. The inherited position term helps preserve the older ordering when the proof reader assesses fourteen documents. The direct-only wide-reader signal motivates its separate same-width confirmation.

A follow-up fixes the same admitted documents and holds survivors in their original absolute positions. The improvement over the challenger comes predominantly from keeping the survivors in position. The grade-informed ceiling for reordering those entrants among the vacated positions is small on both cohorts. [Matched placement results](VACATED_RANK_PLACEMENT_20261211.md)

The CPU replay, including the archive integrity checks, takes 0.55 seconds. The scoring and resampling step takes 1.61 seconds including its own file checks. The current comparison adds zero model calls, input tokens, GPU time or paid API charges. A separate calculation reproduced 2,436 nDCG values, including the 65-question subset, and verified the exclusion of both reading-width cohorts. [Original proof-reader costs](OFFICIAL_INFERENCE_COST_20261203.md)

## Reproduction

```bash
python scripts/audit_crossed_three_pass_ballots.py freeze --archive results/analysis \
  --output "$WORK/crossed-three-pass-predictions.json.gz"
python scripts/audit_crossed_three_pass_ballots.py score --archive results/analysis \
  --data-root "$DATA_ROOT" --predictions "$WORK/crossed-three-pass-predictions.json.gz" \
  --output "$WORK/crossed-three-pass-results.json.gz"
```
