# Read two more outsiders while preserving the original results as fallbacks

The maintained evidence grader spends ten of fourteen assessments on documents already selected by the upstream system. Wider grading has previously increased the candidate ceiling while leaving ranking gains small. This test holds the number of expensive grades at fourteen and lets two incumbent documents retain their upstream votes without spending an evidence grade on them. The two freed assessments go to outsiders. This tests whether access to more proof candidates helps when the ranker can still preserve ungraded incumbents. [Original grading budget](EVIDENCE_REASONER_20261125.md) · [Candidate-scope diagnostic](PROMOTION_CANDIDATE_SCOPE_20261211.md)

## Frozen comparison

- Use the 186 archived native holdouts with complete evidence scores for the original 14 and eight extra documents, and the disjoint 155 TRAIN confirmation questions with original 14 and four DiVeR extra grades. The original Qwen3-4B-Instruct-2507 scores and quote verification remain frozen. On the 186 choose the first additional candidate from each of the two original tiers. On the 155 choose the first two archived DiVeR proposals in manifest order. Keep the source difference visible and report results separately. No official dev or test qrels participate.
- Reproduce the original reasoned and verified evidence votes from their scores, the two upstream votes and the selected head rule. For the treatment comparison every ranking can draw from the same 16 evidence candidates plus the unchanged upstream votes. The 14-original control retains all original grades and leaves the two extras ungraded. The tail arm forgoes grading the two deepest incumbents. The agreement arm chooses among incumbent positions 4–10, preferring those present in both upstream top tens, then the smallest position difference, then the later position. Read both extra candidates in each reallocation. All arms have exactly 14 graded documents. Grade allocation sees only original ranks, never the withheld grades or qrels.
- Standardize the prior using the original 14 positions and keep that scale fixed. Standardize the reasoned and verified values using only the common original grades present in all three allocation arms. Use those common scales for every variant. An ungraded document receives its original rank prior in the evidence votes, equivalent to a zero standardized evidence adjustment. It retains its other votes. Preserve the 50:50 evidence blend, four-vote reciprocal rank fusion at 60 and verified 0.5 head check. The head check uses only assessed documents. To isolate the fallback, add a tail arm that has the same grades and vote contributions but filters the two ungraded incumbents from the final fused list. Fall back to the remaining eligible evidence candidates in their original order if required to fill ten.
- Compare agreement versus the original-allocation control as primary. Compare tail versus the same control, agreement versus tail, and retaining versus filtering ungraded incumbents. Score judged-positive entries and exits, step coverage, raw and macro counts, and per-query candidate ceilings that separate the 14 assessed documents from all eligible documents. Freeze all predictions and inputs before joining judgments. Report native paired intervals clustered by positive document or query family. Advance only if agreement improves over the original allocation in both populations, reaches +.005 on at least one, and the lower paired interval bound on the 155 is positive. Independent transfer requires the same grade count and fixed policy on a separately locked corpus.
- The replay adds no new model runs. All arms use 14 document assessments in the deployed budget, each with direct grading, generation and grading after generation. The cached archives record device time for their original scoring jobs. Do not attribute new latency or token savings to the replay without comparing live input batches.

## Same-question source crossing

After observing different fallback effects on the two cohorts, freeze a diagnostic on the same 186 holdout questions. Replace just the two additional within-tier documents with the first two of the four archived DiVeR offers. All have existing scores from the same proof grader. Keep the old fourteen candidates, calibration set, upstream score votes and ungraded tail identities fixed. Measure the retain-minus-filter effect with each pair of extras and their paired interaction. This comparison isolates the source plus document identities of the two extra reads on the original holdout questions. It is an exploratory comparison on previously used questions. [Original DiVeR contender archives](TEMPORAL_CONFLICT_RERANKING_20261126.md)

## Fixed-budget results

All scores are 13-domain macro nDCG@10 on RETECO TRAIN partitions. The archived order replayed exactly for all 341 questions. The original-allocation control scores the original 14 documents under the shared calibration and expanded eligibility used by the other arms. The oracle gives every judged relevant candidate the best possible rank within the indicated pool.

| Partition | Archived ranking | Original allocation | Reallocate from tail | Reallocate by agreement | Reallocate from tail and filter | Oracle over eligible pool |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 186 holdout | .33821 | .33903 | .34093 | .34101 | .33363 | .58485 |
| 155 disjoint confirmation | .32381 | .32254 | .32183 | .32344 | .32651 | .53180 |
| 65 with the exact archived reference model, diagnostic subset of the 186 | .33558 | .33717 | .34470 | .34608 | .33749 | .57495 |

The primary agreement rule gained **+.00197** on the 186 and **+.00090** on the 155 compared with the original allocation. Shared-support paired 95% intervals were [−.00399, +.00877] and [−.00477, +.00740], respectively. The rule stayed below the frozen advancement threshold. The 65-question subset was +.00891 [−.00186, +.02286]. Moving two grades from the tail to outsiders reduced the 14-graded-document oracle from .55238 to .53974 and from .52618 to .51679. The assessed set lost some judged positives when it traded incumbent reads for outsider reads.

Keeping the two ungraded incumbents eligible, compared with filtering the same documents after fusion, was **+.00729** [+.00075, +.01451] on the 186 and **−.00468** [−.00924, −.00037] on the 155. On the 186, relative to the archived ranking, allowing fallback reduced judged-positive departures from 22 to nine. On the 155, filtering brought in nine positives versus four with fallback, with five versus four departures. These are individual contrast intervals. The simultaneous 95% intervals include zero for both cohorts.

## Same-question results

On the same 186 questions, keeping the ungraded incumbents yielded **+.00767** [+.00068, +.01528] with DiVeR additions, close to **+.00729** with the original tier additions. The paired tier-minus-DiVeR interaction was **−.00037** [−.00328, +.00254]. The two extra candidates contained 13 judged positives for the original tiers and 11 for DiVeR. Changing the source and identity of the two extra reads on these questions left the fallback effect broadly similar. This points toward testing the quality of the incumbents and their alternatives on the same question when deciding whether to keep or replace a result. The across-cohort reversal remains an empirical difference between the two populations.

## Reproduction and cost

The two replays used cached judgments and added zero inference calls, prompt tokens, GPU time or API charges. Freeze and scoring wall times in one local CPU run were 0.59 and 1.09 seconds for the budget comparison and 0.50 and 0.45 seconds for the source crossing. The deployable comparison holds the number of assessments at 14 per question, with one direct grade, one generation and one grade after generation per assessed document. See the existing [competition inference cost ledger](OFFICIAL_INFERENCE_COST_20261203.md) for measured historical usage, throughput and memory.

Set `DATA_ROOT` to the official corpus directory using the shell and run from the repository root. Use fresh output paths for a reproduction. The frozen rankings and paired results are linked below.

```bash
python scripts/audit_grade_budget_reallocation.py freeze --archive-dir results/analysis --output /tmp/reallocation-predictions.json.gz
python scripts/audit_grade_budget_reallocation.py score --archive-dir results/analysis --data-root "$DATA_ROOT" --predictions /tmp/reallocation-predictions.json.gz --output /tmp/reallocation-results.json.gz
python scripts/audit_grade_budget_reallocation.py freeze-source-crossing --archive-dir results/analysis --predictions /tmp/reallocation-predictions.json.gz --output /tmp/source-crossing-predictions.json.gz
python scripts/audit_grade_budget_reallocation.py score-source-crossing --archive-dir results/analysis --data-root "$DATA_ROOT" --predictions /tmp/source-crossing-predictions.json.gz --output /tmp/source-crossing-results.json.gz
```

[Budget predictions](../results/analysis/grade_budget_reallocation_predictions_20261211.json.gz) · [Budget results](../results/analysis/grade_budget_reallocation_results_20261211.json.gz) · [Source crossing predictions](../results/analysis/grade_budget_source_crossing_predictions_20261211.json.gz) · [Source crossing results](../results/analysis/grade_budget_source_crossing_results_20261211.json.gz)
