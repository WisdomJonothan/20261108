# Separate evidence grades from inherited positions in wide reading

The direct 4B reader scored sixty documents for each of 109 RETECO TRAIN questions. Among 82 judged positives newly exposed by the read, seven appeared on its evidence ballot and three made the final ten. The ballot combines two signals, the reader's ordinal grade and the candidate's inherited position. This follow-up changes their combination on identical observed grades. Design followed the published exposure counts. Predictions for the new arms are frozen before this follow-up joins judgments. [Direct reading-width experiment](EVIDENCE_READING_WIDTH_20261211.md#direct-grades-on-the-109-question-reserve)

## Frozen replay

- Use the same 109 questions, their fixed ordered sixty documents, the recorded ordinal grades and the two unchanged upstream ballots. Reproduce the original direct-only depth-sixty result before running the controls. Use stable manifest order for ties. Keep the original standardization fitted on the same fourteen candidates and retain RRF at offset 60 with a ten-document cutoff per vote.
- Compare the original evidence ballot with a grade-only ballot. Remove the logarithmic position term entirely in this diagnostic. For each judged positive newly exposed beyond fourteen, record whether it is in both top tens, only in the grade-only ten, only in the original ten, or in neither. Also measure whether that document makes the final ten under each rule. A grade-only top-ten candidate excluded by the original ballot is direct evidence that the position term changed the ballot decision. If both rules miss a candidate, its ordinal grade and the competition from other observed grades already place it outside the grade-only cut.
- Test a narrower change that keeps the original position term on all fourteen originally assessed documents. Assign every newly assessed document the same position credit as the fourteenth document. This preserves the inherited preference for the original group while removing position differences between newly assessed candidates. The primary replay contrast for this exploratory follow-up is this arm versus the original direct-only sixty-document consensus. Also combine one original and one grade-only ballot at the same four-vote budget.
- Report each evidence ballot's standalone and fused nDCG@10, positive memberships and evidence-step movements. Use the same four-domain macro and shared-support paired intervals. Record raw grade and position-credit components for candidates, so the exact changed decisions can be rechecked. These comparisons add no model calls, prompt tokens or GPU work. The locked original three-pass experiment continues separately.

## Discovery results

| Evidence ballots used in consensus | Standalone ballot nDCG@10 | Fused nDCG@10 | Fused change, paired 95% interval | Newly read positives in the final ten |
| --- | ---: | ---: | --- | ---: |
| Two with the original position term | .28068 | .28630 | Reference | 3 |
| Two with flat position credit after 14 | .27819 | .28656 | +.00026 [−.00089, +.00152] | 5 |
| Two using ordinal grades only | .24126 | .29674 | +.01044 [−.02082, +.04424] | 14 |
| One original and one grade-only | — | .30077 | +.01447 [−.00730, +.04149] | 5 |

Of the 82 previously unread judged positives, seven reach both original and grade-only evidence ballots, thirteen appear only in the grade-only ballot and 62 appear in neither. Holding the 4B scores fixed identifies thirteen positives whose ballot membership changes when the position term is removed. Uniform position credit among newly read documents adds only two positives to the final results, with a small net score change. [Frozen ranks and score components](../results/analysis/wide_reader_position_prior_predictions_20261211.json.gz) · [Per-query effects and intervals](../results/analysis/wide_reader_position_prior_results_20261211.json.gz)

Replacing both votes with grade-only ballots brings in fourteen judged positives and loses nine relative to the original consensus. The crossed arm brings in three and loses three. Its retained-positive reorder contribution is +.01454, which describes nearly the entire +.01447 point estimate. These comparisons show how a weaker standalone grade-only ballot can add a useful view to the consensus. This is an exploratory effect on four domains, with three questions in the smallest stratum. The replay used 0.07 CPU seconds for the rankings and 0.25 CPU seconds for scoring and interval calculations. Additional model calls, input tokens, GPU time and paid API cost were zero.

## Direct-only confirmation

Apply the same four fixed variants to the disjoint 242-question RETECO TRAIN reserve, which covers all 13 domains. Reuse the locked sixty candidates, their original fourteen prefix, and the two original upstream votes. Score sixty documents per question with the pinned Qwen3-4B-Instruct-2507 direct prompt and the same batch-eight BF16 recipe. Preserve the original position and grade scaling. This confirmation selects the crossed-versus-original contrast based on the discovery results above, with the selected contrast, grade mode and ballots frozen before confirmation inference. The 242 questions have been used in earlier studies. Their labels stay outside the construction and selection of these predictions. [Locked candidate inputs](../results/analysis/evidence_reading_width_242_lock_20261211.json.gz)

Advance the crossed arm only if its paired 13-domain macro gain against the original direct consensus reaches +.010, the lower shared-support 95% bound is positive, and the point estimate also reaches the archived three-pass ranking for these same queries. Report the other controls as secondary and quantify the relative contribution of changes to membership and position. Use the wider-reader accounting for measured GPU hours and prompt tokens. The primary three-pass widening comparison has its own registered threshold and proceeds in parallel. Official dev and test stay outside both comparisons.

The support audit finds one History query in each cohort that shares a positive-document component. The 242-question analysis will also report results after excluding that component, and separately for the four common domains and nine newly covered domains. On the discovery data, removing the shared-support query preserves the point estimate to within .00027. Omitting Genealogy lowers it to .00475. [Support and domain sensitivity](EVIDENCE_COHORT_OVERLAP_20261211.md)

The scorer inputs for all 14,520 confirmation decisions passed tokenizer preflight with a maximum prefill length of 2,284 tokens. The private manifest and corpus subset passed server-side SHA-256 checks.

### Verification of the physical scoring mode

Inspection of the active job and its first completed domain found that the launch command omitted `--direct-only`. It runs the same direct ordinal forward pass before generating and grading an explanation in each batch. Preserve the complete run and evaluate the frozen direct-grade candidate using only the first score and its token count. Run `audit_evidence_reading_width.py predict --reuse-direct-stage` against the measured artifact. The candidate lock, direct score formula, vote rules, contrasts and advancement threshold are those above. Report the physical execution as three passes, and report its realized cost separately from the logical direct-only rankings.

On the 109-question reserve, all **6,540** first-pass grades and their input lengths match across two separate sixty-document physical runs, one direct-only and one three-pass, with the same batching. Projecting the direct stage reproduces all 327 consensus ranks from the direct-only bank. This control uses no relevance judgments and adds zero neural calls. [Parity artifact](../results/analysis/evidence_width_direct_stage_parity_20261211.json)

## Confirmation results

All 242 topics and 13 domains are complete. Using one position-aware and one grade-only ballot changes nDCG@10 from **.29251** to **.30293**, a gain of **+.01043** [−.00741, +.03052]. The shared-support interval fails the registered advancement rule. The full analysis compares common and new domains, identifies where the new positives enter, and accounts for physical three-pass costs. [242-topic results](READING_CONFIRMATION_20261212.md#registered-confirmation-of-the-direct-score-ballot-rule)

## Reproduction

The grade bank is the frozen output of `audit_evidence_reading_width.py predict` for a direct scoring run. Use fresh output paths and the official data root for the final score.

```bash
python scripts/audit_wide_reader_position_prior.py freeze --grade-bank "$DIRECT_GRADES" \
  --output "$WORK/position-prior-predictions.json.gz"
python scripts/audit_wide_reader_position_prior.py score --grade-bank "$DIRECT_GRADES" \
  --data-root "$DATA_ROOT" --predictions "$WORK/position-prior-predictions.json.gz" \
  --output "$WORK/position-prior-results.json.gz"
```
