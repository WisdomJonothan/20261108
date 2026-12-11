# Wide evidence reading on all 13 RETECO training domains

The server completed all **242** locked TRAIN questions and **14,520** candidate assessments using the pinned Qwen3-4B-Instruct-2507 reader. The private score export matched the server SHA-256 `cf0ab02f2ec71b5b0084f0e21180f0c97698a4ea15c89fc0660432b912ba1169`. Predictions for all replays were recorded in `46fd7de` before this label join. The job produced all three scoring stages, so the registered direct-grade comparison uses only the first forward pass, and the explanation-based analyses use all three. The fixed-budget nominations were locked in `3f6f687` before the 109-topic discovery results. The official development and test evaluations are outside these comparisons. [Candidate lock](../results/analysis/evidence_reading_width_242_lock_20261211.json.gz) · [Scoring-mode verification](WIDE_READER_POSITION_PRIOR_20261211.md#verification-of-the-physical-scoring-mode)

## Wider reading brings additional positives into the final ranking

Use prefixes from the same measured sixty-document three-pass bank to keep shared scores and batch shapes fixed. The 109-topic widening gate failed. The recorded full scores allow a secondary analysis on the 242 topics. Its numeric threshold and eligibility for advancement are logged separately. The preregistered 242-topic confirmation concerns the direct-grade ballot rule below.

| Three-pass reading policy | Final nDCG@10 | Ideal nDCG@10 among assessed documents | Newly assessed judged positives → nominated → returned |
| --- | ---: | ---: | --- |
| Archived system reference | .27935 | — | — |
| 14-document prefix | .27799 | .45424 | Reference |
| 30-document prefix | .28619 | .54081 | 63 → 10 → 3 |
| Measured 60-document bank | .29066 | .61675 | 135 → 23 → 9 |

Sixty versus fourteen gives **+.01267** [+.00790, +.01906], with shared-support paired intervals. There are 13 judged admissions and four departures. Admissions plus departures contribute **+.01312** and moving retained positives contributes **−.00044**. Comparing with the archived reference gives **+.01132** [+.00606, +.01789]. The 60-document ordering improves 23 questions, lowers 14 and ties 205 relative to fourteen.

IOTA contains one query and contributes **+.00734** to the equal-domain mean. Omitting IOTA leaves **+.00577**. The four domains shared with the former 109-topic reserve average **+.00297** here. The nine additional domains average **+.01699**. The IOTA-excluded gain from thirty to sixty is **+.00448**, close to the full **+.00447** [+.00014, +.01066]. In this population, the reads at ranks 31 to 60 can contribute useful admissions even after accounting for the single-query domain. [Three-pass predictions](../results/analysis/evidence_reading_width_242_three_pass_predictions_20261212.json.gz) · [Paired effects, including per-domain omissions](../results/analysis/evidence_reading_width_242_three_pass_results_20261212.json.gz)

## Registered confirmation of the direct-score ballot rule

| Two evidence ballots at 60 | Final nDCG@10 | Change over two position-aware ballots, shared-support 95% interval |
| --- | ---: | --- |
| Both position-aware | .29251 | Reference |
| Both with flat position credit after 14 | .29000 | −.00250 [−.00662, −.00005] |
| Both based on grades alone | .30945 | +.01694 [−.00530, +.04093] |
| One position-aware and one grade-only | .30293 | **+.01043** [−.00741, +.03052] |

The registered crossed rule improves the point estimate by more than .010 and exceeds the archived three-pass reference of .27935. Its lower interval bound misses the prespecified threshold. The gain is **+.01044** from retained-positive positions and about **−.00001** from net membership, despite eleven judged admissions and nine departures. Among the 135 newly assessed positives, 19 reach both reader ballots, 16 reach only the grade-only ballot, and 100 reach neither. The final direct baseline contains 11 of those newly assessed positives. The one-of-each fusion contains 17 and the grade-only double vote contains 24. The last branch is a secondary comparison without an advancement decision.

The crossed rule changes nDCG by **−.01420** on 170 queries in the four common domains and by **+.02137** on 72 queries in the nine additional domains. Removing the one History query with shared judged support leaves **+.01041**. These outcomes distinguish sensitivity to domain composition from the small effect of this cross-cohort support overlap. [First-pass score bank](../results/analysis/evidence_reading_width_242_direct_stage_predictions_20261212.json.gz) · [Frozen direct variants](../results/analysis/wide_reader_position_prior_242_predictions_20261212.json.gz) · [Paired effects](../results/analysis/wide_reader_position_prior_242_results_20261212.json.gz) · [Cohort sensitivity](../results/analysis/wide_reader_cohort_sensitivity_242_20261212.json.gz)

## Four alternative reads under the original fourteen-read budget

| Four outsider reads | Judged positives among outsiders | Annotated steps in the reader / final ten | Final nDCG@10 |
| --- | ---: | ---: | ---: |
| Original four | 49 | 367 / 330 | .27621 |
| Mean pointwise rank | 54 | 370 / 332 | **.28065** |
| Standalone fragment match | 50 | 359 / 330 | .27750 |
| Complement the first ten | 61 | 376 / 332 | .27891 |

All four arms share scales estimated on the protected ten. Complementing the first ten adds twelve judged positives to the read set and nine annotated steps. Relative to the original four, its final gain is **+.00271** [−.00128, +.00825]. The mean-rank control gains **+.00445** [−.00095, +.01084] with fewer positives in its four outsider slots. Both add seven and displace four judged positives in the final ten. Their choice of which positives and final placement account for the remaining difference. The complementary selector misses the prespecified score and control requirements for a physical replay. [Frozen budget predictions](../results/analysis/residual_read_budget_242_predictions_20261212.json.gz) · [Same-budget results and token counts](../results/analysis/residual_read_budget_242_results_20261212.json.gz)

## Physical cost and interpretation

| One RTX 3090, actual sixty-document job | Measured value |
| --- | ---: |
| Logical calls per question | 180 |
| Input tokens per question | 119,903 |
| Synchronized GPU seconds per question | 45.10 |
| Questions per GPU second | .02217 |
| Peak allocated / reserved MiB | 11,771 / 17,772 |
| GPU hours per thousand questions | 12.53 |

The thirteen per-domain clocks sum to 10,913.44 GPU seconds with 1,819 batches. The first-stage path accounts for 60 logical calls and 38,943 input tokens per question in those same batches. This execution does not isolate its GPU time or memory. The fixed fourteen-read policies use 42 logical calls and 27,952–28,822 input tokens per question in replay. The measured 109-topic timings describe different physical runs under shared server load. Local model API charges and additional replay GPU time were zero. Multiply 12.53 by the device-hour price for the measured workload cost per thousand. An independent implementation checked the exact first-stage score and token projection for all **14,520** observations and reproduced **6,776** nDCG values including oracles and the archived reference.

Wider reading delivers a meaningful score increase on this cohort by bringing relevant documents into the final ten. The corresponding increase on the earlier 109-topic reserve was **+.00072** [−.00401, +.00503]. The difference across cohorts makes a follow-up on new query families important before assigning the sixty-read budget to the submission pipeline. Fixed-budget selection and vote reshaping offer concrete controls for that comparison. [Prior width results](EVIDENCE_READING_WIDTH_20261211.md#completed-109-query-three-pass-comparison) · [Current competition reference](SUBMISSION.md)
