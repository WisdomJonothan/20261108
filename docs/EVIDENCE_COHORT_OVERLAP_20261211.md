# Check dependence and domain mix in the locked evidence cohorts

Four fixed TRAIN cohorts supply the fourteen-document crossed-ballot replay and the separate sixty-document evidence reader. This audit checks what the split names imply when the same question family or judged document could recur. It also records the domains common to the 109-question direct discovery and the 242-question direct confirmation. [Fourteen-document transfer](CROSSED_BALLOTS_THREE_PASS_20261211.md) · [Sixty-document confirmation](WIDE_READER_POSITION_PRIOR_20261211.md#direct-only-confirmation)

Use the frozen question IDs and the original TRAIN query and binary qrel files. Within each domain, two questions share a family if their IDs match before the last underscore, following the existing paired intervals. A connected component joins questions transitively through these family IDs or shared positive document IDs within a domain. Match question text exactly after casefolding and collapsing whitespace. Record all pairwise cohort overlaps. The confirmation's registered 13-domain test remains the primary comparison. A common-domain and new-domain split will describe how a change in domain mix contributes to that result. If the discovery and confirmation share components, also report the confirmation after excluding queries in those components. No prediction or threshold is chosen from this audit.

## Results

The four cohorts contain **692 distinct questions** and **678 components**. There are zero cross-cohort text matches and zero shared ID families. The 109- and 242-question cohorts share **four judged-positive documents**, all attached to one question in each cohort in History. The 186 and 155 archived cohorts share four positive documents across four question pairs. The 109-question cohort shares no component with either archived cohort. [Cohort matrix and frozen comparison IDs](../results/analysis/evidence_cohort_overlap_20261211.json.gz)

The confirmation contains **170** questions from the four discovery domains and **72** from nine additional domains. Under the official domain-macro rule, these groups contribute four and nine thirteenths of the overall confirmation mean, respectively. History supplies 112 of the 242 questions, while IOTA supplies one. Each domain carries the same weight. Report both blocks alongside the primary 13-domain effect to make the change in domain coverage explicit.

In the completed discovery run, excluding the one History question linked to the confirmation changes the gain from **+.01447** to **+.01421** [−.00718, +.04142]. The three Genealogy questions contribute **+.01091** to the original four-domain gain. Omitting Genealogy changes the point estimate to **+.00475**. The two checks identify different sensitivity sources. Shared judged support accounts for little of the discovery gain, while a small domain contributes about three quarters of the point estimate. [Domain contributions and paired sensitivities](../results/analysis/wide_reader_cohort_sensitivity_109_20261211.json.gz)

## Reproduction

```bash
python scripts/audit_evidence_cohort_overlap.py --archive results/analysis \
  --data-root "$DATA_ROOT" --output "$WORK/cohorts.json.gz"
python scripts/report_wide_reader_cohort_sensitivity.py --panel reserve-109 \
  --cohorts "$WORK/cohorts.json.gz" \
  --results results/analysis/wide_reader_position_prior_results_20261211.json.gz \
  --output "$WORK/sensitivity-109.json.gz"
```
