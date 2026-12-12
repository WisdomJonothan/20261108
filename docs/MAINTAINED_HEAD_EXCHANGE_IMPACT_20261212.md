# Audit the published first-place exchange under two evaluation weightings

The maintained RETECO pipeline applies one verified first-position swap after four-list consensus. The original rank orders remain frozen. Audit those exact outputs on the 519 official dev questions and 186 historical TRAIN holdout questions. The dev rows have prior development exposure. Every number below replays the deployed rule, with no new selection or tuning from dev. [Original head rule](EVIDENCE_REASONER_20261125.md#let-two-scorers-justify-a-change-at-rank-one)

## Effect of the archived exchange

| Population | Swaps | Newly judged-positive at rank one | Judged-positive displaced from rank one | Official domain-macro nDCG@10 change | Equal-query nDCG@10 change |
| --- | ---: | ---: | ---: | ---: | ---: |
| Official dev, 519 | 95 | 16 | 22 | +.00274 | −.00311 |
| Historical TRAIN holdout, 186 | 41 | 6 | 8 | +.00014 | +.00014 |

The dev domain-macro change has a shared-support 95% interval **[−.00428, +.00999]**. The equal-query interval is **[−.00845, +.00202]**. Their difference is **+.00585 [+.00073, +.01108]**. This comparison holds the archived rankings fixed and measures the difference between the official domain-equal weighting and the sensitivity analysis that gives every question the same weight. On dev, the 16 beneficial exchanges contribute **+.00852**, the 22 harmful exchanges contribute **−.00578**, and the other 57 exchanges leave binary nDCG unchanged.

History provides **240 of 519 dev queries** and changes by **−.01023**. It gains a judged-positive first result on four queries and loses one on fifteen. Giving History one thirteenth of the metric rather than its share of questions contributes **+.00394** to the weighting difference. Monero contributes **+.00113** to that difference, with a per-domain gain of **+.02805** on 19 questions. Bitcoin contributes **+.00045**, with a per-domain gain of **+.02354** on 30 questions. Together, these identify where the change in estimate comes from. On TRAIN with similar domain sizes, the weighting difference is **−.000007**, and the domain-macro interval is **[−.00797, +.00927]**.

## Evidence placement

For the 484 official dev queries with step annotations, the domain-macro change in step coverage is **+0.20 percentage points** at rank one, **−0.13 points** at depth three, and exactly **0** at depth ten. The corresponding TRAIN changes are **−1.88**, **−0.21**, and **0** percentage points on 165 annotated questions. Rank-one intervals include zero on both populations. The top-ten identities are equal for every query. The top-ten annotation result is exact, and the earlier coverage is a diagnostic measure separate from the official nDCG metric.

Each score is independently reconstructed by swapping the selected document with the original first document. The difference multiplies the old and new judged relevance difference by the gain in rank discount and divides by the query ideal DCG. The audit verifies this identity, both archived absolute scores, the kept set of ten, and the original published domain-macro change. It uses the archived rankings and official judgments. The complete audit used **2.55 seconds wall time** and **2.31 CPU seconds**, zero added model calls, input tokens, GPU time or API charges. [Per-query results and paired intervals](../results/analysis/maintained_head_exchange_impact_20261212.json.gz)

```bash
python scripts/audit_maintained_head_impact.py \
  --dev results/analysis/evidence_consensus_head_official_dev_20261126.json \
  --train results/analysis/evidence_consensus_head_holdout_20261126.json \
  --data-root "$DATA_ROOT" --output "$WORK/maintained-head-impact.json.gz"
```

## Where a useful first-place swap is still available

Replay every original eligibility filter on the existing ten results and archive the candidate IDs before scoring. Verify exact reproduction of the published policy on both cohorts. The nested comparison allows any of ranks two through ten, then restricts to ranks two through five, then intersects with the 8B pointwise top five, requires verified evidence and an incumbent grade, requires grade at least two, and finally a margin of at least 0.5. For every nested candidate set, score an optimistic single swap using the released relevance judgments and include retaining the incumbent as an option. Report both the domain-macro gain and the number of queries with a strictly useful candidate. The gap between the final eligibility ceiling and the actual gain separates missed useful choices from edits that displaced an existing judged positive. These are retrospective diagnostic upper bounds; the archived system makes its actual choice from inference scores.

```bash
python scripts/audit_head_gate_opportunities.py freeze --archive results/analysis \
  --output "$WORK/eligibility-predictions.json.gz"
python scripts/audit_head_gate_opportunities.py score --data-root "$DATA_ROOT" \
  --predictions "$WORK/eligibility-predictions.json.gz" --output "$WORK/eligibility-results.json.gz"
```

### Archived eligibility results

| Candidate rule | Official dev queries with useful edits | Official dev ideal gain | Historical TRAIN holdout queries with useful edits | TRAIN ideal gain |
| --- | ---: | ---: | ---: | ---: |
| Any of positions 2 through 10 | 234 | .12547 | 81 | .13427 |
| Positions 2 through 5 | 176 | .07688 | 60 | .08402 |
| In the 8B pointwise top five | 159 | .07087 | 52 | .07304 |
| Verified evidence and incumbent grade | 119 | .05350 | 44 | .06166 |
| Challenger grade at least 2 | 112 | .05279 | 44 | .06166 |
| Challenger advantage at least 0.5 | 22 | .00940 | 8 | .01125 |

Starting from .40400 on official dev, perfect selection of one first-place swap anywhere within the existing ten would reach **.52947**, with the same candidate set. The 0.5 margin removes **.04340 [+.03111, +.05711]** ideal nDCG improvement on dev and **.05042 [+.03493, +.06747]** on historical TRAIN. On that TRAIN cohort it is the largest individual loss among the filters, slightly larger than restricting the proposal to positions 2 through 5, at **.05025**. For the remaining eligible candidates, the realized beneficial swaps on TRAIN contribute **+.00771**, compared with **.00353** additional unconverted headroom. Harmful swaps cost **.00758**. Each ceiling lets the qrel oracle retain the original first document when a swap would hurt. The audit identified the remaining opportunity and harm separately. The freeze and score steps used **0.44** and **1.88 CPU wall seconds** with zero additional scoring calls. [Frozen gate inputs](../results/analysis/maintained_head_gate_opportunities_predictions_20261212.json.gz) · [Oracle comparisons and uncertainty](../results/analysis/maintained_head_gate_opportunities_results_20261212.json.gz)

## Small-margin release with an independent pointwise check

Freeze a single follow-up comparison motivated by the historical margin audit. Run the original rule first. If it leaves the original first document in place, allow the same verified reasoner to nominate a head challenger with a nonnegative grade difference. Keep the existing grade-at-least-two and candidate-range constraints. Compare accepting every such nomination with accepting the identical nomination only when the pointwise list ranks the challenger ahead of the incumbent. Both policies keep every swap already produced by the original rule. Pointwise candidates absent from the archived truncated ballot rank below its available candidates.

Evaluate on the 109-topic and 239-topic TRAIN panels, excluding the three 242-panel questions that share evidence with the 186-query gate-audit panel. Matching also excludes shared normalized questions and families. The 239-question disjoint panel contains twelve domains. Report the 42 temporal MultiHop-RAG questions separately using the frozen 14-document replay. On that dataset the independent pointwise list is the frozen zero-shot CE fusion already used in its width experiment. The primary comparison is the guarded rule against the original 0.5-margin rule on those 239 TRAIN questions. Its advancement threshold is +.005 with positive paired lower bound and positive leave-one-domain-out changes. The other TRAIN panel and outside news data are secondary transfers. All comparisons use existing grades and no new model inputs.

### Transfer results with fixed candidates and scoring budget

| Cohort | Original nDCG@10 | Relaxed change | Extra swaps, corrected / displaced first docs | Pointwise agreement change | Extra swaps, corrected / displaced first docs |
| --- | ---: | ---: | --- | ---: | --- |
| RETECO TRAIN 109, 4 domains | .29578 | +.00757 | 53, 11 / 8 | .00000 | 1, 0 / 0 |
| RETECO TRAIN 239, 12 domains | .28747 | −.00187 | 114, 15 / 20 | −.00069 | 2, 0 / 1 |
| Independent temporal MultiHop-RAG 42 | .77152 | −.00825 | 9, 1 / 3 | .00000 | 0, 0 / 0 |

On the larger TRAIN cohort the primary pointwise agreement change is **−.00069 [−.00231, .00000]**, and the relaxed control changes **−.00187 [−.01844, +.01542]**. The 109-topic relaxed result has interval **[−.01021, +.02565]**. The news relaxed result has interval **[−.02863, +.01643]**. The pointwise check removes almost all newly permitted swaps. Across the frozen cohorts, this check introduces zero additional correct first positions. The comparison misses its advancement threshold. These results identify a need for more discriminative evidence comparisons among low-margin pairs.

The replay froze per-query rankings before reading the judgment files. Each ranking has the identical ten documents. Every extra change is exactly one swap, and the guarded rule selects only from the swaps in the relaxed control. The original intermediate head rankings reproduce exactly. Total wall time across the freeze and scoring stages was **1.18 seconds**. Added model inputs, tokens, GPU time and API cost were zero. [Frozen transfer rankings](../results/analysis/head_margin_agreement_predictions_20261212.json.gz) · [Paired scores and swap accounting](../results/analysis/head_margin_agreement_results_20261212.json.gz)
