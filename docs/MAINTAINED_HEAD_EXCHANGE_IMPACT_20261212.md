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
