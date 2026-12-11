# Which annotated events reach the replacement judge?

The rank-eight experiments present excerpts of one incumbent and four prospective entrants per question. Join the frozen excerpts for 351 RETECO TRAIN questions with the organizer's already prepared source-grounded time and event annotations and binary qrels. Collapse repeat annotations within each query–document pair. Match whole word-bounded strings after applying the existing source normalization. Report visibility in the first excerpt and in either of its displayed excerpts. Event and time in the same excerpt means literal co-occurrence. [Frozen pairs and excerpt construction](RETAINED_EVIDENCE_PAIR_20261211.md) · [Original source-grounding protocol](GROUNDED_TIME_PAIRS_PREPARATION_20261202.md)

| Judged-positive input | Positive pairs | With grounded event strings | Event visible in first excerpt | Event visible in all displayed text | With both annotation types | Event and time visible together |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Incumbent | 28 | 13 | 10 | 11 | 13 | 9 |
| Challenger | 56 | 38 | 24 | 28 | 38 | 26 |

Reading the additional excerpts exposes a grounded event for **four more** judged-positive challenger pairs, and grounded times for **five more**. Among the 38 positive challenger pairs with a grounded event annotation, **10** still show no corresponding event string. Positive document judgments and literal excerpt matches measure different outcomes. The visibility check uses only the released annotations and records the limits of their coverage. [Per-document visibility, fixture hash and qrel sources](../results/analysis/rank8_excerpt_visibility_20261211.json.gz)

The exact ideal replacement gain at rank eight with these four nominees is **+.01259**. Its 43 repairable questions split into 20 with a relevant challenger whose event string is displayed (**+.00197** domain-macro nDCG), six with grounded events outside the excerpts of their relevant challengers (**+.00137**), and 17 without a grounded event annotation for an eligible positive (**+.00924**). The 43 questions all have a benchmark-zero incumbent and at least one judged-positive challenger. The contributions sum to the known four-offer ceiling on each reserve separately. This measures which opportunities the released event annotations can diagnose, with distinct raw and domain-macro counts. [Oracle reconstruction and native grouping](../results/analysis/rank8_excerpt_visibility_20261211.json.gz)

The subsequent decision analysis follows the same 43 questions through both presentation orders, approval and final selection. For the direct prompt, just three of the 20 visible-event questions yield a helpful swap. [Full decision accounting](RANK8_JUDGE_DECISION_PATH_20261211.md)

The replay takes **1.15 CPU seconds** before export and adds zero model calls, prompt tokens, GPU time and API charges. To reproduce, provide the original private pair fixture and the prepared private grounded packet, which contains document text and stays local.

```bash
python scripts/audit_judged_excerpt_visibility.py --data-root "$data" \
    --fixture "$retained_fixture" --lock results/analysis/retained_evidence_pair_lock_20261211.json \
    --grounded-private "$grounded_private" \
    --grounded-manifest results/analysis/grounded_time_pairs_manifest_20261202.json.gz \
    --displacement-results results/analysis/displaced_evidence_results_20261211.json.gz \
    --output "$work/rank8-excerpt-visibility.json.gz"
```
