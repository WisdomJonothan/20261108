# Track which events are visible on newly assessed relevant documents

The original four-domain 109-query TRAIN reserve gains access to 82 labeled positives when the reader sees sixty candidates. The direct reader puts 62 outside both its grade-only and position-aware top tens. The pointwise cache comparison found only two exact cutoff ties. This follow-up tests an upstream explanation for the missed scores. A reader can only directly use the evidence present in its excerpts. [Fixed grade and score-cache results](CACHED_WIDE_READER_CONTROL_20261211.md)

Rebuild the exact original excerpts from the locked `width-60.json` and corpus subset. For each of the 82 positive question–document pairs, join the source-grounded event and time phrases prepared from official TRAIN guidance. Collapse repeat annotations. Match literal word-bounded strings after the established normalization. Report the event in either of the published reader excerpts and literal event–time co-occurrence within an excerpt. Retain positives with missing event annotations as a separate category.

As a budget-bounded diagnostic, check whether any single alternative 112-word window from the same candidate grid contains the grounded event phrase or contains a grounded event and a time phrase together. Apply the same long-word cap. This bound uses released annotations and proposes no deployed window selector. It distinguishes an event that another eligible window could display from an event absent from the whole window grid. Co-occurrence establishes literal visibility. A phrase can appear without fully answering the query's temporal requirement. The original scores and ranks stay fixed. The analysis reports the same counts for all 82 pairs and for the 62 that miss both ballots. [Source-grounding audit](GROUNDED_TIME_PAIRS_PREPARATION_20261202.md) · [Earlier rank-eight visibility check](RANK8_EXCERPT_VISIBILITY_20261211.md)

## Results

| Relevant question–document pairs | Count | Event in shown excerpts | Event obtainable from an alternative window | Grounded event annotation unavailable | Event and time together in shown excerpts |
| --- | ---: | ---: | ---: | ---: | ---: |
| All newly read positives | 82 | 56 | 10 | 16 | 52 |
| On either direct evidence ballot | 20 | 13 | 0 | 7 | 12 |
| Missed by both direct evidence ballots | 62 | 43 | 10 | 9 | 40 |

All pairs with a grounded event have at least one eligible window containing an event. Among the 62 missed pairs, 43 already show a grounded event and 40 show both a grounded event and time phrase in one excerpt. Ten pairs have a grounded event available through a different window. The combination of event and time in one excerpt could rise from 40 to 50 in this subgroup under the same candidate-window grid. The nine without a grounded event annotation have unknown event visibility under this diagnostic. These counts explain where a selection or scoring intervention could act on the observed reader failures. They are a literal-visibility measurement, with no inference from the spans to an entailment label. [Per-pair visibility and locked sources](../results/analysis/wide_reader_event_visibility_20261211.json.gz)

History contributes 45 misses, including 37 displayed events, two alternative windows and six missing annotations. The five missed Health pairs split one, three and one, and the twelve Politics pairs split five, five and two. The aggregate visibility result is concentrated in History. The alternative-window opportunity is larger relative to the observed misses in Health and Politics. The audit takes 1.88 CPU seconds and adds zero model calls, input tokens, GPU time or paid API cost.

```bash
python scripts/audit_wide_reader_event_visibility.py --work "$WORK" \
  --reader-lock results/analysis/evidence_reading_width_109_lock_20261211.json.gz \
  --predictions results/analysis/cached_wide_reader_control_predictions_20261211.json.gz \
  --results results/analysis/cached_wide_reader_control_results_20261211.json.gz \
  --grounded-private "$GROUNDED_PAIRS" \
  --grounded-manifest results/analysis/grounded_time_pairs_manifest_20261202.json.gz \
  --output "$WORK/wide-reader-event-visibility.json.gz"
```

## Score opportunity under one protected admission

For each visibility group, allow one previously missed labeled positive to enter an existing direct-reader top ten if it is outside that ten. Enumerate all legal insertion seats, preserve the other documents' order and allow the current ranking as a tie. The first action set keeps rank one. The second keeps ranks one through seven. Average the best attainable increase over all 109 questions with the same four-domain macro. Each bound uses released relevance labels and describes an ideal action. The groups can offer candidates on the same question, so the union ceiling uses the best available action for that question.

| Candidate evidence state | Pairs | Domain-macro ideal gain with rank one protected | Domain-macro ideal gain with ranks one–seven protected |
| --- | ---: | ---: | ---: |
| Event already shown | 43 | +.03047 | +.01590 |
| Event in an alternative window | 10 | +.02576 | +.01389 |
| Grounded event annotation unavailable | 9 | +.01612 | +.00807 |
| Union of the missed groups | 62 | +.06204 | +.03283 |

With ranks one through seven protected, the shared-support 95% intervals are [+.00890, +.02392] for already shown events, [+.00569, +.02327] for alternative windows, and [+.02193, +.04483] for the union. Removing History changes the first two point estimates to **+.01066** and **+.01806**. The alternative window group is small in raw count and has comparable ideal gain under domain weighting. Thus the raw failure partition does not set the relative value of improving evidence selection and improving evidence grading. These calculations assume the correct positive is selected and place it in the best allowed slot. A new model or window selector would need to realize the gain experimentally. [Bounds, query scores and leave-one-domain checks](../results/analysis/wide_reader_visibility_headroom_20261211.json.gz)

```bash
python scripts/audit_wide_reader_visibility_headroom.py \
  --predictions results/analysis/cached_wide_reader_control_predictions_20261211.json.gz \
  --scored results/analysis/cached_wide_reader_control_results_20261211.json.gz \
  --visibility results/analysis/wide_reader_event_visibility_20261211.json.gz \
  --data-root "$DATA_ROOT" --output "$WORK/wide-reader-visibility-headroom.json.gz"
```
