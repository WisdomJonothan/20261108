# Separate presence and rank position in four-vote retrieval fusion

The maintained RETECO system fuses four lists truncated at ten, with RRF offset 60 and zero contribution for an absent document. Mark an included document at rank \(r\) with \(1/(60+r)\). Any document in \(c\) lists has at least \(c/(60+10)\) total weight. A document in \(c-1\) lists has at most \((c-1)/(60+1)\). With at most four lists, the first quantity exceeds the second for every positive \(c\). Thus raw fusion sorts first by the number of lists that contain a document. The ordering of rank positions breaks ties within each count. The final verified head swap applies after this rule. More generally, for at most \(m\) equally weighted lists of depth \(L\), the same sufficient condition is \(k>(m-1)L-m\). [Original RRF](https://cormack.uwaterloo.ca/cormacksigir09-rrf.pdf) · [Prior consensus intervention](CONSENSUS_PROMOTION_20261211.md)

## Frozen comparison

- Use all 506 TRAIN questions with preserved four-vote reference lists, in their original disjoint 155-, 109-, and 242-question panels. Reproduce the final order before running variants. For each comparison freeze the top-ten inputs, candidate union and head rule. Join TRAIN qrels only after the new predictions have been written. Keep official dev and test outside this experiment.
- Write the existing RRF score as a term for crossing the input cutoff plus a term for rank beyond that cutoff. Subtract \(1/(60+11)\) per appearance from the original score. This gives the sum of increments over the first excluded rank and preserves every within-count comparison. Label this arm cutoff-centered RRF. Use smaller-offset RRF at 2 and truncated Borda (points 10 through 1) as controls on the same arrays. The smaller offset changes both the relative positions and the size of the cutoff step. Borda tests a linear change in rank with zero weight at rank 11.
- Estimate the contribution of within-ten position shifts, positive entries and exits. Count how often fewer-list candidates outrank more-list candidates, how many cross into the top ten, and their judged-positive rates. Before the verified head rule, verify that cutoff centering preserves the original order inside each group sharing the same count. Evaluate the corresponding full ranking and all three native panels. The primary contrast is cutoff-centered RRF versus unchanged RRF60. Compare to the best simple control as a secondary contrast. Apply the same fixed variants to independent MuSiQue and the English temporal subset of MultiHop-RAG, using their archived dense, zero-shot fusion and tuned fusion lists. Both independent cohorts are previously studied. They have three votes, including two variants of the same reranking pipeline, and use a fixed no-swap head rule for all arms.
- Use 13-domain macro nDCG@10 on the 506 native questions, and each independent corpus's own nDCG@10 aggregation, equal hop-stratum macro on MuSiQue and query average on news. Report paired 95% intervals clustered by shared positive document or query family. An advancement candidate requires at least +.010 on native, a positive native lower bound, and a gain over both simple controls on at least one independent corpus. Predictions may use archived scores and vote lists. No new model inference enters the experiment.

## Four-arm results

The original count ordering and the unchanged comparisons within equal counts both hold on all 740 questions before the head rule. The 506 native maintained top tens replay exactly after the head rule. Paired intervals below use shared support or question family clusters.

| Cohort | Original RRF60 | Cutoff-centered | RRF2 | Truncated Borda | Centered minus RRF60, 95% interval |
| --- | ---: | ---: | ---: | ---: | --- |
| RETECO TRAIN, 506 | .28712 | .28604 | .28731 | .28752 | −.00108 [−.00360, +.00111] |
| MuSiQue, 192 | .68118 | .68537 | .68834 | .67886 | +.00418 [+.00112, +.00722] |
| MultiHop-RAG temporal subset, 42 | .73902 | .74718 | .74892 | .74690 | +.00815 [−.00035, +.03234] |

Cutoff centering moves 179 lower-count documents into native top tens. Seven are judged relevant, and 14 judged relevant documents leave. The discounted contribution of admissions and departures is −.00182, while movement of retained positives yields +.00074. On MuSiQue, one judged positive enters and one leaves. Retained positives contribute +.00421. On temporal news, every judged positive remains on the same side of the cutoff and the full +.00815 comes from position changes. RRF2 has the highest score on both independent datasets. The registered advancement condition fails. [Frozen ranks and vote counts](../results/analysis/truncated_rrf_cutoff_predictions_20261211.json.gz) · [Per-query scores and movements](../results/analysis/truncated_rrf_cutoff_results_20261211.json.gz)

The replay took 0.61 seconds for all four variants across the 740 queries, including loading the archived vote lists and excluding source hashing. The label join, metrics and intervals took 1.56 seconds after checking the source hashes. Additional model calls, input tokens, GPU time and paid API cost were zero.

## Follow-up crossing membership and order

After observing the initial score decomposition, cross the top-ten membership selected by either RRF60 or cutoff centering with the order given by either scoring rule over the full vote union. On RETECO, apply the same verified head function after this operation in every cell. Verify that the two original rankings replay exactly and that every crossed cell contains the assigned ten documents. On the same populations, compare the marginal effect of switching order with membership fixed to each of the two possibilities, and the interaction. This exploratory diagnostic uses the same votes and questions as the initial results. It tests whether retaining the original membership lets the system benefit from the alternative ordering.

| Cohort | RRF60 members and order | RRF60 members, centered order | Centered members, RRF60 order | Centered members and order |
| --- | ---: | ---: | ---: | ---: |
| RETECO TRAIN | .28712 | .28780 | .28539 | .28604 |
| MuSiQue | .68118 | .68545 | .68138 | .68537 |
| MultiHop-RAG temporal subset | .73902 | .74718 | .73902 | .74718 |

With native membership fixed, centered order gains +.00068 [−.00018, +.00181]. Changing only native membership with RRF60 order shifts the point estimate by −.00174 [−.00407, +.00014]. The paired interaction is −.00002 [−.00014, +.00010]. The two effects therefore have opposite signs in this replay, with the joint point estimate dominated by membership. With original membership fixed, the corresponding order changes gain +.00427 [+.00209, +.00665] on MuSiQue and +.00815 [−.00035, +.03234] on temporal news. This locates the independent improvements in ordering while the original full-variant advancement decision remains in force. [Crossed rankings](../results/analysis/truncated_rrf_order_crossing_predictions_20261211.json.gz) · [Cells, contrasts and intervals](../results/analysis/truncated_rrf_order_crossing_results_20261211.json.gz)

The crossing took 0.61 CPU seconds for replay and 1.97 CPU seconds for metrics and intervals with the same timing boundaries as above. It uses no extra prompts, input tokens, GPU time or API charges. An independent implementation reproduced all 4,440 nDCG values and checked that both crossed cells preserve their intended membership for all 740 queries.

## Reproduction

```bash
python scripts/audit_truncated_rrf_cutoff.py freeze --archive-dir results/analysis --output "$WORK/cutoff-predictions.json.gz"
python scripts/audit_truncated_rrf_cutoff.py score --archive-dir results/analysis --data-root "$DATA_ROOT" \
  --predictions "$WORK/cutoff-predictions.json.gz" --output "$WORK/cutoff-results.json.gz"
python scripts/audit_truncated_rrf_cutoff.py freeze --archive-dir results/analysis \
  --original "$WORK/cutoff-predictions.json.gz" --output "$WORK/crossed-predictions.json.gz"
python scripts/audit_truncated_rrf_cutoff.py score --archive-dir results/analysis --data-root "$DATA_ROOT" \
  --predictions "$WORK/crossed-predictions.json.gz" --output "$WORK/crossed-results.json.gz"
```
