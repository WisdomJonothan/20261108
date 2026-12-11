# Reserve two of four evidence reads for individual rankers

About three quarters of the additional protected-admission ceiling on the 351 reserve questions is already inside the existing 60-document shortlist. Test whether the two full pointwise score streams can use a fixed number of additional evidence reads to bring more of that space within reach. [Candidate-scope bounds](PROMOTION_CANDIDATE_SCOPE_20261211.md)

## Frozen comparison

- Use the disjoint 109- and 242-question RETECO TRAIN reserves, original final ten, and original 14 graded documents. Freeze the 60-document manifests and old Qwen3-Reranker-8B and Yuanbao-Reranker-0.6B scores. Exclude the final ten and the 14 graded documents from new nominations. Keep the score ranks over the original 60. Break score ties by original manifest order. Keep every query and make exactly four proposals each.
- All rules keep the two strongest legal nominees by mean rank. Fill the remaining two slots by continuing the mean order, by reciprocal rank fusion at 60, or by giving each ranker one slot. For each allocated slot, the ranker can choose from its four strongest remaining candidates. Select a distinct pair that minimizes the sum of ranks in the corresponding rankers. In the main arm, select a distinct pair that maximizes how much earlier each candidate appears in its own ranker than in the other. Break that objective's ties by the same within-ranker rank sum. The best-remaining-per-ranker control uses identical four-candidate menus and separates the use of disagreement from splitting the budget.
- Compare whether any of the four ungraded nominees is a judged positive, the number of judged positives found, and exact one-admission nDCG gains with ranks one and one through seven protected, respectively. These are candidate outcomes. A deployable sanity check on RETECO uses only the same archived orderings. Replace the eighth result if a nominee outranks it in both streams, maximizing the smaller of the two rank improvements. This fixed slot is fast to replay and measures realized nDCG separately from the shortcut's candidate ceiling.
- Apply the same four-slot rules to the independent MuSiQue and temporal MultiHop-RAG panels. Their two rankings are the archived tuned and zero-shot BGE fusions on the same 100 documents. Exclude the original top ten. The independent boundary has no native 14-document evidence grader. Score coverage and admission bounds separately on each dataset.
- Freeze proposed IDs and the native check before scoring. For a new text-grading experiment, require the main arm to improve positive-hit rate by at least .04 in both RETECO reserves and give a positive shared-evidence interval over mean rank on the pooled 351 questions. Compare with the same-menu per-ranker rule and retain the original native and independent metrics. Use the existing shared-support and topic-family grouping. All new evidence reads in this comparison are hypothetical. Record replay CPU costs and the historical pointwise acquisition profile separately.

## Results

| Cohort | Mean-rank hit rate | RRF hit rate | Split slots, best ranked | Split slots, highest disagreement | Disagreement minus mean, shared-evidence 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| RETECO TRAIN reserve 109 | 12.36% | 11.11% | 9.35% | 8.77% | −3.59 pp [−9.70, +2.46] |
| RETECO TRAIN reserve 242 | 9.59% | 10.62% | 12.55% | 20.31% | +10.72 pp [+4.76, +17.25] |
| RETECO TRAIN pooled 351 | 10.11% | 11.03% | 12.44% | 20.12% | +10.01 pp [+4.22, +16.47] |
| MultiHop-RAG temporal subset, 42 | 11.90% | 14.29% | 14.29% | 16.67% | +4.76 pp [.00, +10.91] |
| MuSiQue, 192 | 10.94% | 10.94% | 11.98% | 10.42% | −.52 pp [−3.52, +2.52] |

RETECO uses equal domain weighting. In the 242 reserve, the composite improvement of 10.72 percentage points includes **7.69 points** from a single IOTA query where the disagreement proposals find evidence and the mean-rank proposals miss it. Without that domain the gain is **3.28 points**, and in the pooled cohort it is **2.51 points**. The total number of questions with a judged positive in the four offers moves from **20 to 13** on the 109 and **31 to 36** on the 242. The raw pooled count therefore goes from **51 to 49** even as the equally weighted domain figure rises. This leave-domain and raw-count check helps explain the different signs. [Frozen offers](../results/analysis/reserve_evidence_slots_predictions_20261211.json.gz) · [All domain sensitivities and metrics](../results/analysis/reserve_evidence_slots_results_20261211.json.gz)

Using the same menus, prioritizing disagreement over the best-ranked split control improves macro hit rate by **7.76 points** [+3.48, +12.38] on the 242 and changes it by **−.58 points** [−5.52, +4.56] on the 109. The mixed results fail the two-reserve criterion. For the protected admission oracle, the disagreement-minus-mean difference is **+.02282** [+.00892, +.03867] on the 242 and **−.00486** [−.02289, +.01429] on the 109. In the actual fixed rank-eight check, requiring both pointwise streams to prefer the new candidate still gives **−.00287** nDCG@10 versus the unchanged pooled ranking. It differs from the mean-rank nomination policy by only **+.00004** [.00000, +.00012]. The two score streams are useful for locating candidates on some cohorts. Their uncalibrated agreement is insufficient for choosing the final replacement.

The replay adds **zero** model calls, prompt tokens, GPU time and API charges. Source reconstruction and offer selection take 1.30 CPU seconds, and scoring with clustered resampling takes 2.67 CPU seconds. Recomputing the candidate hit, best possible insertion and actual fixed-slot output independently checks all **3,744** question-policy rows, including the separately reported pooling. The original two 60-document score streams account for **42,120** prompts and **24,901,942** input tokens, or 120 prompts and about 70,946 tokens per question. The archived timed stages total at least 3,938.75 device-seconds, equivalent to 11.22 device-seconds per question and 3.12 device-hours per thousand. The 109-query 8B job resumed two domains, so its run clock gives a lower bound on the total work. The highest recorded pointwise allocation across these files is 17,029.66 MiB. [Maintained pipeline cost boundaries](OFFICIAL_INFERENCE_COST_20261203.md)

## Reproduction

```bash
python scripts/audit_reserve_evidence_slots.py freeze --archive-dir results/analysis \
    --output "$work/reserve-evidence-slots-predictions.json.gz"
python scripts/audit_reserve_evidence_slots.py score --archive-dir results/analysis --data-root "$data" \
    --predictions "$work/reserve-evidence-slots-predictions.json.gz" \
    --output "$work/reserve-evidence-slots-results.json.gz"
```
