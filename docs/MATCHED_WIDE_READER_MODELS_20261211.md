# Compare judgment capacity and complementary votes on the same sixty documents

The wide reader exposes 82 additional judged positives on the 109-question reserve. The existing 4B raw grades place 20 in the reader's ten highest grades. Fourteen reach the final ten if both evidence ballots omit position credit. Test whether a stronger evidence judge identifies additional relevant candidates on these exact excerpts, and whether using it for one evidence ballot helps at the fusion stage. The comparison uses a checkpoint already present in the project and measures a different role from its pairwise anchor. [Fourteen–sixty exposure audit](EVIDENCE_READING_WIDTH_20261211.md) · [Original 8B checkpoint and file hashes](ANCHOR_CHECKPOINT_REPLAY_20261211.md)

## Locked comparison

- Reuse the 109-query official TRAIN reserve with all sixty candidates and the existing 4B direct ordinal grades. Score the same complete questions and dispersed excerpts with Qwen3-8B at revision `b968826d9c46dd6066d109eabc6255188de91218`. Verify the files against the pinned checkpoint inventory and verify the query manifest and corpus hashes. Keep the four ordinal score choices, one direct rating operation per document, BF16, batch eight, left padding, and the checkpoint's non-thinking chat template. Record input token totals for both checkpoints. Each checkpoint uses its own supported prompt tokenizer and template. Use no generated explanation, new documents, dev or test judgments.
- Compare four evidence-vote configurations. Use the two identical 4B ballots, two identical 8B ballots, one 4B plus one 8B ballot, and two identical ballots formed by averaging both standardized scores before ranking. Standardize each reader on the common fourteen documents and apply the same original discounted-position term. Keep the original upstream and pointwise ballots and RRF60. All arms use the direct-only export rule. Replay 14, 30 and 60 from the measured sixty bank on each checkpoint. The primary comparison is one ballot per checkpoint versus the same-scope 4B double vote at sixty. The score-average control tests whether differences are retained by two rankings or erased by averaging the scores first.
- Report standalone grade-only ballot nDCG and the route of positive documents beyond the fourteen prefix through each reader's grade-only and position-aware ballots to the final ranking. Include headroom diagnostic counts, evidence-step coverage, relevant entries and departures, and movements of retained relevant documents. Only the frozen 60-document contrast can advance. It requires +.010 nDCG on the four-domain macro with a positive lower shared-support confidence bound, a positive point estimate after omitting Genealogy, and at least as many newly read judged positives in the final ten as the 4B reference. The new run is a discovery comparison on a reused reserve. Any advancement would need a separate frozen-domain confirmation.
- Retain model-call, token, wall-time, GPU memory, and throughput counters for the two actual direct reader runs. The hybrid and score-average outcomes reuse both banks, with deployment costs expressed as the sum of the two corresponding readings. Report the unchanged upstream cost boundary separately. Do not change the in-progress 4B width or three-pass evaluations.

## Inference

Use the preserved `width-60.json` and corpus from the 109-question reading-width run. Keep checkpoints and the resulting score bank separate for the new model.

```bash
python scripts/eval_evidence_reasoner.py score --manifest "$WORK/width-60.json" \
  --data-root "$WORK/corpus" --model "$PINNED_QWEN8B" --batch-size 8 --max-new-tokens 80 \
  --track-cost --direct-only --checkpoint "$WORK/direct-8b-checkpoints" --output "$WORK/direct-8b.json"
```

## Freeze and score

The frozen 4B archive provides the exact baseline check at all three widths. The 8B run must provide an ordered, direct-only grade with token counts for every locked document before the ranking freeze can proceed.

```bash
python scripts/audit_matched_wide_reader_models.py freeze \
  --lock results/analysis/evidence_reading_width_109_lock_20261211.json.gz \
  --small-predictions results/analysis/evidence_reading_width_109_direct_predictions_20261211.json.gz \
  --small-scores "$WORK/direct-60.json" --large-scores "$WORK/direct-8b.json" \
  --large-model-lock results/analysis/anchor_pinned_8b_input_lock_20261211.json \
  --output "$WORK/matched-readers-ranks.json.gz"
python scripts/audit_matched_wide_reader_models.py score --predictions "$WORK/matched-readers-ranks.json.gz" \
  --data-root "$DATA_ROOT" --output "$WORK/matched-readers-results.json.gz"
```

## Results on all 109 questions

The 8B completed all 6,540 direct document judgments. The frozen 4B baseline reproduces all 327 width-specific ranks exactly. The table uses equal weight across the four domains of this TRAIN reserve.

| Documents read | 4B twice | 8B twice | One vote from each | Average scores first |
| --- | ---: | ---: | ---: | ---: |
| 14 | .28516 | .28755 | .29028 | .28551 |
| 30 | .28958 | .28661 | .29065 | .28189 |
| 60 | .28630 | .29026 | .29131 | .28192 |

At 60 reads the registered mixed branch gains **+.00500** [−.00481, +.01664] over two 4B votes. The leave-one-domain-out point estimates range from +.00009 to +.00818. The mixed result is **+.00938** [−.00007, +.02105] above averaging the scores. The higher point estimate when keeping the two ballots separate survives all four single-domain omissions. The primary comparison falls short of the effect and confidence thresholds. Five judged positives enter and six depart in the mixed branch. Discounted positive membership contributes **+.00413**, and retained positions contribute **+.00087**. See the per-query results for all branches and step counts. [Frozen scores and ranks](../results/analysis/matched_wide_reader_predictions_20261211.json.gz) · [Paired results](../results/analysis/matched_wide_reader_results_20261211.json.gz)

Of 82 newly visible positives, the 4B and 8B pure-grade ballots select 20 and 23. The corresponding position-aware ballots select seven and eight. The final 8B-only consensus returns seven versus three for 4B. The mixed consensus also returns three such positives. These counts describe the mechanism of the two reader banks. The mixed point gain involves the full distribution of judged-positive positions, including candidates in the original fourteen.

## Where the 8B-only admissions disappeared

Follow the 62 newly read judged positives absent from both the 4B grade-only and position-aware top tens. Intersect the frozen reader predictions with the exact-excerpt event audit. Reconstruct all 327 ten-document consensus lists from the original upstream and pointwise ballots and the matched reader ballots. [Exact-excerpt audit](WIDE_READER_EVENT_VISIBILITY_20261211.md) · [Per-document vote trace](../results/analysis/matched_wide_reader_exposure_20261211.json.gz)

| Event annotation in the 4B/8B excerpt | Positives missed by 4B | 8B raw top ten | 8B position-aware vote | 8B twice, final ten | One each, final ten |
| --- | ---: | ---: | ---: | ---: | ---: |
| Event span already displayed | 43 | 7 | 2 | 2 | 0 |
| Event span in an alternative window | 10 | 2 | 1 | 1 | 0 |
| No grounded event annotation | 9 | 1 | 1 | 0 | 0 |
| Total | 62 | 10 | 4 | 3 | 0 |

Each of the three 8B-only admissions loses exactly one vote in the mixed arm. Two fall from two votes to one, below the mixed top ten's two-vote cutoff. The third falls from three votes to two and loses within the cutoff's vote-count group. All three additional positives returned by the mixed arm in the 82-document exposure audit come from the 20 already recognized by a 4B ballot. The trace gives two distinct tests for a follow-up: measure which separately scored documents can cross the vote-count cutoff, and then compare the actual displaced documents at the same budget. The replay uses the archived predictions and takes zero additional model calls. [RRF cutoff derivation](TRUNCATED_RRF_CUTOFF_20261211.md) · [Replay script](../scripts/audit_matched_reader_exposure.py)

## Physical inference cost

| Physical direct reader, sixty documents | Calls / query | Input tokens / query | GPU seconds / query | Queries / GPU second | Peak allocated / reserved (MiB) | GPU hours / 1,000 queries |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Pinned 4B | 60 | 40,750 | 16.01 | .06245 | 8,925 / 14,334 | 4.45 |
| Pinned 8B | 60 | 40,990 | 12.73 | .07853 | 17,226 / 23,338 | 3.54 |

The 8B completes 819 batches and the four domain clocks sum to 1,387.98 seconds. The two physical jobs use the same accelerator class and separate run windows under shared server load. The measured time summarizes those executions. The mixed path has **120** direct judgments and approximately **81,739** input tokens per query, with 7.98 summed GPU-hours per thousand queries if using both measured clocks. The two readers can run on separate GPUs. Paid API calls are zero. The reproducibility records specify the checkpoint revision and hashes, excerpt rule, batch size and measured GPU counters. An independent binary nDCG calculation reproduces all 1,308 per-query scores.
