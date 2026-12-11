# Confirm the value of wide evidence reading across disjoint question families

The earlier three-pass sixty-versus-fourteen replay found +.00072 on 109 TRAIN topics and +.01267 on a separate 242-topic cohort. The larger cohort's gain is mainly judged documents entering the top ten. One IOTA topic supplies more than half the macro gain. This follow-up checks whether similar gains appear with at least five questions per domain, while holding each query's upstream pipeline fixed. [Earlier widening](EVIDENCE_READING_WIDTH_20261211.md#completed-109-query-three-pass-comparison) · [Thirteen-domain replay](READING_CONFIRMATION_20261212.md)

## Confirmatory comparison

- Begin with the existing 186 official TRAIN holdout questions. Remove exactly the three questions whose shared-positive or query-family component also contains a topic from either prior width population. Verify that none of the original 186 questions share a normalized query or topic family with those populations. Require all 13 domains in the remaining 183 questions and at least five questions in each. Use the previously published overlap map for this eligibility decision. The questions have appeared in other project studies, and this is their first 14-versus-60 full-reader comparison. [Overlap audit](EVIDENCE_COHORT_OVERLAP_20261211.md)
- Recreate the original fourteen assessed documents, the upstream and 8B pointwise ballots, the archived final ranking and the 60 eligible document IDs from the historical holdout archives. Replay the old fourteen-document rankings exactly before reading new evidence. Put the original fourteen first, followed by the remaining archived candidates in preserved order. Keep candidates and ranking inputs fixed across widths. Verify query and corpus identities. Freeze the 183 public document lists and private input hashes, then score all 60 with the pinned Qwen3-4B-Instruct-2507 revision, BF16, batch eight, unchanged dispersed excerpts and the three assessment stages.
- Run the original position-aware evidence fusion and verified head rule with the first fourteen, thirty, and all sixty scores from each identical sixty-document inference batch. Fit grade and position scales against the original fourteen in every arm. Use 60 versus 14 as primary, and 30 versus 14, 60 versus 30, and 60 versus the archived system as secondary. Freeze ranks before the new label join. Report exact score, positive admissions, positive departures and shifts for retained positives, along with the candidate and ballot evidence counts. Aggregate domains equally and use the existing paired shared-support intervals.
- Advance full-width reading to a separately locked competition validation only if 60 versus 14 gives at least +.005, its paired 95% lower bound exceeds zero, the point estimate stays positive after omitting each domain in turn, and 60 beats the archived reference point estimate. The earlier 109 and 242 outcomes remain recorded as completed evidence for this design. All new effectiveness estimation is TRAIN-side. Official dev and test are reserved for their distinct evaluations.
- Measure the actual 60-document GPU time, allocation and reservation, prompts and tokens, throughput and GPU-hours per thousand queries. The shorter prefixes are replays of the same bank. Their logical compute and token counts describe them without a physical timing claim. The local model has zero paid API calls.

## Locked inputs and launch

The final population has 15 topics per domain in eleven domains, thirteen in Monero, and five in IOTA. The source archives reproduce all 183 original upstream and final rankings. The 10,980 direct prefix inputs pass the pinned tokenizer check, with maximum 2,730 tokens before completion. Server-side SHA-256 checks matched all 13 corpus subsets and both manifests, and the pinned model loaded on a single RTX 3090. The job began using the frozen sixty-document three-pass schedule. [Public question and candidate lock](../results/analysis/evidence_reading_width_183_lock_20261212.json.gz)

The parallel choice of which questions to read widely has its own fixed-budget objective and prior-data fit. Its decisions will reuse only the fourteen-document prefix on this same population. [Train-only routing fit and controls](EXPECTED_MEMBERSHIP_READ_BUDGET_20261212.md)

## Reproduction

Rebuild the original shortlist from the locally preserved evidence archives, or reconstruct the exact private prompts and corpus subset directly from the [public 183-topic lock](../results/analysis/evidence_reading_width_183_lock_20261212.json.gz) and the official TRAIN corpus. The reconstruction verifies every domain subset and both private manifest hashes.

```bash
python scripts/audit_support_disjoint_width.py materialize \
  --lock results/analysis/evidence_reading_width_183_lock_20261212.json.gz \
  --data-root "$DATA_ROOT" --work "$WORK"
```

Once the complete physical score export is available, freeze all four registered comparisons in a single packet. The separate scoring phase verifies the topic lock and every ranking hash before reading labels. It emits the four decisions and the underlying reports. Failed phases leave the destination absent so the same verified inputs can be tried again.

```bash
python scripts/score_reading_confirmations.py freeze-native \
  --lock "$WORK.lock.json.gz" --measurement "$WORK/reasoned-60.json" \
  --fit results/analysis/expected_membership_width_fit_20261212.json.gz --output "$WORK/frozen"
python scripts/score_reading_confirmations.py score-native --lock "$WORK.lock.json.gz" \
  --frozen "$WORK/frozen" --data-root "$DATA_ROOT" --output "$WORK/scored"
```

With the archived inputs available, the `prepare` command below rebuilds the original lock from source. Run the scoring commands after either input construction path, setting the lock path accordingly.

```bash
python scripts/audit_support_disjoint_width.py prepare --archive-dir results/analysis \
  --data-root "$DATA_ROOT" --work "$WORK" --output "$WORK.lock.json.gz"
python scripts/eval_evidence_reasoner.py score --manifest "$WORK/width-60.json" \
  --data-root "$WORK/corpus" --model "$PINNED_4B" --batch-size 8 --max-new-tokens 80 \
  --track-cost --checkpoint "$WORK/checkpoint-60" --output "$WORK/reasoned-60.json"
python scripts/audit_evidence_reading_width.py predict --lock "$WORK.lock.json.gz" \
  --full "$WORK/reasoned-60.json" --output "$WORK/predictions.json.gz"
python scripts/audit_evidence_reading_width.py evaluate --predictions "$WORK/predictions.json.gz" \
  --data-root "$DATA_ROOT" --output "$WORK/results.json.gz"
python scripts/audit_support_disjoint_width.py adjudicate --lock "$WORK.lock.json.gz" \
  --predictions "$WORK/predictions.json.gz" --results "$WORK/results.json.gz" \
  --output "$WORK/decision.json.gz"
```
