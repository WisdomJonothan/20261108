# Read thirty more documents and separate candidate access from fusion scale

Keep the original mxbai top 100 on each of the existing 183 support-disjoint RETECO TRAIN topics. Compare two ways to supply exactly 30 more documents from raw mxbai ranks 101–300. The raw control uses ranks 101–130. The guided policy adds raw reciprocal-rank credit to the mean reciprocal-rank credit from the four cached organizer query guidance views, with offset 60 and zero credit for an absent document. Ties preserve the original mxbai order. The matched-question view is excluded from the guidance aggregate. Measure the union once with the original held-out BGE snapshots and full document window recipe. Also remeasure raw rank 30 to check input and score consistency. Use no relevance labels during candidate selection or inference. [Roster](SUPPORT_DISJOINT_WIDTH_20261212.md) · [Existing views](OFFICIAL_QUERY_GUIDANCE_RETRIEVAL_20261212.md#matched-prompt-components)

For each 130-document selection, compare standardizing scores on the original 100 documents with standardizing on its entire 130. Both comparisons share the same original 100-document baseline. The candidates retain their original dense scores, and cached BGE scores for the original 100 are shared in every comparison. Compare CE-only rankings at 100 and both 130 widths as a diagnostic. The primary comparison is guided versus raw supplementation using the original 100-document scales, so both arms use the same ranking scale and expensive document budget. Also compare expanded candidate access directly to the original 100. Report judged admissions, departures, rank changes of retained positives, the candidate-pool upper bound and observed nDCG@10. Report step coverage and inference costs for the logical arms and deduplicated union separately. The existing 183 topics provide a new measured candidate comparison on a reused TRAIN roster. Formal dev and test are outside the trial. An advance to separate confirmation requires a primary gain of at least .005 with a positive lower shared-support bound and a gain over the original 100 under the same scale.

## Reproduce

Use the retained cross-fit snapshots and original raw mxbai TRAIN ranks. Set `FIT_ROOT` to the existing three fold directories, `DATA_ROOT` to the directory that contains the thirteen domain folders, `BASE_BGE` to the original reranker checkpoint, and `WORK` to a fresh path. Each fold scorer saves a resumable checkpoint.

```bash
ARCHIVE=results/analysis
BASELINE="$ARCHIVE/deep_cutoff_bge_base_20261213.json.gz"
python scripts/eval_wide_candidate_delivery.py prepare \
  --baseline "$BASELINE" --subset "$ARCHIVE/evidence_reading_width_183_lock_20261212.json.gz" \
  --guidance "$ARCHIVE/official_query_guidance_factorial_predictions_20261212.json.gz" \
  --runs "$ORIGINAL_RUNS" --crossfit "$FIT_ROOT" --work "$WORK" --output "$WORK/lock.json.gz"
for fold in 0 1 2; do
  python scripts/score_query_fusion_ce.py --inputs "$WORK/fold$fold-inputs.private.json.gz" \
    --data-root "$DATA_ROOT" --model "$BASE_BGE" \
    --trainable-snapshot "$FIT_ROOT/fold$fold/results/ce_ft/crossfit/epoch1-trainable.safetensors" \
    --gpu-fraction 0.45 --stream-domains --retain-window-scores \
    --checkpoint "$WORK/fold$fold-progress.private.json.gz" --output "$WORK/fold$fold-scores.json.gz"
done
python scripts/eval_wide_candidate_delivery.py freeze --baseline "$BASELINE" \
  --prepared "$WORK/lock.json.gz" --archive "$ARCHIVE" --crossfit "$FIT_ROOT" --work "$WORK" \
  --output "$WORK/predictions.json.gz"
python scripts/eval_wide_candidate_delivery.py score --data "$DATA_ROOT" \
  --predictions "$WORK/predictions.json.gz" --output "$WORK/scores.json.gz"
python scripts/eval_wide_candidate_delivery.py bounds --data "$DATA_ROOT" \
  --predictions "$WORK/predictions.json.gz" --output "$WORK/bounds.json.gz"
```
