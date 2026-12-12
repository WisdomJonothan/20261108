# Test evidence support and explicit temporal conflict in the top three

Keep the same 659 questions, ten ranked documents and exact two excerpts from the completed paired reader. Apply the archived Qwen3-Reranker-0.6B in FP16 with the standard binary scoring format. Use three instructions while holding the query and passages fixed. One asks whether a passage supports a requested fact subject to the question's conditions. The second asks whether the passage explicitly places a requested fact at a conflicting time. The third asks whether the passage explicitly attributes it to a conflicting entity or version. The two conflict instructions distinguish missing evidence from an explicitly incompatible claim.

This introduces a different judgment signal for the candidates that the original direct judge rejects. Preserve the original per-domain edit count and allow either of the two candidates on any query. Compare the previous expanded action policy using only its original five features with adding the pointwise support gap, adding support and the temporal conflict gap, and adding support and the entity/version conflict gap. Each conflict comparison has the same three scored documents per question and one support and one conflict assessment per document. The two original native panels continue to use opposite-panel fits, with a separate target-domain-excluded fit. The independent data reuse the same double-panel native fit and their original labels.

The principal contrast is adding the temporal conflict gap versus the entity/version conflict gap on RETECO, with the support signal, model, document text, fitting protocol and edit counts held fixed. Retain the expanded action policy as the system reference. Advance temporal-conflict features only if they increase native nDCG on both held-out question sets and improve over both the equally costly entity/version control and the old policy in at least one set by +.002 with a positive paired lower bound. Report MuSiQue and temporal news independently. Record full counts and costs for each instruction. Lock predictions before scoring.

## Reproduction

```bash
python scripts/score_head_conflict_checks.py --fixture "$PAIR_FIXTURE" --lock "$PAIR_LOCK" \
  --model "$QWEN3_RERANKER_06B" --checkpoint "$WORK/checkpoints" --output "$WORK/measured.json.gz"
python scripts/eval_head_conflict_checks.py freeze --pair-scores "$PAIR_PREDICTIONS" \
  --prior-gate "$HEAD_QUERY_GATE" --prior-action "$EXPANDED_ACTIONS" --measured "$WORK/measured.json.gz" \
  --archive results/analysis --data-root "$RETECO_DATA" --output "$WORK/predictions.json.gz"
python scripts/eval_head_conflict_checks.py score --predictions "$WORK/predictions.json.gz" \
  --archive results/analysis --data-root "$RETECO_DATA" --external "$INDEPENDENT_LABELS" \
  --output "$WORK/results.json.gz"
```

The paired-reader fixture already holds the original query and the same three sets of excerpts. The scorer verifies byte equality of each excerpt across the earlier pair inputs. Public outputs carry only document IDs, logits and measured costs.
