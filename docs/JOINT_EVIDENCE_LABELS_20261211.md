# Distinguish shared evidence from complementary evidence in a replacement

The fixed rank-eight read changes behavior when it rewards a new evidence item, and the score-only calibration struggles to identify which swaps change judged relevance. The earlier four-outcome joint prompt distinguished incumbent-only, challenger-only, both and neither in a different rank-five pilot. Here the text judge separates cases where both passages provide the same requested facts from cases where both provide distinct requested facts. Test whether the distinction helps it tell a genuine challenger-only correction from the other ways that two passages can look different. [Prior four-outcome prompt](JOINT_SWAP_SUPPORT_20261124.md) · [Rank-eight reading experiment](RETAINED_EVIDENCE_PAIR_20261211.md) · [Score-only calibration](REPLACEMENT_RELEVANCE_20261211.md)

## Frozen test

- Use the original four mean-rank nominees, rank-eight incumbent, query and exact document excerpts for all 351 questions in RETECO TRAIN's 109- and 242-question reserves. Keep the original starting list and comparison directions. Use the pinned Qwen3-4B-Instruct-2507 checkpoint, BF16 and batch eight. Score four comparisons in both display orders for every question. Neither official dev nor test participates.
- Compare four outcomes, five outcomes by splitting the both-supported category, and a matched five-outcome control that splits the neither-supported category by distinct levels of topicality. The same letter always marks first-only and second-only. The four common letters retain their order and the extra alternative comes last. Both alternative splits retain the requirement that support respects the applicable entity, event, version and time conditions. A passage can support any requested part.
- Merge the split classes back into their original category before deciding a swap. Require challenger-only to lead in both presentation directions and average above .5. Choose the strongest approved entrant, keep its location fixed, and otherwise abstain. Compare against the earlier three-choice direct reading, whose predictions are already frozen. As a diagnostic, also assign every arm the same number of per-domain actions as the four-outcome arm using its largest challenger-only margins. The matched count separates selection from overall caution.
- Test the rank-eight nDCG change and paired intervals at equal domain weights. Report four-outcome accuracy, helpful and harmful actions, retained and newly covered annotated steps, and whether the two-support interpretation distinguishes pairs where the two documents support different annotated steps. The last endpoint uses pairs where both documents have recorded step support and measures document-level annotations. They can include evidence outside the displayed excerpt. Step labels and relevance judgments enter only after freezing probabilities.
- By default score all three modes in one GPU job, retaining domain and mode checkpoints. Count logical prompts, physical forwards, actual and padded tokens, inference seconds, memory, throughput and GPU-hours per thousand. Match document inputs and calls. Instruction length can differ across arms and is included in the ledger. Advance only with positive nDCG effects in both native reserves against four outcomes and the neither-split control, plus a positive pooled shared-evidence interval against both. A passing comparison warrants a separately frozen transfer on independent corpora.

## Preflight and reproduction

Every mode renders **2,808** prompts across 351 questions. The four-outcome, both-split and neither-split modes use **2,124,253**, **2,169,181** and **2,183,221** input tokens, respectively. The longest rendered prompt has **2,124** tokens. Candidate texts, queries and presentation directions are byte-identical across modes. The abstention smoke replay reproduces **.27339** for the unchanged rankings and **.27401** for the archived direct comparator. GPU execution with the original 4B checkpoint has started. [Input fingerprints and exact token counts](../results/analysis/joint_evidence_labels_lock_20261211.json)

```bash
python scripts/audit_joint_evidence_labels.py prepare --fixture "$retained_fixture" \
    --source-lock results/analysis/retained_evidence_pair_lock_20261211.json \
    --tokenizer "$qwen_4b" --output "$work/joint-lock.json"
python scripts/audit_joint_evidence_labels.py infer --fixture "$retained_fixture" \
    --lock "$work/joint-lock.json" --model "$qwen_4b" --checkpoint "$work/joint-checkpoints" \
    --output "$work/joint-predictions.json"
python scripts/audit_joint_evidence_labels.py score --data-root "$data" \
    --lock "$work/joint-lock.json" --predictions "$work/joint-predictions.json" \
    --baseline results/analysis/retained_evidence_pair_pinned_predictions_20261211.json.gz \
    --output "$work/joint-results.json.gz"
```
