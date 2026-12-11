# Does visible retained evidence improve one-document decisions?

The four-offer experiment found different discovery effects in its two RETECO reserves. Its fixed rank-eight swap lost .00287 nDCG even when both existing scorers supported the edit. Freeze the mean-rank offers and test the missing decision directly with the original 4B reader. The earlier list-conditioned experiment combined scores from separately judged requirements. Here the same reader compares the proposed exchange while seeing a common pair of retained passages. [Four-offer experiment](RESERVE_EVIDENCE_SLOTS_20261211.md) · [Prior list-conditioned scoring](LIST_CONDITIONED_EVIDENCE_ADMISSION_20261128.md)

## Fixed comparison

- Use all 109 and 242 RETECO TRAIN reserve questions, exactly the four frozen mean-rank nominees per question, and the same original rank-eight incumbent. Retain the other nine results and their ranks. Read identical query-focused excerpts of the nominee and incumbent in both display orders. The context arms also read the same best query-matched excerpt from each of the original first two results. These two excerpts represent a fixed, partial view of the retained list. Cut queries and all excerpts at the same boundaries in every arm. Keep bodies, relevance judgments, and corpus ownership separate from the prompt instruction.
- Use three prompts with the same 4B checkpoint. The direct arm judges usefulness on the original query from the candidate pair. The contextual-relevance control attaches the two retained excerpts and keeps the direct comparison objective. The contribution arm receives exactly the same texts as the contextual control and asks which candidate contributes credible evidence beyond the retained excerpts, with ties or insufficient evidence mapped to abstention. Match pair calls, batch size and display orders. Measure differences in token length.
- Approve a nominee if it wins both orders with no exact tie and its mean challenger probability exceeds .5. Choose the approved nominee with highest mean probability, breaking ties by frozen offer order. Replace only rank eight. Abstain if none pass. Compare against the unchanged list and the archived two-ranker rank-eight policy. Report domain-macro nDCG, helpful and harmful exchanges, positive-document admission/removal, two-order agreement, and shared-evidence and topic-family intervals. Report full sample sizes and cite a distinct one-per-reserve local smoke check if used.
- The primary contrast is contribution versus contextual relevance. Advancement requires positive contribution-minus-context and contribution-minus-current on both full TRAIN reserves, and a shared-evidence lower interval above zero for the primary contrast on the pooled 351. Prompt selection and the score rule use no official dev data. Preserve rankings and probabilities before joining labels. Run a separate transfer using each independent corpus if the native comparison justifies evidence-budget expansion.

## Reproduction

The public lock contains question and document identifiers, hashes and the frozen comparison lists. Preparation reconstructs the private corpus excerpts. Passing `--smoke` selects one fixed question from each reserve by hashing its identifiers.

```bash
python scripts/audit_retained_evidence_pair.py prepare --data-root "$data" \
    --prior results/analysis/reserve_evidence_slots_predictions_20261211.json.gz \
    --fixture "$work/retained.private.json" --output "$work/retained-lock.json"
python scripts/audit_retained_evidence_pair.py infer --fixture "$work/retained.private.json" \
    --lock "$work/retained-lock.json" --model "$qwen_4b" --pinned --batch 8 \
    --checkpoint "$work/retained-checkpoints" --output "$work/retained-predictions.json"
python scripts/audit_retained_evidence_pair.py score --data-root "$data" \
    --lock "$work/retained-lock.json" --predictions "$work/retained-predictions.json" \
    --output "$work/retained-results.json.gz"
```
