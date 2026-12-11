# Verify the original consensus on the same 26 topics end to end from shortlists

The maintained RETECO dev ranks already replay with archived neural scores. Individual restored models have also run on different frozen samples. The rehearsal here tests how live numerical differences combine on the same questions when they jointly determine the ten-document reference, the next fourteen documents to read, and the final export. It starts with frozen 30- and 60-document shortlists from the maintained system. [Archived replay](EVIDENCE_REASONER_20261125.md#rebuild-the-maintained-public-dev-trec-files) · [Original weight checks](POINTWISE_CHECKPOINT_REPLAY_20261211.md)

- Reuse the previously locked 26 wide-pointwise topics, two per domain. Use a corpus subset covering all sixty candidate IDs and only the original question IDs and text. The official qrel files are absent from both the prepared input subset and the runner. Rebuild the 4B temporal and dispersed view inputs from text. Match every topic's original unpadded prompt token counts against the archived ledger before proceeding.
- Use the restored 4B pointwise weights and measure both reference views on the same 26 topics at batch eight, BF16 and left padding. Read the independently verified live Qwen3-Reranker-8B and Yuanbao results for these same topic pairs. Check input and checkpoint identity. Report any numerical differences from the separately archived score banks without forcing them to match.
- Recompute the ten-document reference using the original TRAIN-fitted parameters, then regenerate the fourteen-document manifest using both live wide-list model outputs. Score all selected documents with the original pinned Qwen3-4B-Instruct-2507 direct grade, generation and post-generation grade. Run the standard four-vote fusion and verified head rule, export by domain and run the strict label-free validator. Compare the reference and the evidence reads and final ranks to the existing dev archive. Report exact order and member-set agreement and the observed workload for each live stage.
- Archive ranks and check their differences separately from all relevance metrics. The rehearsal conditions cover the live shortlist-to-TREC portion of the submission. The existing original dense and 8B shared-reference experiments validate earlier stages on their own fixed samples. [Maintained stages and replay](SUBMISSION.md#current-040674-configuration) · [8B shared-reference replay](ANCHOR_CHECKPOINT_REPLAY_20261211.md)

## Prepared inputs

The two reference views match the recorded number of input tokens separately on all 26 topics. The temporal view has 780 prompts and 383,706 input tokens. The dispersed view has 780 prompts and 445,686 input tokens. The original narrow and wide candidate lists reconstruct, and the archive replay produces the expected evidence inputs and final rankings for all 26 topics. The original 8B replay supplies the remaining live wide scores. [Input and output hashes](../results/analysis/live_consensus_chain_lock_20261211.json)

The live 8B output has arrived. Its 1,560 logits and all 26 candidate orders exactly reproduce the archived wide-list scores. This clears the external scoring dependency for the joined rehearsal. [Original 8B replay](POINTWISE_CHECKPOINT_REPLAY_20261211.md#original-8b-replay-completed)

The server verified the input files by SHA-256. The cached-input software check reproduced all 260 expected final positions before the live run.

## Live result

The live rehearsal exports **260 ranked positions for 26 questions across all 13 domains**, with zero format errors and relevance judgments disabled. It reproduces the full reference order on **17/26** topics, the fourteen-document read set on **24/26**, the final ten-document set on **20/26**, and the final order on **14/26**. The live and archived rankings agree at **213/260** individual positions. Six final orders change despite identical evidence IDs and read order, and three of those changes alter final membership. [Live comparison and costs](../results/analysis/live_consensus_chain_comparison_20261211.json) · [Format audit](../results/analysis/live_consensus_chain_format_20261211.json)

Across 780 reference scores per view, 474 temporal and 466 dispersed logits differ from the archive. Their largest absolute changes are 0.4375 and 0.3125. The separate 8B wide-list output exactly matches the archive on the same questions. The final rank counts therefore record variability under the joined original-checkpoint run. This rehearsal starts at the locked shortlist boundary and compares ranked outputs without relevance judgments. [Independent stage and counter verification](../results/analysis/live_consensus_chain_verified_20261211.json)

Replaying the six changed orders on identical evidence inputs restores four original orders by substituting the archived explanation-based grades alone. Restoring only the direct grades restores one. [Crossed score and rank audit](LIVE_CHAIN_SCORE_ATTRIBUTION_20261211.md)

The measured shortlist-to-export stages account for **222 logical evaluations**, **126,605 input tokens** and **33.67 summed GPU seconds per question**, equivalent to **0.02970 questions/GPU-second** and **9.35 GPU-hours per thousand**. Peak allocated and reported reserved memory are 16,649 MiB and 19,194 MiB. These costs sum the component clocks, including the separately run 8B and Yuanbao outputs on these same questions. Local inference incurs zero paid API calls. [Verified hardware ledger](../results/analysis/live_consensus_chain_verified_20261211.json)

## Reproduction

Point `SHORTLISTS` to the earlier archive reconstruction with `reference30.json`, `wide60.json`, `pending.json` and `reasoner14.json`. Set `ARCHIVE` to `results/analysis`, `POINTWISE_TOKENIZER` to the verified tokenizer, and `WORK` to a fresh directory. The already measured Yuanbao file and exact live 8B replay provide the remaining pointwise inputs. Use the original pinned models for each inference command.

```bash
python scripts/audit_live_consensus_chain.py prepare --archive "$ARCHIVE" \
  --shortlists "$SHORTLISTS" --data-root "$DATA_ROOT" --tokenizer "$POINTWISE_TOKENIZER" \
  --work "$WORK" --output "$WORK.lock.json"

python scripts/audit_pinned_pointwise_models.py infer --variant 4b --model "$REF_4B" \
  --checkpoint-lock "$ARCHIVE/maintained_pointwise_checkpoint_lock_20261211.json" \
  --source "$WORK/reference-input.private.json.gz" --input-lock "$WORK/reference-lock.json" \
  --output "$WORK/reference-live.json"

python scripts/audit_live_consensus_chain.py assemble --lock "$WORK.lock.json" --work "$WORK" \
  --reference "$WORK/reference-live.json" --wide "$WIDE_8B_LIVE" --junior "$YUANBAO_LIVE"

python scripts/eval_evidence_reasoner.py score --manifest "$WORK/live-reasoner14.json" \
  --data-root "$WORK/data" --model "$EVIDENCE_4B" --batch-size 8 --max-new-tokens 80 --track-cost \
  --checkpoint "$WORK/evidence-checkpoints" --output "$WORK/evidence-live.json"

python scripts/prepare_maintained_evidence.py complete --pending "$WORK/live-pending.json" \
  --grades "$WORK/evidence-live.json" --out "$WORK/final-trec"

python scripts/validate_submission.py --runs "$WORK/final-trec/*.trec" --data-root "$WORK/data" \
  --split dev --no-qrels --all-domains --exact-count 10 --json "$WORK/format-audit.json"

python scripts/audit_live_consensus_chain.py compare --lock "$WORK.lock.json" --work "$WORK" \
  --runs "$WORK/final-trec" --reference "$WORK/reference-live.json" --wide "$WIDE_8B_LIVE" \
  --junior "$YUANBAO_LIVE" --grades "$WORK/evidence-live.json" --output "$WORK/chain-comparison.json"
```
