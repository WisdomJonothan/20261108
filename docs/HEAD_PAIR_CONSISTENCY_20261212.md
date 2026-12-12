# A third document as a check on a proposed first-rank swap

Fix the original front three candidates and full ten on the same two previously evaluated RETECO TRAIN panels, plus the separate MuSiQue and MultiHop-RAG temporal news panels. Use the original 14-document external evidence consensus and the maintained archived RETECO ranks. Pin the same Qwen3-4B-Instruct-2507 checkpoint in BF16. Compare all three document pairs in both presentation orders, using the same two dispersed excerpts from each document and the original query. The A/B/C choices distinguish the preferred passage and abstention. Six prompts per question are identical across all decision policies. Averaging aligned log probabilities balances the two presentations. No assumption about zero residual layout bias is needed in this comparison.

For each candidate at rank two or three, compare its direct preference against rank one and its indirect preference computed by summing the aligned pairwise log odds through the third document. The proposed policy uses the smaller of the direct preference (with abstention as a competitor) and the indirect preference. Select the largest positive gain after weighting by the nDCG rank discount change and swap the candidate with rank one. Direct-only uses its own pair while a closed-form additive utility projection of the same three observations is a secondary policy, with the direct abstention penalty retained. At exactly the same edited queries, compare the chosen candidate with the candidate proposed by the direct preference and by the existing pointwise reader. Each arm can make only one rank-one swap and retains the same ten documents. Ties retain the original order unless both selected margins are positive and equal, in which case the earlier candidate is used.

Primary result is the domain-macro comparison between the indirect check and the matched direct chooser on the 183-topic RETECO TRAIN panel. Advance if the linked policy raises nDCG@10 by at least +.002 over both the matched direct chooser and the original order, with positive paired lower bounds on both contrasts. Report the 242-topic result and both independent tasks individually. Save scored pair probabilities and prediction IDs, rank-one corrections and losses, shared-support paired intervals, and an ideal gain for a single swap with rank two or three. Record prompt cost and original model identity. Freeze ranks before joining the evaluation labels. No official dev or hidden test examples enter the study.

## Hardware launch and prompt preflight

A label-free tokenizer pass verified the fixed six prompts per topic. The 183- and 242-query RETECO runs have **790,428** and **1,110,598** input tokens. The independent MuSiQue and temporal news inputs have **430,256** and **194,766**. Total prompts are **3,954** across **659** questions, with a maximum of **1,797** input tokens. The remote RTX 3090 uses the original 4B weight fingerprints, BF16, and batch eight. [Locked topic ordering](../results/analysis/head_pair_consistency_lock_20261212.json.gz)

The additive projection and cycle diagnostic are related to HodgeRank's separation of additive utilities and inconsistent comparisons. The experiment isolates whether an indirect comparison improves the actual rank-one decision relative to direct evidence under a matched number of edits. [Statistical ranking and combinatorial Hodge theory](https://doi.org/10.1007/s10107-010-0419-x)

## Reproduction

```bash
python scripts/eval_head_pair_consistency.py prepare --archive results/analysis \
  --reader-work "$ORIGINAL_READER_EXPERIMENTS" --fixture "$WORK/fixture.private.json.gz" \
  --output "$WORK/lock.json.gz"
python scripts/eval_head_pair_consistency.py infer --fixture "$WORK/fixture.private.json.gz" \
  --lock "$WORK/lock.json.gz" --model "$ORIGINAL_4B" --checkpoint "$WORK/checkpoints" \
  --batch 8 --output "$WORK/live.json"
python scripts/eval_head_pair_consistency.py freeze --live "$WORK/live.json" \
  --lock "$WORK/lock.json.gz" --output "$WORK/predictions.json.gz"
python scripts/eval_head_pair_consistency.py score --predictions "$WORK/predictions.json.gz" \
  --data-root "$RETECO_DATA" --external "$INDEPENDENT_LABELS" --archive results/analysis \
  --output "$WORK/results.json.gz"
```

The original reader experiment directory holds the four locked query manifests and corpus subsets used by the wide evidence runs. Private prompt text stays in the fixture. Frozen public results include model probabilities, document IDs, and measured costs.

### Exploratory equal-volume direct replay

After scoring the registered comparisons, freeze a separate control that selects the same number of edited queries as the indirect-check rule in each domain. Rank each query by its strongest positive direct margin times the rank discount change. Use the direct choice on queries admitted by this quota. This control shares the exact score bank and the same overall edit volume, but permits different edited queries. Report its effect separately from the registered same-queries comparison. This replay uses no new inference or label-informed selection.
