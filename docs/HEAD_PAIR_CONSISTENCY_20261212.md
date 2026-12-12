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

## Registered results

| Panel | Original | Balanced direct | Indirect check | Utility projection | First-rank corrections / losses for indirect check |
| --- | ---: | ---: | ---: | ---: | ---: |
| RETECO TRAIN 183 | .33591 | .33568 | .33640 | .33609 | 13 / 11 |
| RETECO TRAIN 242 | .27935 | .30109 | .30726 | .30287 | 24 / 19 |
| Independent MuSiQue 192 | .66967 | .67666 | .68244 | .67867 | 17 / 7 |
| Independent MultiHop-RAG temporal 42 | .77152 | .74157 | .73789 | .73916 | 3 / 9 |

| Panel | Indirect check minus original, paired shared-support 95% interval | Indirect check minus direct on identical edited queries, paired interval |
| --- | ---: | ---: |
| RETECO TRAIN 183 | +.00050 [-.01037, +.01143] | +.00084 [-.00068, +.00288] |
| RETECO TRAIN 242 | +.02792 [+.00815, +.05025] | +.00085 [-.00193, +.00401] |
| Independent MuSiQue 192 | +.01276 [+.00079, +.02526] | +.00122 [.00000, +.00409] |
| Independent MultiHop-RAG temporal 42 | -.03362 [-.08437, -.01081] | -.00634 [-.02868, +.02967] |

On the 242-topic RETECO panel the gain versus the original order remains **+.01763** without its one-topic IOTA domain. The 183-topic registration panel misses both advancement requirements. At fixed edit queries, the existing pointwise judge scores .33533, .30839, .66949 and .73841 respectively. The new reader judgments help MuSiQue in the matched comparison against pointwise scores. The temporal-news result highlights the risk of changing the first result even with corroboration by a third candidate.

The indirect and direct signs disagree on **41/366**, **75/484**, **65/384** and **22/84** evaluated rank-one comparisons. On the unequal-relevance pairs their correct-direction counts are respectively **74 vs 73**, **100 vs 97**, **179 vs 190** and **26 vs 27**. Correcting preferences through a third document does change the decisions, with no consistent increase in pair accuracy. The ideal gains for moving only rank two or three into first place are **+.05239**, **+.06194**, **+.05752** and **+.05838** respectively.

| Panel | Prompts/query | Input tokens/query | Scoring seconds/query | Questions/GPU second | Peak allocated GiB | GPU hours/1,000 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RETECO TRAIN 183 | 6 | 4,319 | .800 | 1.25 | 8.48 | .222 |
| RETECO TRAIN 242 | 6 | 4,589 | .863 | 1.16 | 8.66 | .240 |
| Independent MuSiQue | 6 | 2,241 | .397 | 2.52 | 8.03 | .110 |
| Independent MultiHop-RAG | 6 | 4,637 | .736 | 1.36 | 8.08 | .204 |

One RTX 3090 processed **3,954** logical prompts and **2,526,048** input tokens in **507** batches. The measured scoring time was **462.37 seconds**, and the end-to-end process took **484.78 seconds** including weight identity checks and initialization. Peak reserved memory was **10.78 GiB**. There were zero generated tokens and zero paid API calls. Every panel reproduces the local tokenizer preflight counts. A separate replay checked the SHA-256, fixed document IDs, the at-most-one head exchange, and matched edit flags for all 659 questions. [Frozen paired probabilities](../results/analysis/head_pair_consistency_predictions_20261212.json.gz) · [Metrics and cost](../results/analysis/head_pair_consistency_results_20261212.json.gz)

### Exploratory quota results

The indirect check minus the direct control at the same per-domain number of edits is **−.00001** [−.00505, +.00477] on 183 RETECO TRAIN queries and **+.00553** [−.00001, +.01249] on the 242-query panel. On MuSiQue and temporal news the corresponding differences are **+.00626** [−.00150, +.01426] and **−.00906** [−.03718, +.02999]. Most of the observed advantage over the direct chooser on the 242-topic and MuSiQue panels is associated with choosing which questions to edit. Choosing a different promoted document on the same questions changes macro nDCG by only +.00085 and +.00122. The quota control matches each domain exactly and reproduces all point estimates and shared-support intervals from the registered comparisons. [Frozen quota decisions](../results/analysis/head_pair_consistency_quota_predictions_20261212.json.gz) · [Equal-count outcomes](../results/analysis/head_pair_consistency_quota_results_20261212.json.gz)
