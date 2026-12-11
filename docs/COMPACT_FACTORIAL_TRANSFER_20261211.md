# Compare the same four layouts on native and independent evidence pairs

The main factorial experiment uses the original 4B model on RETECO TRAIN. This separate pilot uses the local Qwen2.5 1.5B weights and the same four-layout prompt on those 351 questions, 192 MuSiQue questions and 42 temporal MultiHop-RAG questions. The external candidates come from the earlier RETECO retrieval and BGE transfer. All three fixtures specify four existing outsiders, the fixed rank-eight incumbent and the exact previously selected excerpts. They supply input fingerprints before any new scores. [Original factorial protocol](RANK8_FACTORIAL_LAYOUT_20261211.md) · [Independent retrieval inputs](BOUNDARY_MULTIHOP_REPLICATION_PROTOCOL_20261203.md) · [MuSiQue](https://aclanthology.org/2022.tacl-1.31/) · [MultiHop-RAG](https://arxiv.org/abs/2401.15391)

## Frozen comparison

- Run direct relevance judgment with both independent variations, keeping the same text and answer-C abstention. Use one compact checkpoint and one BF16 batch-eight configuration across all panels. Record exact rendered inputs by dataset and letter mapping. Keep model results, per-panel costs and the original candidate indices for reproduction.
- Test the same placement and answer-letter main effects and interaction defined for the original 4B experiment. Estimate the direction of each on the complete offer population. Report effect distributions separately for the two native reserves, MuSiQue and temporal MultiHop-RAG. Also report conditional challenger-versus-incumbent discrimination where their observed binary labels differ. Grounding and completeness of relevance judgments can differ by collection.
- Compare the fully balanced rank-eight policy with a two-layout diagonal using the compact model's own edit budget. Derive each stratum's action count from the strict diagonal rule requiring a challenger win in both presentations and a mean challenger probability above .5. Reallocate the same number of actions using the mean-probability margin over incumbent and abstention, with stable ties. Test `diagonal`, fixed answer A, fixed second position and `full`; also retain the original ten positions as a control. Freeze all rankings before scoring. Treat the native comparison as a pilot for the larger model and use no official dev or test.
- Score each independent dataset with its own candidates and labels. Use equal hop weighting for MuSiQue and a single stratum for the temporal news subset, with shared-source paired intervals. Native results use official TRAIN domain macro. Report per-query cost for each panel and the incremental number of prompts compared with the two-layout control. The separate independent results probe generalization and do not select the competition configuration.

## Frozen workload and status

| Cohort | Questions | Four-layout prompts | Unpadded input tokens |
| --- | ---: | ---: | ---: |
| RETECO TRAIN 109 | 109 | 1,744 | 1,316,036 |
| RETECO TRAIN 242 | 242 | 3,872 | 2,853,846 |
| MuSiQue | 192 | 3,072 | 1,189,506 |
| MultiHop-RAG temporal | 42 | 672 | 523,164 |

The RTX 4060 Laptop inference has started. Prompt counts and input-token totals are exactly equal for the two mappings within each panel. The longest rendered prompt contains 2,089 tokens. The larger pinned 4B run retains its existing server slot and protocol. [Input fingerprints and token counts](../results/analysis/compact_factorial_transfer_lock_20261211.json)

## Reproduction

Use the earlier native rank-eight fixture and its source lock, and the independent preflight fixture from the joint evidence study. The same private text inputs are reused without newly sampled questions. External scoring reuses the published relevance IDs from the earlier independent study and verifies the complete identity set and unchanged top ten in each external cohort.

```bash
python scripts/run_compact_rank8_layout.py prepare --native "$NATIVE" --native-lock "$NATIVE_LOCK" \
  --external "$INDEPENDENT" --external-lock "$INDEPENDENT_LOCK" --model "$QWEN_1P5B" \
  --output "$WORK/lock.json"
python scripts/run_compact_rank8_layout.py infer --native "$NATIVE" --native-lock "$NATIVE_LOCK" \
  --external "$INDEPENDENT" --external-lock "$INDEPENDENT_LOCK" --model "$QWEN_1P5B" \
  --lock "$WORK/lock.json" --checkpoint "$WORK/checkpoints" --output "$WORK/predictions.json"
python scripts/score_compact_rank8_layout.py freeze --live "$WORK/predictions.json" \
  --lock "$WORK/lock.json" --output "$WORK/frozen.json.gz"
python scripts/score_compact_rank8_layout.py score --predictions "$WORK/frozen.json.gz" \
  --data-root "$DATA_ROOT" --archive results/analysis --output "$WORK/results.json.gz"
```
