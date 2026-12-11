# Compare the same four layouts on native and independent evidence pairs

The main factorial experiment uses the original 4B model on RETECO TRAIN. This separate pilot uses the local Qwen2.5 1.5B weights and the same four-layout prompt on those 351 questions, 192 MuSiQue questions and 42 temporal MultiHop-RAG questions. The external candidates come from the earlier RETECO retrieval and BGE transfer. All three fixtures specify four existing outsiders, the fixed rank-eight incumbent and the exact previously selected excerpts. They supply input fingerprints before any new scores. [Original factorial protocol](RANK8_FACTORIAL_LAYOUT_20261211.md) · [Independent retrieval inputs](BOUNDARY_MULTIHOP_REPLICATION_PROTOCOL_20261203.md) · [MuSiQue](https://aclanthology.org/2022.tacl-1.31/) · [MultiHop-RAG](https://arxiv.org/abs/2401.15391)

## Frozen comparison

- Run direct relevance judgment with both independent variations, keeping the same text and answer-C abstention. Use one compact checkpoint and one BF16 batch-eight configuration across all panels. Record exact rendered inputs by dataset and letter mapping. Keep model results, per-panel costs and the original candidate indices for reproduction.
- Test the same placement and answer-letter main effects and interaction defined for the original 4B experiment. Estimate the direction of each on the complete offer population. Report effect distributions separately for the two native reserves, MuSiQue and temporal MultiHop-RAG. Also report conditional challenger-versus-incumbent discrimination where their observed binary labels differ. Grounding and completeness of relevance judgments can differ by collection.
- Compare the fully balanced rank-eight policy with a two-layout diagonal using the compact model's own edit budget. Derive each stratum's action count from the strict diagonal rule requiring a challenger win in both presentations and a mean challenger probability above .5. Reallocate the same number of actions using the mean-probability margin over incumbent and abstention, with stable ties. Test `diagonal`, fixed answer A, fixed second position and `full`; also retain the original ten positions as a control. Freeze all rankings before scoring. Treat the native comparison as a pilot for the larger model and use no official dev or test.
- Score each independent dataset with its own candidates and labels. Use equal hop weighting for MuSiQue and a single stratum for the temporal news subset, with shared-source paired intervals. Native results use official TRAIN domain macro. Report per-query cost for each panel and the incremental number of prompts compared with the two-layout control. The separate independent results probe generalization and do not select the competition configuration.

## Equal-budget follow-up registered before paired outputs

The standard diagonal already balances the main effects of first position and answer A in the arithmetic mean of challenger-versus-incumbent log odds. Their interaction survives that averaging, and arithmetic pooling of class probabilities with an abstention option has additional nonlinear effects. The full factorial measures both. The position contrast includes where the document appears and the position of its corresponding clause in the prompt's answer instructions. [Definition of factorial effects](RANK8_FACTORIAL_LAYOUT_20261211.md) · [Prior selection-bias experiments](https://aclanthology.org/2024.findings-acl.333/)

Read the two diagonal variants for all four candidates. Allow two extra calls on just one candidate, giving ten calls per query in place of sixteen for the full crossing. Use only the observed diagonal to choose which pair receives extra calls. Calculate an offer's margin against incumbent or abstention and its distance from the better of keeping the incumbent and taking the strongest other offer. The main policy subtracts this distance from half the spread between the two observed margins, then chooses the largest value. This prioritizes a candidate when layout sensitivity might plausibly change the query's best action. Controls use the smallest distance, largest spread or a fixed hash. Compare all four at the original action quota and report the same nDCG, helpful and harmful actions, and paired intervals against the eight-call diagonal. Report the full-budget policy as the sixteen-call reference. The replay uses the archived four-cell output and measures exact logical call budgets for its simulated policies. Hardware measurements in the main experiment are for the full executed run.

Pairwise Ranking Prompting already uses reversed document comparisons. Prior work also measures selection sensitivity to option order and answer tokens, and CapCal estimates structural bias through content-free listwise prompts. The question in this follow-up is whether extra readings allocated using the current candidate and its competitors improve the final top ten at a fixed budget. [Pairwise Ranking Prompting](https://aclanthology.org/2024.findings-naacl.97/) · [Order and token sensitivity](https://aclanthology.org/2024.findings-acl.333/) · [CapCal](https://arxiv.org/abs/2604.10150)

## Frozen workload and status

| Cohort | Questions | Four-layout prompts | Unpadded input tokens |
| --- | ---: | ---: | ---: |
| RETECO TRAIN 109 | 109 | 1,744 | 1,316,036 |
| RETECO TRAIN 242 | 242 | 3,872 | 2,853,846 |
| MuSiQue | 192 | 3,072 | 1,189,506 |
| MultiHop-RAG temporal | 42 | 672 | 523,164 |

The RTX 4060 Laptop inference has started. Prompt counts and input-token totals are exactly equal for the two mappings within each panel. The longest rendered prompt contains 2,089 tokens. The larger pinned 4B run retains its existing server slot and protocol. [Input fingerprints and token counts](../results/analysis/compact_factorial_transfer_lock_20261211.json)

The first completed mapping covers all 242 topics in that TRAIN reserve. It executes **1,936** logical prompts in 242 batches, with exactly **1,426,923** visible tokens and **1,609,496** padded positions. Synchronized inference takes **1,286.81 seconds** (5.32 seconds per topic), with 4,042 MiB peak allocated and 7,860 MiB peak reserved. This is the cost of the first mapping on the 242-topic reserve. The paired ranking comparison will use both mappings. [Measured first-stage cost](../results/analysis/compact_factorial_transfer_first_cost_20261211.json)

The token ledger preserves the exact four input lengths per offer. It rechecks both prompt hashes for every panel and uses the frozen extra-read IDs to calculate actual nonpadding token requirements of the simulated ten-call policies. At batch size eight, the locked prompts occupy **6,601,024** padded positions, 12.2% above the unpadded token count. The reporting step checks those totals against the completed GPU run and reports its actual clocks separately. [Per-offer token lengths](../results/analysis/compact_factorial_transfer_token_lengths_20261211.json.gz)

## First completed pilot cohort

Both mappings are complete for the 242 RETECO TRAIN questions. Across its 968 pairs, moving the challenger to the first position raises its challenger-versus-incumbent log odds in **966** pairs. The median main effect is **+1.44 logit units**. Assigning answer A instead of B lowers its log odds in **all 968** pairs, with median **−2.19**. The two effects pull in opposite directions for the diagonal that couples first position to A. The median absolute fully balanced evidence preference is .0625. Its AUC among the 101 pairs with differing judged relevance is .667. These measurements describe this checkpoint and prompt mapping on the fixed offer bank. [Conditional evidence and ranking results](../results/analysis/compact_factorial_transfer_242_scored_20261211.json.gz)

| Compact policy at 10 fixed edits | Logical prompts / question | Domain-macro nDCG@10 |
| --- | ---: | ---: |
| Strict diagonal or mean-pooled diagonal | 8 | .27935 |
| Exchange passage position with answer A held fixed | 8 | .28268 |
| Exchange answer letter with the challenger held second | 8 | .27935 |
| Two extra calls selected by boundary and disagreement | 10 | .27935 |
| Two extra calls selected by disagreement or hash | 10 | .27935 |
| Two extra calls selected by boundary alone | 10 | .27828 |
| All four layouts | 16 | .27935 |

Holding the letter fixed finds two helpful replacements, one in Monero and one in Quant, for **+.00333** nDCG@10 with paired shared-support 95% interval [0, +.00885]. All other arms use the same 10 edits distributed identically across the 13 domains. The unchanged ranking also scores .27935. Both the 10-call combined rule and the 16-call complete rule have zero realized change on this cohort. The 109-question reserve and the two independent datasets are still running under the existing frozen protocol. [Ranks frozen before qrels](../results/analysis/compact_factorial_transfer_242_frozen_20261211.json.gz) · [Paired effects and realized edits](../results/analysis/compact_factorial_transfer_242_scored_20261211.json.gz)

The two executed mappings total **2,570.84 GPU seconds**, or **10.62 seconds per query**, at **0.09413 queries/GPU-second** and **2.95 GPU-hours per thousand**. Peak memory is 4,042 MiB allocated and 7,860 MiB reserved. At the same frozen decisions, the 8-, 10- and 16-call paths use 5,896, 7,411 and 11,793 unpadded tokens per query, respectively. Only the full four-layout clock was measured for this comparison. An independent calculation reproduces all 2,420 query-policy nDCG scores and checks matching per-domain edit quotas. [Exact policy token accounting](../results/analysis/compact_factorial_transfer_242_costs_20261211.json.gz)

## Completed transfer and matched decision budgets

All 585 questions and 9,360 calls are complete. Predictions for both RETECO reserves and both independent datasets were committed before final scoring. The full replay reproduces the first cohort's ranking metrics, edit counts, prompt effects and intervals exactly. Across the 2,340 matched pairs, first position raises the challenger log odds in **2,334** pairs and answer A lowers them in **all 2,340**. The direction transfers across the three data sources with this checkpoint. The original 4B checkpoint favors a different answer assignment on the same native candidates. [Frozen rankings](../results/analysis/compact_factorial_transfer_full_frozen_20261211.json.gz) · [Original 4B factorial](RANK8_FACTORIAL_LAYOUT_20261211.md#original-4b-results)

| Corpus and frozen evaluation panel | Equalized edits | nDCG@10, 8-call diagonal | Fixed letter A, paired delta and shared-support 95% interval | 10-call targeted extra read, delta | 16-call full crossing, delta |
| --- | ---: | ---: | --- | ---: | ---: |
| RETECO TRAIN 242, domain macro | 10 | .27935 | +.00333 [0, +.00885] | .00000 | .00000 |
| RETECO TRAIN 109, domain macro | 8 | .29703 | −.00062 [−.00198, 0] | .00000 | .00000 |
| MultiHop-RAG temporal 42 | 10 | .75513 | +.00352 [0, +.00871] | .00000 | .00000 |
| MuSiQue 192, hop macro | 5 | .68863 | .00000 [0, 0] | .00000 | .00000 |

Fixed A makes two helpful edits in RETECO TRAIN 242, one harmful edit in RETECO TRAIN 109, one helpful edit in MultiHop-RAG and no score-changing edits in MuSiQue. Both extra-reading policies yield identical per-query nDCG to the eight-call diagonal on all four panels. The strict diagonal abstention rule is a separate baseline and is slightly stronger on MuSiQue (+.00077). The finding that transfers is sensitivity to passage position and answer letters. The fixed-letter improvement varies by example and dataset. The current competition ranking rule is retained. [Separate nDCG tables and decisions](../results/analysis/compact_factorial_transfer_full_scored_20261211.json.gz)

| Panel | Calls / q | Input tokens / q | GPU seconds / q | Queries / GPU second | Peak allocated / reserved (MiB) | GPU hours / 1,000 q |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RETECO TRAIN 242 | 16 | 11,793 | 10.62 | .0941 | 4,042 / 7,860 | 2.95 |
| RETECO TRAIN 109 | 16 | 12,074 | 8.28 | .1208 | 3,848 / 7,860 | 2.30 |
| MultiHop-RAG temporal 42 | 16 | 12,456 | 2.01 | .4981 | 3,419 / 7,860 | .56 |
| MuSiQue 192 | 16 | 6,195 | 1.07 | .9374 | 3,319 / 7,860 | .30 |

These are measured clocks for the four-layout workload, at two batches per query on the RTX 4060 Laptop. The eight- and ten-call paths use subsets of the frozen output, with their exact nonpadding token counts recorded separately. No paid API was used. The device cost per thousand questions is the panel's GPU hours multiplied by the device-hour rate. [Per-policy token ledger](../results/analysis/compact_factorial_transfer_full_costs_20261211.json.gz)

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
python scripts/audit_compact_layout_token_cost.py score \
  --tokens results/analysis/compact_factorial_transfer_token_lengths_20261211.json.gz \
  --predictions "$WORK/frozen.json.gz" --output "$WORK/token-cost.json.gz"
```
