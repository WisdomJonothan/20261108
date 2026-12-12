# Freeze the support boundary before testing new source pairs

The original thirteen RETECO TRAIN sources often give the higher score to the supported claim and still give a positive yes-minus-no logit to both claims. Fit one threshold per instruction using only those original thirteen paired claims. Maximize balanced accuracy on that pilot, using the threshold nearest zero to break ties. Apply it with the same model and prompt to the independently authored pairs for the other twenty-six selected official TRAIN documents. Both paired claims use the same source excerpt. The authorship procedure and model remain the same as in the pilot. We report the complete second block and a strict comparison excluding questions in a shared topic family or a shared positive-support component, and any repeated document from the first block. The native diagnostic uses authored claims, while RETECO ranking uses the original questions and qrels. [Thirteen-source pilot](GROUNDED_TIME_PAIRS_PREPARATION_20261202.md#source-review-across-all-thirteen-domains)

Also apply these frozen thresholds to the established MuSiQue reciprocal support set. Its labels come from the benchmark authors. Each original question is paired with two original paragraphs, and the support roles reverse in a linked original question. Reuse all 248 unique query–paragraph measurements for the 116 cases. Use the same Qwen checkpoint and instructions as on the native diagnostic, with the original natural question filling the query field. The topical instruction is the main comparison on this natural format. No threshold is fitted to MuSiQue. Average the two combinations of its one repeated question pair, then weight the resulting 115 distinct pairs equally. Report pairwise preference, binary balanced accuracy, evidence and distractor acceptance, and uncertainty across connected groups that share a question or paragraph. This is a cross-task test of the decision boundary, measured separately from full-corpus ranking. [Established independent label protocol](RECIPROCAL_SUPPORT_PROTOCOL_20261203.md)

## Held-out native claims and independent MuSiQue

The remaining source review covers **26** original TRAIN positives and **43** verified spans. Two documents share a question family and component with the pilot. Excluding them leaves **24** source pairs in **21** components. Across the complete 39-source review, 17 explicitly support a requested component, with the other 22 supplying historical examples, a reference anchor, advice or procedures, related temporal quantities, or an identifier. These counts describe the selected review package. [Remaining source review](../results/analysis/grounded_role_review_26_20261213.json) · [Fixed native inputs](../results/analysis/grounded_role_26_lock_20261213.json.gz)

| Instruction | Native 24, default → pilot boundary | MuSiQue 115, default → RETECO boundary | MuSiQue relative preference |
| --- | ---: | ---: | ---: |
| Topical | 52.08% → 60.42% | 64.24% → 51.52% | 80.22% |
| Event and time support | 52.08% → 60.42% | 63.26% → 50.43% | 74.35% |
| Generic factual support | 50.00% → 58.33% | 63.91% → 52.17% | 75.22% |

For the topical instruction, the RETECO boundary reduces accepted unsupported claims from **23 to 10**, while accepted supported claims fall from **24 to 15**. The same numeric boundary on MuSiQue reduces accepted distractors from **26.96% to 0%** and accepted supporting passages from **55.43% to 3.04%**. MuSiQue has 21 connected groups and its two largest hold 70 question pairs. The topical cross-corpus change has a shared-component interval of −.2500 to +.0033. Under the same model and instruction, a directionally useful preference survives the change from authored claim contrasts to natural evidence questions. The fitted absolute score boundary does not survive the format change. [Native scores](../results/analysis/grounded_role_26_results_20261213.json.gz) · [Measured natural judgments](../results/analysis/musique_role_threshold_results_20261213.json.gz)

As a label-aware check, even the best single boundary for the topical scores in each evaluated dataset would achieve **62.50%** on native and **67.50%** on MuSiQue. Allowing a different ideal boundary for each comparison gives **89.58%** and **90.00%**. When a correct score lies above the incorrect score, a boundary between them can separate both decisions. When the order reverses or ties, any threshold can get at most one of the two labels correct. These calculations diagnose the gap. The actual decisions use the pilot threshold. [Independent boundary audit](../results/analysis/support_boundary_gap_20261213.json.gz)

At half coverage, choose which pairwise preferences to act on by the absolute difference between the two scores or by the larger raw score. Use the same budget for both rules and give fractional credit at the confidence tie on the boundary. With the topical instruction the margin gives **91.67%** vs **79.17%** selective accuracy on the strict native set, and **95.65%** vs **91.74%** on MuSiQue. These are matched coverage diagnostics, with the rank winner unchanged on every evaluated pair. Each corpus sets the budget from its own comparison count. [Paired results at four coverage levels](../results/analysis/support_boundary_coverage_20261213.json.gz)

## Measured costs

| Separate measurement | Model inputs | Prompt tokens | Scoring seconds | Wall seconds including startup | Peak allocated | Scoring hours per thousand units |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RETECO, 26 source pairs | 156 | 52,518 | 7.08 | 49.67 | 1.28 GiB | .076 |
| MuSiQue, 95 unique questions | 744 | 177,483 | 18.45 | 55.51 | 1.23 GiB | .054 |

Scoring on the RTX 4060 Laptop includes tokenizing and synchronized model forwards. That is about **6 inputs, 2,020 tokens and .272 scoring seconds per native source pair**, and **7.83 inputs, 1,868 tokens and .194 seconds per independent question**. Paid API calls and generated tokens are zero. Both threshold rules reuse the same score bank. [Native measurement](../results/analysis/grounded_role_26_measurement_20261213.json.gz) · [Independent measurement](../results/analysis/musique_role_threshold_measurement_20261213.json.gz)

## Reproduction

```bash
python scripts/verify_grounded_role_review.py --source "$PRIVATE_REVIEW" \
  --labels results/analysis/grounded_role_review_26_20261213.json --data "$RETECO_DATA" --remaining
python scripts/eval_grounded_role_thresholds.py score \
  --thresholds results/analysis/grounded_role_pilot_thresholds_20261213.json.gz \
  --measured results/analysis/grounded_role_26_measurement_20261213.json.gz \
  --output "$WORK/native-threshold-replay.json.gz"
python scripts/eval_musique_role_threshold_transfer.py grade \
  --lock results/analysis/musique_reciprocal_support_lock_20261203.json \
  --source "$MUSIQUE_DEV_JSONL" --measured results/analysis/musique_role_threshold_measurement_20261213.json.gz \
  --thresholds results/analysis/grounded_role_pilot_thresholds_20261213.json.gz \
  --output "$WORK/musique-threshold-replay.json.gz"
```

The existing public locks identify the score inputs and the original private text packets. The measurement commands use the checkpoints and private packets named in the source-study protocols.
