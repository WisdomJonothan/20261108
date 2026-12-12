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

## Results on shared candidate and edit budgets

| Panel | Unchanged | Prior expanded policy | Added support | Added support and temporal conflict | Added support and entity/version conflict |
| --- | ---: | ---: | ---: | ---: | ---: |
| RETECO TRAIN 183 | .33591 | .33578 | .33526 | .33395 | .33659 |
| RETECO TRAIN 242 | .27935 | .30438 | .29708 | .29391 | .29587 |
| Independent MuSiQue 192 | .66967 | .68720 | .65844 | .65618 | .65636 |
| Independent MultiHop-RAG temporal 42 | .77152 | .75883 | .71992 | .70850 | .72404 |

| Panel | Temporal minus entity/version, shared-support 95% interval | Temporal minus prior, shared-support 95% interval |
| --- | ---: | ---: |
| RETECO TRAIN 183 | -.00264 [-.01291, +.00716] | -.00183 [-.01021, +.00624] |
| RETECO TRAIN 242 | -.00195 [-.00734, +.00303] | -.01046 [-.01832, -.00178] |
| Independent MuSiQue | -.00018 [-.00746, +.00672] | -.03102 [-.04415, -.01850] |
| Independent temporal news | -.01555 [-.03643, .00000] | -.05033 [-.11478, -.01746] |

The support feature alone accounts for much of the drop on both independent datasets. On MuSiQue the prior policy has 19 first-rank corrections and 5 losses. The support policy has 9 and 17 at the same 44 edits. The temporal-conflict signal does not recover that drop. In the target-domain-withheld sensitivity, temporal conflict versus entity/version conflict is **-.00497** and **+.00391** on the two RETECO panels; both paired intervals include zero. The discriminator passes none of the progression conditions.

The RETECO 242 query-weighted difference between the temporal-conflict policy and the prior is **+.00259**, with 26 relevant first results gained and 15 lost compared with 24 gained and 16 lost. Under the official equal-domain weighting, the only IOTA question loses .15130, contributing **-.01164** to the macro difference. Without this domain, the remaining mean difference becomes **+.00127**. This isolates the native sign change from the much larger losses across both independent datasets.

| Instruction | Calls/query | Tokens/query | Scoring seconds/query | Queries per scoring second | Peak allocated GiB | GPU hours per 1,000 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Support | 3 | 1,302 | .185 | 5.41 | 1.81 | .0513 |
| Temporal conflict | 3 | 1,320 | .184 | 5.43 | 1.81 | .0512 |
| Entity/version conflict | 3 | 1,314 | .184 | 5.44 | 1.81 | .0511 |

One RTX 4060 Laptop GPU processes **5,931** inputs and **2,594,262** prompt tokens in **390** batches. Synchronized scoring takes **364.22 seconds** and end-to-end time is **383.85 seconds**. The longest tokenized input contains **1,472** tokens and no input was truncated. The maximum reserved memory is **2.40 GiB**. Both support-plus-conflict comparisons therefore cost six additional model inputs per query and about **.102 GPU hours per thousand**, with zero generated tokens or paid API cost.

An independent check reproduced the original action decisions, all per-domain edit counts and paired macro effects. Both new and prior methods retain the same ten documents. [Physical score bank](../results/analysis/head_conflict_checks_measurement_20261212.json.gz) · [Frozen ranking decisions](../results/analysis/head_conflict_checks_predictions_20261212.json.gz) · [Independent and native results](../results/analysis/head_conflict_checks_results_20261212.json.gz)
