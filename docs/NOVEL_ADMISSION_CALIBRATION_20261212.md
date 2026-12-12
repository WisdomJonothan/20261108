# Train nomination to predict the benefit of a first-ten exchange

The prior displacement replay replaced a document at rank eight, nine or ten on 264 RETECO and 355 BRIGHT queries. Its pointwise relevance fit found few useful newcomers, and changing the victim after fixing the nominee had a small ideal upside. This experiment tests which new document to nominate using the same archived CE and best-source retrieval ranks. It explicitly trains on the difference between a newcomer and a document already occupying one of those positions.

Fit only on the prior 183-question native discovery set. Use every novel candidate outside the starting ten paired with each of its original occupants of positions eight through ten. Assign one of three outcomes using the sign of the judged nDCG change. Weight training by inverse domain query count, divide each query's weight over its eligible pairs, and multiply by the score discount at the replaced position divided by ideal DCG. Fit L2-regularized multinomial calibration with fixed C=.1 after weighted standardization. The symmetric control uses the two signed log-rank differences only. The role-specific model uses the two log-rank inputs independently for each role. Both predict positive minus negative probability and apply the same position discount at inference. Keep the earlier pointwise probability difference and raw best-source RRF difference as simpler controls. This tests whether the current models' ranking signals have different meanings for admitting newcomers and protecting incumbents, and whether the extra degrees of freedom help the actual decisions.

The primary comparison holds the query and displaced document fixed to the archived pointwise displacement plan. Every policy must use the same existing 100 documents and nominate only a newcomer outside the starting ten. The prior two-rank relevance nomination is the primary reference, and the symmetric decision calibration is the control for allowing entrant and incumbent weights to differ. A secondary comparison lets each policy allocate the same number of edits per domain to any query and slot in the specified range. Only the original score inputs enter decisions.

Freeze predictions for the 1,022 component-disjoint native TRAIN queries and the separately scored 1,384 BRIGHT queries before evaluating either. Report BRIGHT with and without its seven previously flagged query overlaps. Report the exact rank-wise added and removed relevance contributions, query and candidate ceilings under the same quotas, and replay and historical inference costs. Advance if role-specific nomination beats both pointwise and symmetric controls on both full cohorts, with a gain of at least +.002 and a positive paired lower bound against pointwise on RETECO. Check that the result remains positive on overlap-removed BRIGHT. This is a matched experiment on reused archives. Any success needs a newly reserved confirmation. Official dev and test stay outside the comparison.

Risk-sensitive ranking already studies upside and downside relative to a baseline. Here the controlled comparison holds the actual displaced document fixed while letting different fitted objectives nominate the newcomer. The two decision models share weights and actions. They differ in whether they distinguish the feature coefficients of the two roles. [Wang and Bennett, SIGIR 2012](https://www.microsoft.com/en-us/research/publication/robust-ranking-models-via-risk-sensitive-optimization/)

## Results at matched budgets

| Policy | RETECO TRAIN 1,022 | Independent BRIGHT 1,384 |
| --- | ---: | ---: |
| Original order, zero edits | .23619 | .16527 |
| Fixed query and victim, pointwise | .23659 | .16458 |
| Fixed query and victim, symmetric | .23648 | .16451 |
| Fixed query and victim, role-specific | .23636 | .16458 |
| Fixed query and victim, RRF | .23631 | .16458 |
| Reallocated query and victim, pointwise | .23659 | .16458 |
| Reallocated query and victim, symmetric | .23658 | .16476 |
| Reallocated query and victim, role-specific | .23601 | .16499 |
| Reallocated query and victim, RRF | .23596 | .16489 |

Each arm makes **264** native and **355** independent edits at identical per-domain counts. At the fixed queries and positions, role-specific calibration changes **44** native and **23** independent nominees. Compared with pointwise, RETECO admits **6 vs 7** positives and removes **10** under both methods, for **−.00023 [−.00070, +.00008]**. BRIGHT admits **5** and removes **14** with both methods, giving exactly the same per-query nDCG. The primary point effect is also zero after excluding the seven overlap flags. On the same masks, role-specific minus symmetric is **−.00012** native and **+.00006** independent.

The BRIGHT reallocation gains **+.00041 [+.00002, +.00091]** over pointwise by preserving four more original positives at the same number of admitted positives. It finishes **.00028** below the original order. RETECO reallocation drops **.00059 [−.00207, +.00053]** versus pointwise. These comparisons assign the same number of edits and allow different queries, vacancies and entrants. The registered nomination gate fails.

| Ideal gain over the original ten, same domain quota | RETECO TRAIN | Independent BRIGHT |
| --- | ---: | ---: |
| Perfect nominee on the original edit queries and victims | +.00264 | +.00113 |
| Perfect allocation and nomination, slots eight through ten | +.01126 | +.00719 |

The discovery fit has **8,169** possible actions, with **33** beneficial, **414** harmful, and **7,722** neutral outcomes. These are correlated query–candidate–slot records. The fixed-action upper bounds and the near-identical judged outcomes favor testing additional evidence or broader opportunities before adding more rank-only parameters. The upper bounds use the original benchmark binary judgments and exact edit counts, including any unavoidable losses at that count.

Preparing the inputs, fitting and freezing all decisions took **12.11 CPU wall seconds**, and scoring took **12.44 seconds**. This is roughly **.0102 CPU seconds per query** across the 2,406-query evaluation packet, or **10.21 CPU seconds per thousand**. Added model calls, prompt tokens, GPU time, GPU memory and API spend were zero. The native 100-document BGE measurements are from the prior experiment and cost .484 GPU hours per thousand including its shared candidate union. An independent replay verified the document pools, fixed-victim assignments, exact quotas, and admission-minus-removal decomposition across all eight policies. The independent `pytrec_eval` implementation reproduced all **21,654** per-query nDCG values. [Cached native reranker costs](SOURCE_RANK_FUSION_20261212.md#confirmatory-results-on-1022-official-train-questions) · [Frozen candidate decisions](../results/analysis/novel_admission_calibration_predictions_20261212.json.gz) · [Scored decisions and paired intervals](../results/analysis/novel_admission_calibration_results_20261212.json.gz)

## Reproduction

Use the same BGE score archives and labeled data as in the displacement replay. This score path uses a PyArrow version compatible with the local NumPy installation. In the Windows replay, PyArrow 18.1.0 and NumPy 1.26.4 load the original BRIGHT Parquet files.

```bash
python scripts/eval_novel_admission_calibration.py freeze \
  --discovery results/analysis/source_rank_fusion_discovery_predictions_20261212.json.gz \
  --heldout results/analysis/source_rank_fusion_confirmation_predictions_20261212.json.gz \
  --bright results/analysis/bright_source_rank_fusion_predictions_20261212.json.gz \
  --native-reference results/analysis/reteco_displacement_predictions_20261212.json.gz \
  --bright-reference results/analysis/bright_displacement_predictions_20261212.json.gz \
  --native-work "$SOURCE_RANK_WORK" --bright-work "$BRIGHT_WORK" --native-data "$RETECO_DATA" \
  --output "$WORK/admission-predictions.json.gz"
python scripts/eval_novel_admission_calibration.py score --predictions "$WORK/admission-predictions.json.gz" \
  --archive results/analysis --native-data "$RETECO_DATA" --bright-work "$BRIGHT_WORK" \
  --output "$WORK/admission-results.json.gz"
```
