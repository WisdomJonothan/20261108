# Select first-rank changes with the promoted document fixed

The preceding live-reader trial suggests that choosing questions for first-rank edits matters more than changing the selected entrant. This follow-up fixes one proposed entrant per question to the original balanced direct chooser, including its abstentions. All policies that edit a question install that same entrant at rank one and keep the exact same ten members. Each policy spends exactly the earlier indirect-check number of edits within each evaluation panel and domain.

Compare direct mean margin, the minimum of the two presentation-specific margins, indirect confirmation for the same entrant, and the archived pointwise score gap. Multiply each by the gain in rank discount and take the top fixed number of eligible questions in each group. Fit one small multinomial relevance-change model with L2 regularization C=.1 and feature scaling. It estimates the probabilities of a helpful, neutral or harmful exchange from pooled margin, the weaker presentation margin, the indirect log odds, the pointwise grade gap, and explicit agreement between both upstream lists in favor of the current first result. When a list omits a member of the pair it gives no preference. Rank queries by the predicted probability of a helpful edit minus the probability of a harmful one, times the gain in rank discount. Match it against a model with the same objective and the pooled margin alone. Training examples are weighted by inverse eligible-domain count and inverse ideal DCG. No hyperparameters are selected from evaluation scores.

Train on the 183-question RETECO panel and test on 242, and train on 242 and test on 183. Verify the previously locked support-component separation. For the independent MuSiQue and temporal-news panels use one model fitted on the union of both RETECO panels. These cohorts have appeared in prior analyses; the gate is new. The primary comparison is calibrated versus direct mean margin on the two separately held-out native panels. Advance the calibration only if it beats both direct margin and the original ranking on both panels, with a positive paired lower bound against direct margin on at least one. Report all ablations and independent results even when advancement fails. Report the ideal gain under the same quotas and fixed entrants, together with matched counts of actual corrected and lost relevant first results. Freeze gates before evaluation-label scoring. The original reader scores and compute budget are reused.

For a cross-domain stress test, keep the opposite-panel fit and remove every training question in the target domain. Each target-domain model then sees neither its topic families nor judgments from its domain. For a given score bank the fixed entrants, quotas, and nonlearned comparisons stay identical. The independent external fits continue to use RETECO only.

After scoring, use the same quota to quantify three nested additions to the action set. The oracle may choose any positive-direct-margin candidate, any of the two candidates on a direct-eligible question, or either candidate across all questions. For each question's best feasible swap, sort actual nDCG changes within each domain and take exactly the same count. Earlier eligibility choices and actual decision scores stay fixed.

## Results at matched budgets

| Panel | Original order | Direct margin | Calibrated | Calibrated minus direct, shared-support 95% interval | Calibrated minus original |
| --- | ---: | ---: | ---: | ---: | ---: |
| RETECO TRAIN 183 | .33591 | .33642 | .33688 | +.00046 [-.00211, +.00361] | +.00097 |
| RETECO TRAIN 242 | .27935 | .30174 | .30844 | +.00670 [-.00097, +.01690] | +.02909 |
| Independent MuSiQue 192 | .66967 | .67617 | .68521 | +.00904 [+.00132, +.01745] | +.01554 |
| Independent MultiHop-RAG temporal 42 | .77152 | .74696 | .74887 | +.00191 [-.02104, +.03892] | -.02265 |

Both estimators had the same edit counts: **79, 115, 44 and 20**. On the 242 topics, calibration corrects **20** first results and loses **17** versus **22** and **21** for direct margin. MuSiQue corrects **17** and loses **5** versus **14** and **9**. Thus both panels improve at equal cost, though the change in correct versus harmful edits differs. The worst-presentation policy alone does not recover the native improvements. On temporal news it is the strongest of the edit policies at .76347 and remains below the original .77152. The practical progression criterion is unmet on native data.

When the target domain is excluded from fitting altogether, the change against direct margin becomes **-.00074** on 183 topics and **+.00563** on 242, with both intervals including zero. Excluding the target domain changes selection on two and six questions, respectively. The calibrated 242 score advantage over the original remains **+.02802** under this stricter control and **+.01775** if its IOTA domain is also removed from the evaluation average. The original support-component check passed across the two native panels. The independent predictions are identical across the two native fitting variants.

The label-aware opportunity for choosing edits with the same fixed nominee and the same per-domain quotas is **+.00476**, **+.03612**, **+.02492** and **+.00312** against the original, respectively. The 242 and MuSiQue panels contain more useful proposed head swaps under these budgets. The 183 confirmation and temporal-news cohort have much less room with the existing proposals.

The fit and prediction pass took **.72 seconds** on CPU, and the alternate panel-and-domain-held-out fit took **2.06 seconds**. Both reuse the same 4B score bank, adding zero model prompts, prompt tokens, GPU seconds, or paid API cost. Independent verification checked the fixed entrant for every query, the identical per-domain edit quotas, the macro oracle, and the agreement of the direct-margin control with the previous quota replay.

### Which eligibility constraint reduces the opportunity?

| Panel | Fixed direct nominee | Either nominee with positive direct margin | Either nominee on a direct-eligible question | Either nominee on any question |
| --- | ---: | ---: | ---: | ---: |
| RETECO TRAIN 183 | +.00476 | +.01227 | +.02045 | +.04867 |
| RETECO TRAIN 242 | +.03612 | +.04272 | +.04947 | +.06194 |
| Independent MuSiQue | +.02492 | +.02896 | +.03286 | +.05454 |
| Independent MultiHop-RAG temporal news | +.00312 | +.01676 | +.02088 | +.05838 |

Each column uses the exact same domain-level number of swaps. Moving from a fixed choice to both nominees expands the reachable score even before allowing queries where the direct judge abstained. The 183-query and temporal-news panels then have the largest additional increments from opening the question eligibility constraint. A calibrator applied after the direct proposal step cannot make use of this pool. An improved evidence score should be tested on both candidates, including topics rejected by the old direct rule, with the same edit budget and a separate holdout.

```bash
python scripts/eval_head_query_gate.py freeze --source results/analysis/head_pair_consistency_predictions_20261212.json.gz   --archive results/analysis --data-root "$RETECO_DATA" --output "$WORK/frozen.json.gz"
python scripts/eval_head_query_gate.py score --predictions "$WORK/frozen.json.gz"   --source results/analysis/head_pair_consistency_predictions_20261212.json.gz --archive results/analysis   --data-root "$RETECO_DATA" --external "$INDEPENDENT_LABELS" --output "$WORK/results.json.gz"
```

Add `--unseen-domain` when freezing the opposite-panel, domain-unseen replay. [Main frozen decisions](../results/analysis/head_query_gate_predictions_20261212.json.gz) · [Main scores and eligibility frontier](../results/analysis/head_query_gate_results_20261212.json.gz) · [Domain-unseen decisions](../results/analysis/head_query_gate_unseen_domain_predictions_20261212.json.gz) · [Domain-unseen results](../results/analysis/head_query_gate_unseen_domain_results_20261212.json.gz)
