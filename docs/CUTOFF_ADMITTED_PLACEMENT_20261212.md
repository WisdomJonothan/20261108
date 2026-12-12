# Place one admitted document while retaining the other nine

A correct newcomer at rank ten contributes less discounted relevance than at an early rank. Moving it forward can also delay relevant documents already in the result. Freeze the edited questions, the document admitted by the mixed Yuanbao policy, the old tenth document removed, and the full set of scores. Test if two existing ranking signals agree that the promotion can recover more than it displaces. The comparison uses all 1,022 RETECO TRAIN and 1,384 independent BRIGHT topics, with distinct evaluation tables. These are previously evaluated questions. Official dev and test are outside the experiment.

Keep the admitted document at ten as the reference. For each earlier position, insert the same entrant there and shift each intervening survivor one rank down. Use the exact change in discounted reciprocal rank under two proxies for document relevance, the BGE rank in the fixed hundred and best actual retrieval rank. Both use the existing RRF constant. Compare maximizing the CE proxy, maximizing retrieval, maximizing their mean, and maximizing the smaller of the two improvements. Include rank ten in all searches and break ties toward the latest rank. For the last rule add a matched placement control that moves the occupant of the destination back to tenth and keeps the remaining survivors in place. This control uses that same entrant and destination. Every comparison keeps the same ten members and uses the same archived model inputs. Count early placements and measure the promotions' discounted gain and the delayed survivors' discounted loss.

The primary contrast is agreement versus keeping the entrant at ten. To advance the rule, require at least +.002 in RETECO TRAIN with a positive shared-support lower bound, a positive effect on BRIGHT, and a nonnegative native effect relative to mean utility. Report per-panel uncertainty and BRIGHT's seven-overlap exclusion as sensitivity. Measure native labeled step coverage at three, five and ten and report early gains and losses separately. Exhaustively compute ideal insertion with the same entrant, then permit the grader to choose among the same four candidates. Keep the edited query mask and the evicted tenth document fixed in both bounds. Label-based bounds and step calculations follow the freeze. No new model calls, prompts, generated tokens, GPU seconds, or API charges.

Setwise Insertion uses the initial rank as a prior to save comparisons. GenRT learns reranking and a dynamic cutoff together. This replay fixes the cutoff and the newly admitted document, and separates credit for moving that document forward from the cost to the nine survivors. [Setwise Insertion](https://arxiv.org/abs/2504.10509) · [GenRT](https://arxiv.org/abs/2402.02764) · [Previous fixed-budget candidate admission](CUTOFF_PROVENANCE_READER_20261212.md)

## Confirmation roster

Audit the unused components of the full 1,211-query native assignment relative to the 1,022 topics used in the cutoff reading study. Preserve these separate topic IDs without calling them pristine. The freeze records membership in previous evidence-reading panels. The archived original BGE, rather than the three tuned folds used in the current test, scored the 183 discovery questions. Reserve evaluation needs the same upstream model and an independently frozen selection rule to identify a matched confirmation, because agreement rates can change with scorer and candidate lineage.

The component audit identified **189** topics across all 13 native domains. Of these, **183** were in the earlier 186-topic holdout and four in the earlier 155-topic confirmation panel. The remaining two are outside the four archived evidence-reading panels in this audit. All 189 were included in the prior broad native crossfit evaluation. The reserve is eligible for a placement intervention restricted to this component split, with historical exposure retained in the record. We did not score the reserve for this experiment.

## Measured comparison

All arms make the same **264** RETECO TRAIN and **355** BRIGHT admissions. Shared-support 95% intervals below measure changes from the same entrant placed tenth.

| Placement rule | RETECO TRAIN change | Independent BRIGHT change |
| --- | ---: | ---: |
| Tenth-place reference score | .23756 | .16719 |
| BGE proxy | −.00051 [−.00272, +.00183] | +.00144 [+.00009, +.00300] |
| Retrieval proxy | −.00045 [−.00160, +.00067] | −.00001 [−.00143, +.00139] |
| Mean proxy | +.00012 [−.00004, +.00041] | +.00033 [−.00002, +.00082] |
| Agreement proxy | +.00018 [+.00001, +.00059] | +.00013 [−.00002, +.00047] |
| Agreement destination, swap | +.00018 [+.00001, +.00059] | +.00015 [.00000, +.00048] |

Agreement promotes the entrant above tenth on **30** native and **29** independent questions. Its native discounted entrant gain is **+.000182**, and the shifted survivors incur zero measured loss. Its independent entrant gain is **+.000147** and survivor loss is **−.000014**. The matched swap has the same scores on native and recovers that small loss in BRIGHT. Excluding the seven flagged BRIGHT overlaps leaves the agreement gain at **+.00013**. Common top-ten membership exactly preserves full step coverage. In native, the agreement policy gains one step at rank five and loses none, a macro coverage increase of **0.135 percentage points**. Coverage at rank three is identical.

The post-freeze label-guided upper bounds above the tenth-place comparison are **+.00607** for native and **+.00548** for independent BRIGHT if the entrant stays fixed. Choosing both the entrant among the same four and its insertion position increases those bounds to **+.01636** and **+.00800**. The edited questions and the evicted tenth documents are fixed throughout. A reader that can identify a better entrant can reach a larger action space even at the existing read budget. The placement rule falls short of its advance criterion.

With binary relevance, advancing the entrant from tenth to position j changes DCG by the sum over each crossed occupant i of (w_i − w_{i+1})(y_entrant − y_i). Each discount difference is positive. A relevant entrant always yields a nonnegative change, and an unjudged or nonrelevant entrant always yields a nonpositive change under this stable insertion. The exact step sets can change earlier in the ranking even with identical top-ten membership. This is why the replay evaluates both scores and early evidence visibility.

## Verification and cost

Prediction preparation and scoring consumed **19.23 CPU seconds** and **19.90 elapsed seconds** in total. The replay issued zero new model calls, prompt tokens, generation tokens, GPU seconds and API spend. It reuses five logical reads per policy and the measured score bank from the earlier study. An independent pytrec_eval replay verified all **16,842** per-query scores, with exact query masks, unchanged membership and original rank-ten scores.

[Prediction and reserve lock](../results/analysis/cutoff_admitted_placement_predictions_20261212.json.gz) · [Paired results](../results/analysis/cutoff_admitted_placement_results_20261212.json.gz) · [Reproduction script](../scripts/eval_cutoff_placement.py)

Run the script's `freeze` subcommand with the original native and BRIGHT score-bank directories as `--native-work` and `--bright-work`. Run `score` with `--predictions`, the native corpus root as `--native-data`, and the same BRIGHT directory. Both commands take `--archive results/analysis` and fresh `--output` paths.
