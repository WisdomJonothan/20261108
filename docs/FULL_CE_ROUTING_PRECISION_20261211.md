# Does full-question CE precision change which pairs are judged?

The recovered full-question CE checkpoint changed the six-action proposal order on two of the three initial IOTA queries when rerun on a local RTX 4060. One case also changed membership. The six-action rule first keeps the 18 proposals with the largest prior, then compares six of those in slot order. Small CE score changes can reach both selection steps. Measure this across all 13 domains before deciding whether the official inference stack needs a routing-specific numerical check. [Recovery and initial replay](SUBMISSION.md#recovered-full-question-ce-checkpoint)

Select exactly two official-dev topics per domain by SHA-256 of `full-ce-routing-20261211|domain|qid`, without reading judgments or inspecting scores for selection. The archived 3090 run provides one historical reference. Run the original BF16 checkpoint and recipe on the RTX 4060, repeat the identical BF16 run, then evaluate the same stored weights in FP32 on that device with TF32 disabled. Freeze all predictions and preserve the hashes of topic, candidate, score and model inputs. The three local arms use the same question, document windows, attention masks, candidate pool and batches of four. Model initialization is separate from resident scoring. The historical comparison bundles any differences between the two execution environments. The local BF16-versus-FP32 comparison holds the current device and framework constant.

For each comparison, report CE top-ten order and membership, maximum and mean per-document logit deviation, and exact membership and order at both the 18-action and six-action boundaries. A proposal identity comprises the incumbent, challenger and slot. Separately use current CE ranks with reference logits and reference ranks with current logits. These swaps isolate rank-mediated candidate changes from changes to the score-gap prior. Keep all reference dense scores and frozen heads fixed. An additional deterministic counterfactual selects the six highest-prior actions directly; this shows which changes are specific to truncating at 18 and then prioritizing earlier slots. The primary endpoints are exact six-action membership under historical versus local BF16 and local BF16 versus FP32. This audit measures proposal stability and inference compute. The published selection rule continues to apply, and no relevance judgments enter the comparison.

Reuse the original 18-action judgment archive to replay the acceptance decision when all six newly proposed actions were already scored. Count changes to the accepted pair and abstention decision. Track the other topics by their missing action IDs. This extends score-drift accounting to the actual decision while keeping the pair-judge outputs fixed.

## Results on 26 topics across 13 domains

| Reference → comparison | Exact CE top-ten membership | Exact 18-action membership | Exact six-action membership | Exact six-action order |
| --- | ---: | ---: | ---: | ---: |
| Historical 3090 BF16 → local 4060 BF16 | 17/26 | 14/26 | 19/26 | 14/26 |
| Local 4060 BF16 → identical repeat | 26/26 | 26/26 | 26/26 | 26/26 |
| Local 4060 BF16 → local FP32 | 21/26 | 18/26 | 22/26 | 19/26 |
| Historical 3090 BF16 → local FP32 | 21/26 | 15/26 | 19/26 | 15/26 |

The BF16 repeat reproduced all 2,600 per-document logits exactly. Between the historical and local BF16 runs, mean absolute logit drift was .01095 and the maximum was .11719. In the historical-to-local intervention, changing the CE ranks alone preserved the six actions on every topic. Changing the CE scores alone reproduced the observed six-action membership and order for all 26 topics, including the seven membership changes. The proposed pair margin therefore carries this perturbation even when candidate selection by rank stays fixed. Choosing the six highest-prior actions directly gives 21 exact memberships in the historical-to-local comparison and 21 in the local precision comparison. This counterfactual has mixed effects on list stability. [Per-topic interventions and score hashes](../results/analysis/full_ce_routing_precision_20261211.json)

Across the 24 topics whose new BF16 actions are all in the original scored archive, the chosen action or abstention is exactly reproduced on every topic. The other two, one each in Genealogy and Law, each need one newly judged action. Under local FP32, 23 of the 24 replayable topics retain the historical decision and one Health and Medical Sciences topic changes from abstention to an exchange at rank one. The remaining two need fresh judgments. This distinguishes instability in the proposed work from instability in the decision using existing judgments. The audit computes no relevance scores. [Replayed decisions and missing actions](../results/analysis/full_ce_routing_precision_20261211.json)

The follow-up fixes the same topics and compares fresh decisions from all eighteen proposed pairs and the six used by the ranking rule. [Registered live audit](LIVE_PAIR_ROUTING_20261211.md)

## Measured resources

Every arm executes 9,714 query–window inputs in 2,440 forwards. It processes 4,007,949 visible tokens and 4,251,040 padded slots. This gives 373.62 inputs and 154,152 visible tokens per query across the two-topic-per-domain sample. Corpus selection and model load are accounted for separately. Timed scoring includes query preparation, tokenization and transfers. All runs use local weights and zero paid requests.

| Resident scoring on RTX 4060 Laptop | BF16 | BF16 repeat | FP32 |
| --- | ---: | ---: | ---: |
| Total scoring seconds | 190.73 | 196.64 | 605.53 |
| Seconds per query | 7.336 | 7.563 | 23.289 |
| Queries per device-second | .1363 | .1322 | .0429 |
| Peak allocated / reserved MiB | 1,137 / 1,174 | 1,138 / 1,170 | 2,264 / 2,444 |
| GPU-hours per 1,000 at observed throughput | 2.038 | 2.101 | 6.469 |

At a tariff of *p* per device-hour this sample's model work costs 2.038 × *p* for BF16 or 6.469 × *p* for FP32 per thousand questions. FP32 improves historical top-ten membership agreement and ties BF16 on historical six-action membership agreement while taking about 3.17 times as long. The deployment recipe stays BF16. [Per-domain resource ledger](../results/analysis/full_ce_routing_precision_20261211.json)

```bash
python scripts/study_full_ce_routing_precision.py --root "$reteco" --archive-runs runs \
    --model "$reteco/results/ce_ft/fusion100_full_ce_s17_20261115/best" \
    --work "$work" --output "$work/precision-report.json" \
    --actions-archive results/replacement_v2/expanded3_fixed_dev.json
```
