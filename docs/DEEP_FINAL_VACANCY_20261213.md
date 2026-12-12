# Hold the first nine fixed and compare a deep challenger for rank ten

Reuse the same 126 edit topics, the same ten raw and ten semantic challengers, and each source's previously selected BGE winner. Evaluate on all 1,211 RETECO TRAIN topics, with the original rankings on the other topics. Keep the first nine documents of the original 30-candidate BGE fusion. Compare two final-slot policies: insert the BGE winner at rank ten on every edit topic, or insert it only if its BGE logit strictly exceeds that of the fused rank-ten incumbent. Include the unedited fusion and each source's previously frozen ordinary fusion as controls. This isolates delivery to rank ten while holding the nomination decision and model inputs fixed. [Matched measurement and original fusion](DEEP_SHORTLIST_BGE_20261213.md)

Freeze all orders before reading the judgments. Grade all arms with the 13-domain macro nDCG@10 and audit judged positives admitted and removed. Report the headroom obtained by accepting only helpful moves with the existing nominee, and the headroom from choosing any known positive in the same ten-document bank at rank ten or at ranks eight through ten. These label-based calculations are diagnostic. The guarded semantic arm is the primary actionable comparison. Use an improvement of at least .003 over the unedited fusion plus a positive lower shared-support bound as the bar for a new independent confirmation. The edit topics have appeared in earlier TRAIN analyses. Official dev, official test and independent benchmarks stay outside this replay. All ranking scores are reused, so the replay adds no model inputs, input tokens, or paid calls.

## Results

| Policy | Changed top tens | Judged relevant documents entering / leaving | 13-domain nDCG@10 |
| --- | ---: | ---: | ---: |
| Unedited 30-candidate fusion | 0 | 0 / 0 | .262416 |
| Raw shortlist, ordinary fusion | 75 | 0 / 0 | .262701 |
| Semantic shortlist, ordinary fusion | 86 | 0 / 0 | .262735 |
| Raw nominee, forced rank-ten placement | 126 | 2 / 4 | .262048 |
| Semantic nominee, forced rank-ten placement | 126 | 5 / 4 | .262057 |
| Raw nominee, higher BGE logit than rank ten | 61 | 1 / 2 | .262151 |
| Semantic nominee, higher BGE logit than rank ten | 87 | 5 / 2 | .262430 |

Direct acceptance lets all five selected semantic positives reach the final ten. The BGE comparison also protects two original positives lost by forced placement. Its net effect is **+.000013** over ordinary fusion with the original thirty documents, below the advance criterion. Relative to ordinary fusion with the same semantic nominees, it loses **.000306**. Ordinary fusion's small gain comes from moving retained documents. Judged relevant counts and nDCG can move differently because the metric discounts ranks and weights domains equally. [Locked orders](../results/analysis/deep_final_vacancy_predictions_20261213.json.gz) · [Scores and admission counts](../results/analysis/deep_final_vacancy_score_20261213.json.gz)

| Oracle using the same 126 edit topics | Raw shortlist, nDCG gain | Semantic shortlist, nDCG gain |
| --- | ---: | ---: |
| Accept only beneficial moves using the existing BGE nominee at rank ten | +.000281 | +.000291 |
| Select any judged relevant shortlist candidate for rank ten | +.000301 | +.001751 |
| Select any judged relevant shortlist candidate and one position from ranks eight through ten | +.000314 | +.002002 |

With the selected semantic nominees fixed, ideal action selection has little room. Giving the oracle all ten semantic alternatives makes a helpful rank-ten replacement possible on 16 questions. Allowing ranks eight through ten reaches 17. For the next substantial improvement at this budget, the evidence favors changing which shallow and deep candidates the system considers across more questions. This experiment bounds only the specified shortlist, roster and replacement positions. [Restricted oracle](../results/analysis/deep_final_vacancy_bounds_20261213.json.gz)

The replay took **0.85 CPU seconds** for the full 1,211-query ranking packet, including loading and checking the cached measurements. This is about 0.70 CPU seconds per thousand roster queries. It used **zero** new model inputs, prompt tokens, GPU memory or paid API calls. The independent scorer checked all **10,899** per-query grades. The previous BGE and Yuanbao screening reports retain the original inference costs. [BGE inference ledger](DEEP_SHORTLIST_BGE_20261213.md#measured-final-rankings) · [Yuanbao screening ledger](DEEP_CUTOFF_READER_20261212.md#measured-semantic-nomination)

## Reproduce

Use the same retained fold measurements as the matched BGE study. Each stage requires a fresh output path.

```bash
python scripts/eval_deep_final_vacancy.py freeze \
  --baseline results/analysis/deep_cutoff_bge_base_20261213.json.gz \
  --prepared results/analysis/deep_shortlist_bge_lock_20261213.json.gz \
  --previous results/analysis/deep_shortlist_bge_predictions_20261213.json.gz \
  --work "$DEEP_BGE_WORK" --output final-vacancy-predictions.json.gz
python scripts/eval_deep_final_vacancy.py score --predictions final-vacancy-predictions.json.gz \
  --data data/track1_tempo --output final-vacancy-score.json.gz
python scripts/eval_deep_final_vacancy.py bounds --predictions final-vacancy-predictions.json.gz \
  --data data/track1_tempo --output final-vacancy-bounds.json.gz
```
