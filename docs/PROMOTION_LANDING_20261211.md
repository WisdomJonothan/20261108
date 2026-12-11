# How far should an approved document move?

An approval against the first document determines which nominee may move. Its destination also changes where the original evidence appears. Pairwise Ranking Prompting and PRP-Graph aggregate pair judgments to produce an ordering. This analysis freezes nominations and the original pair judgments, changes only the destination, and measures the effect of crossing particular incumbents. [Pairwise Ranking Prompting](https://aclanthology.org/2024.findings-naacl.97/) · [PRP-Graph](https://aclanthology.org/2024.acl-long.313/) · [Prior RETECO crossing experiment](CROSSING_GAIN_20261211.md)

## Fixed comparison

- Reuse the published generic 4B approvals in the RETECO TRAIN cross-fit 506 and disjoint 186, the 42 temporal MultiHop-RAG questions, and the 192 MuSiQue questions. All questions remain in their original denominator. Compare leaving the list unchanged with moving the approved nominee to first, second, or third. Retain the relative order of other documents. A request to insert below the nominee's current rank leaves it where it is. No other nominee can move. The previous rank-one results and external rank-three results are already known. [Native approvals](HEAD_EVIDENCE_GATE_20261211.md) · [External approvals](EXTERNAL_HEAD_TRANSFER_20261211.md)
- For each move, decompose nDCG change into the nominee's discount gain, a removed positive at the cutoff, and discount lost by retained positives. For rank one versus rank three, attribute the difference to the two separate crossings of ranks one and two. Count ties, wins and losses. Report the label-informed best of the three placements and optional abstention as a ceiling for the already approved candidate.
- On the independent datasets, test a zero-cost placement policy. Start at rank three. The nominee crosses the original rank-two document only if it outranks that document in the frozen zero-shot fusion. It can then cross the original first document if it outranks that document too. Compare against fixed rank one and fixed rank three. Also compare to the exact expected score from randomly assigning the same numbers of the three destinations among approved queries within the same evaluation stratum. This controls the overall aggressiveness of the policy. The original zero-shot fusion is already available at nomination time.
- Freeze the actual rankings before joining labels. Recover the previously published rank-one score on each population and rank-three scores on the independent ones. Report domain-macro nDCG@10 on RETECO, single-stratum temporal news and equal-hop-stratum MuSiQue separately. Use the existing shared-positive bootstrap and include topic-family edges on RETECO TRAIN. The primary candidate for advancement is the zero-shot placement rule against fixed rank three on both independent datasets, with positive point estimates on both and a positive shared-evidence interval on MuSiQue. This is an exploratory replay on previously observed cohorts. Promotion into the competition pipeline requires a new TRAIN-side validation.

## Results

| Cohort | Approved | Current | First | Second | Third | Zero-shot placement | Same placement counts, randomized | Best allowed with labels |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RETECO TRAIN cross-fit 506 | 39 | .28712 | .28511 | .28697 | .28710 | — | — | .28982 |
| RETECO TRAIN disjoint 186 | 10 | .33821 | .33774 | .33774 | .33800 | — | — | .33821 |
| MultiHop-RAG temporal, 42 | 3 | .75513 | .76384 | .75845 | .75801 | .75992 | .75816 | .76943 |
| MuSiQue, 192 | 18 | .68863 | .67742 | .68783 | .68930 | .69004 | .68913 | .69091 |

Moving from the first-place policy to the second-place policy recovers **.01040** of the **.01188** gain from landing third on MuSiQue, about **88%**. The corresponding first-to-second contrast has a shared-support interval of [+.00476, +.01722]. The second-to-third contrast is +.00148 [−.00068, +.00376]. Losing the incumbent's first-place discount drives the largest part of the observed penalty. On the 506 native queries the same crossing contributes .00186 of the .00200 first-to-third recovery, with the first-to-second interval spanning zero. The 186-query stress panel has zero first-to-second effect and all its recovery comes from the second crossing. [Frozen ranks and decompositions](../results/analysis/promotion_landing_results_20261211.json.gz)

For a fixed binary-labeled nominee, moving past an incumbent changes DCG by their label difference times the adjacent discount change. A relevant nominee gains or ties at every crossing, and an unjudged or nonrelevant nominee loses or ties. Thus, for a fixed nominee under binary judgments, a label oracle over ranks one to three can use the endpoints. The middle position offers a lower-exposure action under uncertainty. With optional abstention, the existing nominations and approvals leave **+.00269** headroom on the 506 and **zero** on the 186. The independent checks cover all **926** questions and recompute **3,938** ranking scores. [Frozen predictions before joining labels](../results/analysis/promotion_landing_predictions_20261211.json.gz)

The zero-shot rule sends one of the three approved news nominees and two of the 18 approved MuSiQue nominees to second. The remaining approved nominees go to third. It improves over fixed third by **+.00191** [+.00000, +.00803] on news and **+.00074** [+.00000, +.00183] on MuSiQue. With the same placement counts randomly assigned among approved queries in each stratum, the MuSiQue reference is .68913. The rule beats that reference by **+.00091** [+.00016, +.00187]. The fixed-third comparison reaches zero at the lower endpoint. The rule stays in exploratory evaluation. [Paired intervals and approved moves](../results/analysis/promotion_landing_results_20261211.json.gz)

The replay adds zero model calls, prompt tokens, GPU time and API charges. Scoring and clustered intervals take 1.73 CPU seconds across four populations, after loading the archives. The prior frozen 4B runs contain the costs of obtaining the approvals. [Native model costs](HEAD_EVIDENCE_GATE_20261211.md#pinned-4b-run) · [External model costs](EXTERNAL_HEAD_TRANSFER_20261211.md#incremental-cost)

## Reproduction

```bash
python scripts/audit_promotion_landing.py freeze --archive-dir results/analysis \
    --output "$work/promotion-landing-predictions.json.gz"
python scripts/audit_promotion_landing.py score --archive-dir results/analysis --data-root "$data" \
    --predictions "$work/promotion-landing-predictions.json.gz" \
    --output "$work/promotion-landing-results.json.gz"
```
