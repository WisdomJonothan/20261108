# Estimate what a promotion costs each overtaken result

The previous experiment found frequent first-place promotions and negative contributions from moving the same chosen document farther on two TRAIN populations. An edit from rank $i$ to $j$ crosses several incumbents. Its discounted gain telescopes into one term per crossing. A pair model can estimate a signed relevance difference for each of those comparisons, using the incumbent's rank and the two documents' existing evidence scores.

For $w_k=1/\log_2(k+1)$ and $w_{11}=0$, moving document $d$ from $i$ to $j<i$ changes DCG@10 by

$$
\sum_{k=j}^{i-1}(w_k-w_{k+1})\bigl(y_d-y_{d_k}\bigr).
$$

Unlisted nominees start at rank 11. Dropping rank ten is the last crossing. Every crossing contributes according to the estimated relevance difference and the adjacent rank discounts. [Observed position effects](DIRECT_PROMOTION_20261211.md)

CODER studies candidate context when training retrieval and reranking models. Bivariate learning-to-rank studies scoring functions built on item pairs, including training that weights comparisons by a swap's nDCG effect. In this experiment the candidate bank and original ranking stay fixed. The measured intervention is how to combine the same pair estimates when deciding one final-list move. [CODER](https://aclanthology.org/2022.emnlp-main.727/) · [Learning bivariate scoring functions for ranking](https://link.springer.com/article/10.1007/s10791-024-09444-7)

## Protocol frozen before fitting

- Use the same 506 RETECO TRAIN questions and the same separate 186-question TRAIN archive. Preserve all 14 graded nominees and allow the same single promotion as the preceding experiment. Each fit excludes the eventual target's entire domain. The 186 labels are excluded from every fit and feature choice, and official dev is outside the study. The 186 questions have appeared in earlier research.
- Fit fixed, weighted ridge models with regularization 8 to signed pair outcomes (y_d-y_x\in\{-1,0,1\}). Give domains equal weight, questions equal weight within a domain, and distinct comparisons equal weight within each question. Use differences in the previous eight candidate features. The contextual arm adds the incumbent's and nominee's current discounts, and products of the incumbent discount with the feature differences. Standardize using the same fitting weights. Clip estimated pair margins to [−1, 1].
- Use each fitted model in two action rules. The single comparison scores the nominee against the document initially at the destination and applies the full span's discount. The accumulated rule sums predicted margins along the actual crossing path with adjacent discount differences. All rules can abstain and use identical model inputs, candidate IDs and legal destination positions. Include the previous direct and matched-destination full-list rules as fixed references.
- The contextual, accumulated rule is the only eligible treatment. It must improve over the contextual single-comparison rule, the same accumulated rule without context, and the frozen direct rule on the 186, with shared-positive/topic-family 95% lower bound above zero against the current ranking. It must also improve over the current ranking on all three panels within the 506. Report all policies, calibration mean squared error by incumbent rank group, first-place changes, and incremental compute. Freeze predictions before evaluating the held-out rankings.

## Results

| Frozen rule | 506 cross-fit TRAIN questions | 186 disjoint TRAIN questions |
| --- | ---: | ---: |
| Current final rank | .28712 | .33821 |
| Prior direct full-list rule | .28660 | .33665 |
| Prior full-list rule on matched destinations | .30216 | .33557 |
| Rank-independent comparisons, destination pair | .28427 | .33690 |
| Rank-independent comparisons, accumulated | .29060 | .32956 |
| Rank-aware comparisons, destination pair | .28381 | .33838 |
| Rank-aware comparisons, accumulated | .28460 | .33335 |

Accumulating the rank-aware comparisons changes the score against the current rank by **−.00252** [−.00830, +.00322] on the 506 and **−.00487** [−.01225, +.00227] on the 186. The intervals resample shared-positive/topic-family groups. Compared with rank-independent accumulation, the rank-aware arm changes by −.00600 on the 506 and +.00378 on the 186. The registered treatment misses the advancement standard. [Frozen predictions](../results/analysis/crossing_gain_predictions_20261211.json.gz) · [Scores and paired contrasts](../results/analysis/crossing_gain_results_20261211.json.gz)

On the 186, adding rank reduces first-incumbent pair MSE from **.27088 to .26799**. The candidate action that ultimately wins a maximization over destinations behaves differently. An exploratory check of the fixed decisions finds that the **19** selected moves to first place on the 186 average **+.01804 predicted DCG** and **−.06448 realized DCG**. Six lose DCG and thirteen tie. On the 506, the 71 selected moves to first average **+.02011 predicted DCG** and **−.06448 realized DCG**, with twelve wins and twenty-six losses. These raw, unnormalized DCG averages condition on the selected action. On the 186, the 150 selected moves to ranks two through ten average +.00781 predicted DCG and −.00041 realized DCG. The pair error improves slightly while the selected high-impact actions remain overestimated. [Pair calibration and selected-action results](../results/analysis/crossing_gain_results_20261211.json.gz)

Both pair models score the same 58,820 candidate–incumbent comparisons. The 26 CPU fits take **2.03 seconds** in total. Score estimation and all four new policies take **1.09 CPU seconds** for 692 questions, about **1.58 ms per question** or **635 questions per CPU-second**. Peak process working set is **583 MiB**. Incremental neural calls, prompt tokens, GPU hours and paid API cost are all zero.

## Reproduction

```bash
python scripts/audit_crossing_gain.py --step predict --archive-dir results/analysis \
    --data-root "$data" --prior results/analysis/direct_promotion_predictions_20261211.json.gz \
    --predictions "$work/crossing-predictions.json.gz"
python scripts/audit_crossing_gain.py --step evaluate --archive-dir results/analysis \
    --data-root "$data" --prior results/analysis/direct_promotion_predictions_20261211.json.gz \
    --predictions "$work/crossing-predictions.json.gz" --output "$work/crossing-results.json.gz"
```

The official scorer agrees with the sum of observed crossings for all selected promotions. An independent calculation reproduced all 4,844 nDCG scores and the entering, departing and retained-positive decomposition.
