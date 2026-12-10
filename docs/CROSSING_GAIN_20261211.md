# Estimate what a promotion costs each overtaken result

The previous experiment found frequent first-place promotions and negative contributions from moving the same chosen document farther on two TRAIN populations. An edit from rank $i$ to $j$ crosses several incumbents. Its discounted gain telescopes into one term per crossing. A pair model can estimate a signed relevance difference for each of those comparisons, using the incumbent's rank and the two documents' existing evidence scores.

For $w_k=1/\log_2(k+1)$ and $w_{11}=0$, moving document $d$ from $i$ to $j<i$ changes DCG@10 by

$$
\sum_{k=j}^{i-1}(w_k-w_{k+1})\bigl(y_d-y_{d_k}\bigr).
$$

Unlisted nominees start at rank 11. Dropping rank ten is the last crossing. Every crossing contributes according to the estimated relevance difference and the adjacent rank discounts. [Observed position effects](DIRECT_PROMOTION_20261211.md)

## Protocol frozen before fitting

- Use the same 506 RETECO TRAIN questions and the same separate 186-question TRAIN archive. Preserve all 14 graded nominees and allow the same single promotion as the preceding experiment. Each fit excludes the eventual target's entire domain. The 186 labels are excluded from every fit and feature choice, and official dev is outside the study. The 186 questions have appeared in earlier research.
- Fit fixed, weighted ridge models with regularization 8 to signed pair outcomes (y_d-y_x\in\{-1,0,1\}). Give domains equal weight, questions equal weight within a domain, and distinct comparisons equal weight within each question. Use differences in the previous eight candidate features. The contextual arm adds the incumbent's and nominee's current discounts, and products of the incumbent discount with the feature differences. Standardize using the same fitting weights. Clip estimated pair margins to [−1, 1].
- Use each fitted model in two action rules. The single comparison scores the nominee against the document initially at the destination and applies the full span's discount. The accumulated rule sums predicted margins along the actual crossing path with adjacent discount differences. All rules can abstain and use identical model inputs, candidate IDs and legal destination positions. Include the previous direct and matched-destination full-list rules as fixed references.
- The contextual, accumulated rule is the only eligible treatment. It must improve over the contextual single-comparison rule, the same accumulated rule without context, and the frozen direct rule on the 186, with shared-positive/topic-family 95% lower bound above zero against the current ranking. It must also improve over the current ranking on all three panels within the 506. Report all policies, calibration mean squared error by incumbent rank group, first-place changes, and incremental compute. Freeze predictions before evaluating the held-out rankings.
