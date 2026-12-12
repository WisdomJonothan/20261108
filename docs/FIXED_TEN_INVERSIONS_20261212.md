# Guarded ordering within the maintained top ten

The matched-read membership study showed that opening the high ranks to swaps removes many existing positives, while an ideal sort of the unchanged ten still offers substantial nDCG opportunity. This comparison holds the original ten document identities and all grades fixed. The two RETECO TRAIN panels use the archived maintained rankings. Independent MuSiQue and MultiHop-RAG temporal news use their same-score-bank 14-document evidence consensus. Each dataset retains its own labels. These previously studied cohorts support a new ranking replay and leave official dev and test outside decisions.

For each pair in the archived order, allow reversing it only when both the direct and quote-verified reader grades favor the lower-ranked document and the two upstream ballots do not both explicitly prefer the original direction. An absent document supplies no pairwise vote. Among permutations at most three adjacent swaps from the original list, maximize the discounted sum of mean reader grades. The exact search can abstain. Define distance as the number of document pairs whose ordering changes. This budget limits the intervention even when higher raw scores occur far from their existing ranks.

Use the same exact inversion count on each query in three controls: maximize the same mean-grade objective unrestricted, require only the agreement of the two reader grades, or require only protection from the two upstream votes. Score an unconstrained pure-grade sort and an independently chosen mean-grade sort with at most three inversions as additional controls. One pairwise comparison counts a correction only when it brings a judged relevant document above a judged nonrelevant document; ties in relevance contribute neither a correction nor a new error.

The primary contrast is the guarded method minus the count-matched unrestricted mean-grade ranking on the 183-topic RETECO TRAIN panel. Advance it only if the macro gain is at least +.002 and the shared-support paired interval has a positive lower bound against both the matched mean-grade arm and the maintained reference. Report paired results on the 242-topic cohort and both independent datasets, relevance-changing inversions, first-rank corrections and losses, and ideal gains at the actual inversion budget and at the three-inversion cap. The reader consumes the same inputs in all comparisons. No extra GPU score or search is used. Archive all predictions before joining the evaluation annotations.

Baseline-relative ranking robustness and Kendall distance have prior use in search. The intervention here matches the actual number of inverted pairs per query and fixes the identities of the ranked documents, enabling an evidence-specific comparison of which inversions a gate selects. [Risk-sensitive ranking, SIGIR 2012](https://doi.org/10.1145/2348283.2348385)

## Results on fixed membership

| Panel | Original order | Guarded | Exact-count mean grades | Exact-count grade agreement | Exact-count upstream protection | Mean grades, up to three | Full grade sort |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RETECO TRAIN 183 | .33591 | .33538 | .32705 | .33295 | .33523 | .32322 | .31160 |
| RETECO TRAIN 242 | .27935 | .27856 | .28755 | .28476 | .28018 | .29491 | .28725 |
| Independent MuSiQue 192 | .66967 | .67270 | .64611 | .64868 | .67506 | .63625 | .55589 |
| Independent MultiHop-RAG temporal 42 | .77152 | .77489 | .77576 | .77711 | .77051 | .76959 | .77608 |

| Panel | Guarded minus matched mean, shared-support 95% interval | Guarded minus original, shared-support 95% interval | Exact flips per policy, total | New relevant-below-nonrelevant pairs, matched mean → guarded |
| --- | ---: | ---: | ---: | ---: |
| RETECO TRAIN 183 | +.00833 [+.00239, +.01487] | −.00053 [−.00212, +.00085] | 317 | 49 → 20 |
| RETECO TRAIN 242 | −.00899 [−.02179, +.00313] | −.00078 [−.00266, +.00056] | 480 | 53 → 27 |
| Independent MuSiQue 192 | +.02659 [+.01536, +.03827] | +.00303 [+.00061, +.00587] | 385 | 83 → 14 |
| Independent MultiHop-RAG temporal 42 | −.00087 [−.01531, +.02129] | +.00337 [.00000, +.00933] | 69 | 5 → 0 |

The guarded policy introduces fewer relevance errors on every panel at the matched inversion count. On the 242-query panel it also corrects fewer pairs (**25** versus **56**), making its score lower than the mean-grade control. On MuSiQue it corrects **27** pairs against **29**, while avoiding 69 errors. The upstream-only control has a higher point estimate on MuSiQue, indicating that quote-verified grade agreement supplies little extra value after accounting for agreement between the two upstream lists. The guarded policy misses the native promotion criterion against the maintained order. All gains and losses in this experiment come from positions because the document sets are identical.

At the exact edit allocation, an ideal order within that many inversions has **+.05614**, **+.06522**, **+.06177** and **+.06114** of headroom respectively. The first two panels permit **+.09421** and **+.09643** at up to three inversions on every query. This locates opportunity within small edits. The bottleneck is identifying the direction of a useful move, rather than requiring a complete reorder.

The exact search comprises **209** permutations with distance up to three, including the unchanged list. An independent count using the inversion generating recurrence matches all four distance levels. Each prediction's document set and exact count were checked, and the refactored reader join reproduces the earlier 183-query replacement archive byte-for-byte at the row digest. Each panel's freeze and score took **.07–.27 CPU wall seconds** and **.21–.90 seconds** respectively. Additional predictor prompts, input tokens, GPU seconds and paid API calls were zero.

```bash
python scripts/eval_fixed_ten_inversions.py freeze --panel "$PANEL" --source "$SOURCE"   --lock "$LOCK" --output "$WORK/fixed-ten.json.gz"
python scripts/eval_fixed_ten_inversions.py score --predictions "$WORK/fixed-ten.json.gz"   --data-root "$JUDGMENT_ROOT" --archive results/analysis --output "$WORK/fixed-ten-results.json.gz"
```

Add `--measurement "$THREE_PASS_READER_OUTPUT"` when reconstructing either independent score packet.

| Panel | Frozen rankings | Results |
| --- | --- | --- |
| RETECO TRAIN 183 | [Rankings](../results/analysis/reteco-183_fixed_ten_inversions_predictions_20261212.json.gz) | [Scores](../results/analysis/reteco-183_fixed_ten_inversions_results_20261212.json.gz) |
| RETECO TRAIN 242 | [Rankings](../results/analysis/reteco-242_fixed_ten_inversions_predictions_20261212.json.gz) | [Scores](../results/analysis/reteco-242_fixed_ten_inversions_results_20261212.json.gz) |
| Independent MuSiQue | [Rankings](../results/analysis/musique_fixed_ten_inversions_predictions_20261212.json.gz) | [Scores](../results/analysis/musique_fixed_ten_inversions_results_20261212.json.gz) |
| Independent MultiHop-RAG temporal news | [Rankings](../results/analysis/multihop_news_fixed_ten_inversions_predictions_20261212.json.gz) | [Scores](../results/analysis/multihop_news_fixed_ten_inversions_results_20261212.json.gz) |
