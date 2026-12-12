# Open more of the maintained top ten to evidence-based repair

The earlier displacement experiment limited exchange to one novel document in the last three positions. Its fixed-nominee ideal improvement was +.00116 on the smaller RETECO pipeline and +.00036 on BRIGHT. This experiment replays the maintained four-list evidence stack on the complete 183-question RETECO TRAIN confirmation panel and 242-question comparison panel. Use the archived maintained ten on each panel and the exact direct and verified explanation-stage grades for the same sixty candidates. Separately apply the same interventions to the 14-document evidence-fusion baselines on independent MultiHop-RAG temporal news and MuSiQue. Those two panels retain their own original labels and scores.

Model-free policy. For an incumbent at rank i and a candidate outside the starting ten, calculate the two raw grade differences, direct and quote-verified. Multiply the smaller difference by the rank discount to estimate the value of a conservative exchange. The conservative rule requires a positive difference in both views. The allocation jointly maximizes the sum of these exchange values with each candidate and each slot used at most once. The tail policy allows up to three edits at ranks 8–10, keeping individual documents at every untouched position. For the primary comparison allow all ten positions, using exactly the number of exchanges that the tail policy chose on each query. With those same per-query counts, a control uses the mean of the two grade differences in each range. Allowing one and three independently chosen full-range exchanges and replaying the original 60-document fusion are secondary comparisons. Every method can choose candidates from the same 60 measured documents.

Report domain-macro nDCG@10, paired shared-support intervals, judged positives added and removed, and full-evidence hits. On the 183-question panel, the advancement criterion is a gain of at least +.005 against the tail policy, a positive paired lower bound, and an improvement over the maintained reference, with reference comparison reported separately. The 242-question outcome probes cohort sensitivity. Compute the ideal gains obtainable with 1, 3, or 10 fixed-position substitutions, in the tail or across the full ten, restricted to the first 14 or all 60 assessed documents. Also show ideal ordering within the unchanged ten. These label-aware calculations locate remaining opportunity and are excluded from actual decisions. The question cohorts and original grades were used in previous studies. Archive predictions before joining labels for this new comparison. Official dev and test remain outside the trial. Cost is incremental over the existing measurement and uses no new model generation.

## Matched-budget results

| Panel | Starting nDCG@10 | Guarded tail only | Guarded all ten, matched | Mean grade all ten, matched | Original 60-document fusion |
| --- | ---: | ---: | ---: | ---: | ---: |
| RETECO TRAIN 183 | .33591 | .33718 | .31324 | .31691 | .32940 |
| RETECO TRAIN 242 | .27935 | .29150 | .27535 | .25757 | .29066 |
| Independent MuSiQue 192 | .66967 | .67314 | .49223 | .47568 | .67211 |
| Independent MultiHop-RAG temporal news 42 | .77152 | .79078 | .78109 | .78445 | .77227 |

| Panel | Full-range guard minus tail guard | Shared-support 95% interval | Edits per arm | Judged positives added, tail / full | Judged positives removed, tail / full |
| --- | ---: | ---: | ---: | ---: | ---: |
| RETECO TRAIN 183 | -.02394 | [-.03740, -.01201] | 336 | 13 / 13 | 10 / 27 |
| RETECO TRAIN 242 | -.01615 | [-.03442, +.00078] | 438 | 33 / 35 | 19 / 45 |
| Independent MuSiQue 192 | -.18091 | [-.22423, -.14210] | 429 | 13 / 13 | 9 / 110 |
| Independent MultiHop-RAG 42 | -.00969 | [-.05816, +.02556] | 84 | 6 / 6 | 1 / 4 |

The matched full-range guard loses in every panel. In three panels the number of relevant admissions is identical. The fourth admits two additional positives and loses 26 additional incumbents. The two grade views can jointly prefer an outsider to a relevant incumbent, especially when opening high-discount slots. With full-range freedom and a larger edit budget, the three-swap policy scores below the one-swap policy by **.02358** on the 183-query panel and **.05192** on MuSiQue. The primary gate fails.

| Panel | Ideal gain within unchanged ten, order only | Ideal gain from up to 3 exchanges among 60, ranks 8-10 | Ideal gain from up to 3 exchanges among 60, ranks 1-10 |
| --- | ---: | ---: | ---: |
| RETECO TRAIN 183 | +.16152 | +.07796 | +.21500 |
| RETECO TRAIN 242 | +.13461 | +.08620 | +.23855 |
| Independent MuSiQue 192 | +.11525 | +.04011 | +.09649 |
| Independent MultiHop-RAG 42 | +.13597 | +.05135 | +.12051 |

The ideal ranking improvement from opening the head is large. Realized losses arise because the two evidence grades misjudge which existing documents to replace, even though the pool contains many useful documents. The order-only column gives a separate opportunity within the retained ten and cannot be added to the substitution gains. All score reports include the 14-document opportunity and one-exchange and unrestricted-cardinality bounds.

### Rank-region and tail-only diagnostics

The full-range guard made 73 swaps in the first three positions on the 183-query panel. Those swaps admit **1** and remove **11** judged positives. On the 242-query panel they admit **10** and remove **21**, and on MuSiQue they admit **9** and remove **92**. Across all 429 matched swaps MuSiQue's full-evidence hit rate falls to **21.88%** from **40.63%** for the tail rule. The largest observed losses are concentrated in high ranks.

An exploratory paired contrast against the original reference gives **+.00127** [−.00526, +.00779] and **+.01215** [+.00381, +.02167] for the tail guard on the two RETECO TRAIN panels. It gives **+.00347** [−.00444, +.01188] on independent MuSiQue and **+.01927** [.00000, +.04414] on the temporal news subset. This motivates an independent check of tail protection and a separate top-ten ordering comparison with membership held fixed. These follow-up intervals reuse the frozen predictions and leave the original primary comparison unchanged.

All four comparisons reuse archived grades and add **zero** prompts, input tokens, GPU hours or paid API charges. Solver checks enumerated all assignments on small matrices, and a separate exact-label enumeration reproduced the rank-specific oracle increments. All per-query edited positions and candidate pool containment were verified.

```bash
python scripts/eval_full_head_evidence_budget.py freeze --panel "$PANEL" --source "$PREDICTION_ARCHIVE" \
  --lock "$INPUT_LOCK" --output "$WORK/predictions.json.gz"
python scripts/eval_full_head_evidence_budget.py score --predictions "$WORK/predictions.json.gz" \
  --data-root "$JUDGMENT_ROOT" --archive results/analysis --output "$WORK/scores.json.gz"
```

Add `--measurement "$MEASURED_THREE_PASS"` when freezing either independent dataset. The referenced original labels are checked against the input lock.

| Cohort | Frozen rankings | Metrics, intervals and cost |
| --- | --- | --- |
| RETECO TRAIN 183 | [Rankings](../results/analysis/reteco-183_full_head_evidence_predictions_20261212.json.gz) | [Results](../results/analysis/reteco-183_full_head_evidence_results_20261212.json.gz) |
| RETECO TRAIN 242 | [Rankings](../results/analysis/reteco-242_full_head_evidence_predictions_20261212.json.gz) | [Results](../results/analysis/reteco-242_full_head_evidence_results_20261212.json.gz) |
| Independent MuSiQue | [Rankings](../results/analysis/musique_full_head_evidence_predictions_20261212.json.gz) | [Results](../results/analysis/musique_full_head_evidence_results_20261212.json.gz) |
| Independent MultiHop-RAG temporal news | [Rankings](../results/analysis/multihop_news_full_head_evidence_predictions_20261212.json.gz) | [Results](../results/analysis/multihop_news_full_head_evidence_results_20261212.json.gz) |
