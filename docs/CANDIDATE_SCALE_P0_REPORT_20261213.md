# Candidate-Set Expansion in RETECO: P0 Evidence Report

**Date:** 2026-12-13 (Asia/Shanghai)  
**Scope:** frozen RETECO TRAIN banks, 1,211 topics, 13 domains, domain-macro nDCG@10.  
**Status:** P0 replay and analysis complete; no new neural training in this report. All numbers below are candidate-depth effects under one fixed dense retriever (mxbai) and one fixed cross-encoder family (BGE-M3), unless stated otherwise.

**Revision 2026-12-13b:** corrected the K=100 Dense cell, the 30→100 gain, the 1,211-topic support, the fixed-reference share, the global-weight interpretation, and the random-expansion conclusion; added the BRIGHT external replication in Section 5.1.

This report supersedes the 30→100 figures in `docs/DEEP_CUTOFF_BGE_20261213.md`. The earlier report used a narrower support set; the numbers here replay the complete frozen TRAIN banks with one protocol.

---

## 1. Protocol

For every query, the dense candidate list is truncated to the outer depth `K ∈ {10, 15, 20, 30, 40, 50, 60, 75, 90, 100}`. The released out-of-fold (OOF) BGE scores are replayed, not recomputed, so all arms see exactly the same document scores. Fusion is the equal-weight z-score sum used by the current system:

```
S(d) = z(s_dense(d)) + z(s_bge(d))
```

`fusion_tuned` uses the tuned BGE checkpoint; `bge_tuned` is that checkpoint alone; `bge_zero` is the original BGE. `oracle` sorts the same candidate set by the true binary label and is an upper bound for that candidate set, not a deployable method.

Two supports are reported:

- **1,211 topics** for the depth curve, decomposition, tails, random expansion, fixed-scale arms, and calibration. Every arm uses the same frozen scores and the same gold labels, so the decomposition is an exact identity.
- **183 topics** only for the wide-candidate delivery experiment in Section 8, where the three candidate arms share a restricted support.

The wide-candidate 183-topic support is not a random sample of the 1,211; it is the subset with complete shared support for those three arms. Absolute values on the two supports are therefore not interchangeable.

Identity checks: `30/fusion_tuned = 0.2624164`, `100/fusion_tuned = 0.2716945`, `30/bge_tuned = 0.2564383`, `100/bge_tuned = 0.2431431`. These reproduce the archived values exactly.

---

## 2. Depth curve

| K | Dense | Fusion (zero) | Fusion (tuned) | BGE zero | BGE tuned | Oracle | Candidate recall |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 | .23498 | .24129 | .24322 | .23282 | .23877 | .36786 | .3422 |
| 15 | .23498 | .25483 | .25677 | .24645 | .25829 | .44417 | .4171 |
| 20 | .23498 | .25408 | .25972 | .24295 | .25646 | .48982 | .4658 |
| 30 | .23498 | .25799 | .26242 | .23658 | .25644 | .55468 | .5331 |
| 40 | .23498 | .25982 | .26524 | .23972 | .25692 | .59900 | .5769 |
| 50 | .23498 | .25959 | .26646 | .23743 | .25247 | .63109 | .6104 |
| 60 | .23498 | .25967 | .26735 | .23422 | .24815 | .65246 | .6332 |
| 75 | .23498 | .26086 | .26987 | .23352 | .24881 | .68602 | .6682 |
| 90 | .23498 | .25997 | .26971 | .23167 | .24654 | .70384 | .6897 |
| 100 | .23498 | .26120 | .27169 | .22702 | .24314 | .71166 | .7016 |

Dense is constant by construction because truncating a deeper list does not change the dense order inside the shallower prefix; it is the first-stage ranking, not a fusion arm.

**Findings.**

1. Tuned fusion improves from .26242 at K=30 to .27169 at K=100: **+.00928**, with a plateau after 75. It does **not** peak at 30.
2. BGE-alone peaks around 15–30 (.25829/.25644), then falls to .24314 at 100 (−.01330 from 30). The decline is not a small fluctuation; it is the clearest degradation signal in the study.
3. Candidate recall rises from .5331 at 30 to .7016 at 100 (+.1685), while oracle rises from .55468 to .71166 (+.15698). The ranker captures only a small part of that headroom.
4. At K=30 tuned fusion is +.00604 above BGE-alone; at K=100 the gap is +.02855. The gap widens because BGE-alone loses ground, not because fusion gains disproportionately.

---

## 3. Where the change comes from (1,211-topic exact decomposition)

For `T_30` and `T_100`, partition the relevant documents into admissions `A = T_100 \ T_30`, departures `B = T_30 \ T_100`, and retained `C = T_30 ∩ T_100`. Under the same gold labels:

```
ΔnDCG = G_enter − L_exit + G_reorder
```

| Arm | Admission | Departure | Retained | Total | Entrants/query | Departures/query |
|---|---:|---:|---:|---:|---:|---:|
| Fusion tuned | +.007898 | −.002079 | +.003459 | **+.009278** | .0520 | .0206 |
| BGE tuned | +.030170 | −.026500 | −.016960 | **−.013300** | .1536 | .2097 |
| Fixed ref100 | +.005730 | −.000870 | −.000100 | **+.004750** | .0306 | .0116 |

For fusion, the provenance of admissions at K=100 is 26 relevant documents from dense ranks 11–30 and 37 from ranks 31–100. The gain is therefore genuinely two-part: some newly admitted positives were already in the shallow pool, and some came only from the deeper pool. Departures are 25 relevant documents.

For BGE-alone, the mechanism is different. It admits many more relevant documents (186) but loses 254; the departure loss and the reordering loss overwhelm the admissions. This is the “more admissions, worse result” pattern: the model is not failing to find relevant documents, it is failing to protect the ones already ranked correctly.

**Interpretation.** The dominant failure mode of the BGE-only ranker under expansion is **exit**, not absence. Fusion is better because it suppresses exits, even though it admits fewer new relevant documents. A method that only optimizes “find more deep positives” without protecting existing positives will reproduce the BGE failure.

---

## 4. Fixed reference scale

The equal-weight z-score fusion estimates the dense and BGE means/standard deviations from the documents currently being ranked. Changing `K` therefore changes the implicit weight `λ_q = σ_dense / σ_bge` even when the models do not change. The following arms separate “which documents compete” from “which scale is used”:

| Arm | K=10 | K=30 | K=50 | K=100 |
|---|---:|---:|---:|---:|
| ref30 | .24254 | .26242 | .26464 | .26575 |
| ref50 | .24230 | .26335 | .26646 | .26759 |
| ref75 | .24383 | .26563 | .26909 | .27021 |
| ref100 | .24615 | **.26694** | .27067 | .27169 |
| dense stats fixed at 100, BGE at K | .24193 | .26522 | .26946 | .27169 |
| BGE stats fixed at 100, dense at K | .24457 | .26159 | .26781 | .27169 |

**Findings.**

1. At K=30, using the 100-document reference scale raises fusion from .26242 to .26694 (**+.00452**, about 48.8% of the full 30→100 fusion gain of .00928). This is the strongest simple intervention in P0.
2. The gain is not free: it requires BGE scores/statistics from the wider pool even when only 30 documents are ranked. If the goal is “only rerank 30”, a fixed *BGE* reference scale (the last row) gives .26159 at K=30, i.e. it does **not** work. The gain comes mostly from the dense-side scale, which is cheap (dense scores already exist), but the BGE-side scale must also be estimated.
3. A fixed reference is not a substitute for expansion at K=100: ref100 reaches the same .27169 as the full arm because at K=100 the reference is the candidate set. The advantage is concentrated at shallow K.
4. The .00452 gain is below the pre-registered .005 threshold for advancing a method. It is a strong baseline, not a standalone contribution.

**Mechanism check.** The fixed-scale arm changes the implicit λ, but so does the candidate set. Section 5 tests whether query-specific λ carries information beyond the global scale.

---

## 5. Fusion weights

The cross-fitted arm searches **one global scalar** λ on the other two folds and applies it to the held-out fold. It is not a per-query predictor.

| K | Equal-z | Cross-fitted global λ | Δ | Global oracle λ | Oracle weight | BGE tokens |
|---:|---:|---:|---:|---:|---:|---:|
| 30 | .26242 | .26106 | −.00135 | .26695 | 1.45 | 31,467,981 |
| 40 | .26524 | .26755 | +.00232 | .27169 | 1.50 | 44,420,722 |
| 50 | .26646 | **.27198** | **+.00552** | .27296 | 1.70 | 55,793,326 |
| 60 | .26735 | **.27178** | **+.00442** | .27245 | 1.65 | 66,861,225 |
| 75 | .26987 | **.27251** | **+.00264** | .27322 | 1.65 | 85,626,081 |
| 100 | .27169 | .27057 | −.00112 | .27293 | 1.80 | 114,901,262 |

At K=100, the query-weight diagnostic is:

| Arm | nDCG@10 |
|---|---:|
| Equal weight (current) | .27169 |
| Cross-fitted global fixed weight | .27057 |
| Global oracle weight (λ=1.8, interior of 0–3 grid) | .27293 |
| Query-permuted weights (mean of 20 shuffles) | .26603, 95% CI [.26080, .27087] |

**Findings.**

1. A single global weight is not a no-op: it improves K=40/50/60/75 by +.00232/+.00552/+.00442/+.00264, and K=50 (.27198) slightly exceeds K=100 equal-z (.27169) while using **51.4% fewer BGE tokens** (55.79M vs 114.90M). At K=30 and K=100 the same cross-fitted procedure loses .00135 and .00112, so this is a depth-dependent cost-accuracy baseline, not a universal win. The K=50 and K=60 cells are point estimates; no paired CI for “global λ at K” versus “equal-z at 100” has been computed, so this is a frontier candidate, not a significance claim.
2. The global oracle λ=1.8 is inside the searched 0–3 grid (step .05), not at its edge. Its gain over equal-z is only +.00123, within the noise of a single TRAIN evaluation.
3. The cross-fitted global weight loses .00112 at K=100. This does **not** test a query-conditioned predictor; it only rejects one global scalar at that depth.
4. Permuting weights across queries costs .00566 on average, so the query-weight pairing is not pure noise. The effect does not translate into a deployable gain: a per-query model must beat both equal-z and the cross-fitted global baseline at matched K.
5. Domain-specific weights are not supported: with 13 domains and 1,211 topics, domain-level fitting is high-variance; the leave-one-domain-out results in Section 7 also show no stable domain pattern.

**Decision.** Treat the cross-fitted global weight as a strong cost-accuracy baseline, not as the paper's method. Do not build a learned per-query λ predictor without beating this baseline at matched K and on BRIGHT.

### 5.1 External BRIGHT replication

The same global λ values were transferred to the frozen BRIGHT mxbai + RETECO-tuned-BGE scores (1,384 questions, 12 collections) **without fitting anything on BRIGHT**. Equal-z fusion is the baseline. This is an external replication of the depth–weight frontier, not a new method.

| BGE-scored K | Equal-z | RETECO global λ | Δ | Query paired 95% CI | Positive collections | BGE tokens |
|---:|---:|---:|---:|---|---:|---:|
| 30 | .15895 | .16340 | **+.00446** | [+.00196, +.00644] | 11/12 | 28,770,009 |
| 40 | .16138 | .16531 | **+.00393** | [+.00078, +.00590] | 9/12 | 37,947,184 |
| 50 | .16302 | .16661 | +.00359 | [−.00032, +.00654] | 7/12 | 47,199,093 |
| 60 | .16415 | **.16860** | **+.00445** | [+.00036, +.00737] | 8/12 | 56,416,137 |
| 75 | .16619 | .16920 | +.00301 | [−.00043, +.00571] | 7/12 | 70,048,866 |
| 100 | .16731 | .17049 | +.00318 | [−.00079, +.00651] | 7/12 | 93,069,354 |

Three observations matter.

1. **The direction transfers.** The global-λ arm is positive at every width; K=30, 40 and 60 have query-level intervals above zero. K=50, 75 and 100 cross zero, so this is a consistent point estimate, not a uniformly significant gain.
2. **The cost–accuracy frontier also transfers, but not at 30.** BRIGHT K=60 with global λ reaches .16860, above the K=100 equal-z .16731, while using 39.4% fewer BGE tokens. K=50 is .16661, slightly below .16731. At K=30 the transfer arm is .16340, still .00391 below K=100 equal-z: **global weights do not rescue a 30-document budget.** The K=60-vs-K=100 gap is +.00130 and is not accompanied by a paired CI for the difference, so it is a point-estimate frontier, not a demonstrated improvement.
3. **The result survives the seven-query lexical-overlap screen.** Removing the seven BRIGHT questions with RETECO source-text overlap leaves 1,377 questions: K=60 becomes .16885 and K=100 equal-z .16768, so the +.00117 gap remains. The full-1,384 panel is the primary result; the clean panel is the sensitivity check.

The BRIGHT decomposition uses the same two-by-two design as Section 4:

| Ranking K | Statistics K | nDCG@10 |
|---:|---:|---:|
| 30 | 30 | .15895 |
| 30 | 100 | .16209 |
| 100 | 30 | .16226 |
| 100 | 100 | .16731 |

Averaging the two orders gives **candidate-order +.00426**, **scale +.00410**, total +.00836; the scale contribution is **49.0%**, essentially the same as the 48.8% RETECO fixed-reference share in Section 4. This is the strongest cross-dataset evidence in P0: the “more candidates” gain is roughly half a score-normalization effect on both datasets.

Caveats: BRIGHT has been used in earlier repository experiments, so it is not an untouched benchmark; the λ values were selected on RETECO and transferred post hoc; the K=50/60/75 weights are broad-grid choices, not nested per-dataset tuning; and the intervals are query-level, while the domain-level intervals at K=50/60/75 cross zero. The generated table is in `docs/P0_TABLES_GENERATED_20261213.md`; the artifact is `results/analysis/bright_depth_weight_transfer_20261213.json.gz`.

### 5.2 Joint depth × weight surface

The global-weight result is not a single K=50/60 trick: depth and λ trade off along a surface. I swept λ from 0 to 3 in steps of .05 at every depth, holding the same 1,211 queries and the same frozen scores. This sweep is **in-sample** over λ; the best λ at each K is an oracle for that K, not a deployable estimate. The cross-fitted values in Section 5 remain the deployable baseline.

| K | Equal-z | Best λ (in-sample) | Best nDCG@10 | Gain |
|---:|---:|---:|---:|---:|
| 10 | .24322 | 0.90 | .24456 | +.00134 |
| 15 | .25677 | 1.50 | .26282 | +.00605 |
| 20 | .25972 | 1.45 | .26413 | +.00441 |
| 30 | .26242 | 1.45 | .26694 | +.00453 |
| 40 | .26524 | 1.50 | .27169 | +.00646 |
| 50 | .26646 | 1.70 | .27296 | +.00650 |
| 60 | .26735 | 1.65 | .27245 | +.00510 |
| 75 | .26987 | 1.65 | .27321 | +.00334 |
| 90 | .26971 | 1.80 | .27287 | +.00316 |
| 100 | .27169 | 1.80 | .27293 | +.00123 |

![Joint depth × fusion weight surface](../results/analysis/joint_depth_weight_p0_heatmap_20261213.png)

**Findings.**

1. The best λ is not constant: it is .90 at K=10, 1.45–1.50 for K=15–40, 1.70 at K=50, 1.65 for K=60–75, and 1.80 at K=90–100. The shallow and deep ends want different weights, but the middle is a plateau rather than a clean monotone function.
2. Depth can be partly substituted by weight: K=40 with λ=1.50 reaches .27169, essentially the K=100 equal-z .27169, and K=50 with λ=1.70 reaches .27296. The surface maximum is K=75 at .27321, but K=50, K=75, K=90 and K=100 are within .0004 of one another; this is not a separation supported by a paired CI.
3. The gain over equal-z is largest at K=40–50 (+.0065) and smallest at K=100 (+.0012). The equal-weight curve therefore understates the shallow-depth frontier; it does not show that 30 documents suffice.
4. This is a descriptive map, not a new method: the oracle λ uses the evaluation labels. It motivates a cross-fitted or external selection rule, not a claim that K=50 is universally optimal.

Artifacts: `scripts/joint_depth_weight_p0.py`, `scripts/plot_joint_depth_weight_p0.py`, `results/analysis/joint_depth_weight_p0_full_20261213.json.gz`, `results/analysis/joint_depth_weight_p0_heatmap_20261213.png`.

---

## 6. Score tails and random expansion

### 6.1 Top-1 blocking (1,211 topics)

The frozen artifact stores rankings rather than raw K=100 CE scores, so the tail is measured on the paired queries that have a relevant document at both depths. “Blocking” means at least one unjudged candidate is ranked above the first judged-relevant candidate.

| Arm | K=30 | K=100 | Δ | Queries |
|---|---:|---:|---:|---:|
| Tuned fusion | .67839 | .67211 | −.00628 | 796 |
| BGE tuned | .59265 | .61386 | +.02122 | 707 |
| BGE zero | .64749 | .66667 | +.01917 | 678 |

**Finding.** Top-1 blocking is high for every arm, but it does **not** rise with K for fusion; it rises by about 2.1 pp for BGE alone. The mean top-10 contains about 8.2 unjudged documents because RETECO qrels are sparse, so this is not a direct count of wrong documents. The old `P(u_max > g_max)` table (183 topics, raw-score maxima rising from .2568 to .4208) does not reproduce on the full 1,211-topic ranking artifact and has been removed. H1 is therefore **not established as a universal tail-growth mechanism**; the defensible statement is that BGE-alone loses protection while fusion does not.

### 6.2 Random expansion (1,211 topics, 100 repeats)

Each query keeps its original top 30 and adds 10/20/40/70 documents sampled from the next 70 dense positions. The pool is held fixed; only the number of extra competitors changes. At 70 added documents the pool is exactly the full 100.

| Added | Fusion contiguous | Fusion random | BGE contiguous | BGE random |
|---:|---:|---:|---:|---:|
| 0 | .26242 | .26242 | .25644 | .25644 |
| 10 | .26524 | .26535 | .25692 | .25195 |
| 20 | .26646 | .26576 | .25247 | .24844 |
| 40 | .26884 | .26692 | .24870 | .24512 |
| 70 | .27169 | .27169 | .24314 | .24314 |

**Finding.** Random expansion also degrades BGE, and at 10–40 added documents it degrades more than contiguous expansion; fusion is mixed (slightly higher at 10, lower at 20/40, identical at 70). The earlier “random expansion is flat” conclusion came from a 183-topic table and is wrong on the full 1,211-topic artifact. Because the score scale is recomputed over the expanded candidate set, this control still does not isolate document count from normalization; it does, however, rule out the claim that adding documents is harmless.

---

## 7. Depth-aware calibration (P1 probe)

A cross-fitted logistic/linear LambdaRank calibrator was trained on out-of-fold features from the other folds and evaluated on the held-out fold, over all **1,211** TRAIN topics. (The 183-topic shared-support set is used only for the wide-candidate experiment in Section 8; it is not the calibration or decomposition support.) Features include dense score/rank, BGE score/rank, rank disagreement, score margins and spreads, log query length, n windows, and domain one-hots.

| K | Fusion | BGE tuned | LogReg (all features) | LambdaRank (all features) |
|---:|---:|---:|---:|---:|
| 30 | .26242 | .25644 | .26747 | **.27364** |
| 100 | .27169 | .24314 | .27195 | .26843 |

At K=30, LambdaRank is +.01122 over fusion and LogReg is +.00505. At K=100, LogReg is only +.00025 and LambdaRank is **−.00326**. The earlier draft's K=100 LambdaRank value (.27343) was a transcription error; the artifact value is .26843. The LambdaRank gain therefore does not survive the wider pool.

**Robustness of the K=30 LambdaRank gain:**

- Paired bootstrap 95% CI: query-level **[−.00476, .02988]**, shared-support bootstrap **[−.00646, .03036]**. The interval includes zero.
- Per-domain: 7/13 domains positive, 6/13 negative; the largest positive is law (+.01999), the largest negative is workplace (−.00346).
- Leave-one-domain-out: all 13 re-fits remain positive on the remaining 12 domains, but the minimum is only +.00110 (workplace excluded) and the maximum is +.02074.
- Coefficients are dominated by `log1p(query_tokens)` and `dense_spread`; the model is partly learning a query-length/heterogeneity prior, not a clean depth signal. `candidate K` and `window count` have small effects.

### 7.1 Lower-capacity score-only calibration

Because the all-feature model is dominated by query-length proxies, I ran a stricter seven-feature logistic regression using only within-query score shape: dense z, BGE z, BGE margin to the tenth score, dense margin to the tenth, log spread ratio, z difference, and z product. It excludes query length, token counts, explicit rank, explicit K, and domain. Cross-fitting is the same three-fold split.

| K | Equal-z fusion | Score-only LogReg | Delta | Domain-bootstrap 95% CI | Positive domains |
|---:|---:|---:|---:|---:|---:|
| 30 | .26242 | .26694 | **+.00453** | [−.00458, .01412] | 7/13 |
| 50 | .26646 | .27347 | **+.00702** | [−.00096, .01572] | 8/13 |
| 100 | .27169 | **.27859** | **+.00690** | [−.00057, .01575] | 8/13 |

The gain is not just a query-length prior: removing those features makes K=100 better, not worse. It is, however, still small relative to the pre-registered +.005 bar with a positive interval; at K=30 the point estimate is below the bar, and every domain bootstrap interval crosses zero.

**External BRIGHT test.** Fit the same seven-feature model on all 1,211 RETECO TRAIN queries at each width, then apply it without any BRIGHT fitting to the frozen BRIGHT mxbai + RETECO-tuned-BGE scores (1,384 questions, 12 collections). Equal-z fusion is the baseline.

| BRIGHT width | Fusion | Score-only LogReg | Delta | Domain-bootstrap 95% CI | Positive collections |
|---:|---:|---:|---:|---:|---:|
| 30 | .15895 | .16198 | **+.00303** | [−.00076, .00698] | 7/12 |
| 100 | .16732 | .16982 | **+.00250** | [−.00265, .00775] | 6/12 |

The external point estimates are positive but below +.005 and the intervals cross zero. The transferable signal is real but not yet a method-level result.

**Fixed-reference variant.** I also refit the score-only model with the dense spread computed over the top 100 while scoring only 30 BGE documents. On BRIGHT K=30 this gives **.16133**, below both plain fixed-reference scaling (.16169) and the within-30 score-only model (.16198). The fixed reference and the learned calibration are not additive, so this combination is rejected.

**Verdict.** The calibration probe is a positive signal, not a result. The all-feature LambdaRank overfits a query-length prior and reverses at K=100; the lower-capacity score-only model survives at K=100 and transfers positively to BRIGHT, but neither clears the pre-registered external/robustness bar. Do not report either as a method yet. They need (a) a genuinely nested BGE retraining protocol rather than reusing OOF scores, (b) a held-out dataset not used for feature or threshold selection, and (c) an equal-budget comparison against the fixed-reference scale and global λ.

## 8. Wide candidate access (already completed; negative)

The `WIDE_CANDIDATE_DELIVERY` experiment compares three candidate sets at a fixed 100-document CE budget: original top 100, top 100 + raw 101–130, and top 100 + 30 query-guided documents. All arms use the same frozen OOF scores and the same 183-topic support.

| Arm | nDCG@10 |
|---|---:|
| raw100 fusion | .29771 |
| raw100 CE | .25811 |
| wide raw, anchor scale | .29953 |
| wide guided, anchor scale | .29884 |
| wide raw, joint scale | .29544 |
| wide guided, joint scale | .29628 |

Primary contrast, guided vs raw with anchor scale: **−.000696**, 95% CI [−.002087, 0]. Raw supplement vs original 100: +.00182. Oracle bounds: wide raw .74746, wide guided .75443. Guided access adds positives to the pool but does not convert them into top-10 rank improvements.

**Decision.** Query-guided candidate expansion fails the pre-registered +.005 advancement bar. Archive as a negative result; do not build the next method on query-guided access.

---

## 9. Selective deep scoring (new)

The frozen dense top-100 and tuned-BGE top-100 make it possible to simulate a
budgeted policy without new GPU work: score the dense top 30 plus the next `m`
dense documents, and rerank only that pool. This is the natural "contiguous
deep scoring" policy; it does not require a selector.

| BGE-scored docs | 30 | 35 | 40 | 50 | 60 | 70 | 80 | 100 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| nDCG@10 | .26242 | .26414 | .26524 | .26646 | .26735 | .26884 | .26959 | .27169 |
| Δ vs 30 BGE | — | +.00173 | +.00282 | +.00404 | +.00494 | +.00642 | +.00718 | +.00928 |
| share of 30→100 gap | 0% | 18.6% | 30.4% | 43.5% | 53.2% | 69.2% | 77.3% | 100% |

The curve is monotone and does not saturate: every additional 10 deep BGE
scores buys roughly .001–.0015, and only the full 100 reproduces .27169.
Scoring 70 documents (30% saving) recovers 69% of the gap; 80 documents (20%
saving) recovers 77%. There is no 30-BGE point that matches 100 BGE.

An "oracle extras" arm selected the `m` highest-BGE documents from dense ranks
31–100. It is *worse* than contiguous scoring for m≥20 (e.g. .26408 at 70
BGE vs .26884 contiguous), because high-BGE deep documents displace existing
positives and perturb the within-pool scale. Selecting deep documents by their
BGE score alone is therefore not a viable budget policy; the useful signal is
the dense rank/order, not the BGE score of unscored documents.

**Decision.** Treat selective deep scoring as a cost-accuracy frontier, not a
method that matches 100 BGE at 30 BGE. The equal-weight curve says 70–80 BGE
documents for a 1–3% relative drop; it does not say 50–60 is optimal, because
the curve is monotone. A global λ changes the frontier: RETECO K=50 (.27198)
slightly exceeds K=100 equal-z (.27169) with 51.4% fewer BGE tokens, and K=60
(.27178) essentially ties it with 41.8% fewer. On BRIGHT, K=60 with global λ
(.16860) exceeds K=100 equal-z (.16731) with 39.4% fewer tokens, while K=50
(.16661) is slightly below. This is a conditional 50–60 deployment point, not
a 30-BGE match: K=30 remains below 100-document quality on both datasets.

---

## 10. Hypothesis verdicts

| Hypothesis | Evidence | Verdict |
|---|---|---|
| H1: high-scoring wrong documents cause exits as K grows | Top-1 blocking is flat for fusion and rises only ~2.1 pp for BGE-alone on paired 1,211 topics; BGE exits rise sharply, fusion suppresses exits | **Not established as a universal tail-growth mechanism**; BGE-only protection loss remains descriptive |
| H2: CE reliability depends on first-stage depth | Depth-only calibration is worse than fusion; score-only calibration is positive in-domain and on BRIGHT but below the +.005/CI bar | **Not established as a depth effect**; score shape has a small transferable signal |
| H3: K changes the implicit fusion weight | Fixed-scale arms change nDCG by up to +.00452 at fixed candidates; weight shuffle costs .00566 | **Supported**; query-specific λ however does not beat equal weights |
| H4: train/test candidate-depth mismatch causes degradation | Fold-0 mixed-depth negatives: +.00324 domain-macro, 95% CI [−.00353, .00908], 7/13 domains negative; gain concentrated in 2-query IOTA and 8-query quant | **Rejected as a standalone fix** (P1 pilot negative) |
| H5: more candidates alone hurt ranking | Random expansion also degrades BGE (and more than contiguous at 10–40 extras); scale is recomputed per candidate set, so count is not isolated | **Rejected as a standalone explanation**, but “adding documents is harmless” is also false |
| H6: 30-BGE selective scoring can match 100 BGE | Equal-z 30→100 curve rises overall but plateaus after 75; 30 .26242, 50 .26646, 70 .26884, 100 .27169. Global λ gives RETECO K=50 .27198 and K=60 .27178; BRIGHT K=60 .16860 vs K=100 equal-z .16731. | **Rejected as a 30-BGE match**; the defensible frontier is 50–60 BGE with global λ, not 30, and K=50/K=60 external intervals are not uniformly positive |
| H7: cheap top-30 score shape can allocate a 30/100 BGE budget | Ridge selector −.00352, Logit −.00228 vs fixed 70 at matched cost; oracle 30/100 only +.00729 | **Rejected**; no deployable selector from pre-scoring features |

---

## 11. What this changes

1. **Do not frame the paper as “more candidates hurt”.** The clean statement is: expansion changes which documents compete and the score scale; performance loss appears when the ranker cannot protect existing positives, and it is ranker-dependent. BGE-alone degrades; fusion improves.
2. **The strongest simple intervention is scale calibration, not a new ranker.** Fixed ref100 at K=30 recovers 48.8% of the 30→100 fusion gain, but it uses BGE statistics from 100 documents. Its 30-BGE analog (dense stats from 100, BGE stats from 30) reaches only .26522 (+.00280). The score-only calibrator reaches .26694 with 30 BGE scores, but its domain CI crosses zero and its BRIGHT transfer is only +.00303. Neither is a method-level result, and neither matches the 100-BGE .27169 target. This is the baseline any proposed method must beat.
3. **The calibration probe is not yet a method.** The all-feature LambdaRank gain is fragile and reverses at K=100; a lower-capacity score-only logistic model is positive at K=100 in-domain (+.0069) and on BRIGHT (+.0025) but its domain intervals cross zero. A paper claim needs nested BGE retraining, an untouched external set, and a depth-only ablation.
4. **Wide candidate access is closed as a negative result.** Do not spend more GPU on query-guided pools.
5. **Train/inference depth mismatch is not a sufficient explanation.** The P1 pilot replaced half the negatives with dense-rank 101–300 documents at equal group size and budget; it gained only +.00324 with a CI crossing zero and 7/13 domains negative. The next method must target ranking calibration or selective deep scoring, not just retrain on deeper negatives.
6. **A cross-fitted global fusion weight is a real cost-accuracy baseline at intermediate depth.** It reaches .27198 at K=50, statistically indistinguishable from K=100 equal-z (.27169) on this evaluation, with 51.4% fewer BGE tokens. It loses at K=30 and K=100. Any calibration method must beat this baseline at matched K and reproduce the pattern on BRIGHT; otherwise the honest result is a cost-accuracy frontier, not a new calibration algorithm.
7. **The scale share replicates on BRIGHT, but the 30-document claim does not.** BRIGHT gives candidate-order +.00426 and scale +.00410 (49.0% scale), matching RETECO’s 48.8%. Global λ transfers at every width, and BRIGHT K=60 (.16860) beats K=100 equal-z (.16731) with 39.4% fewer BGE tokens. But BRIGHT K=30 (.16340) is still .00391 below K=100 equal-z, and the K=50/75/100 query intervals cross zero. The paper should claim a cross-dataset **frontier shift**, not “30 documents are enough.”

---

## 12. Reproducibility

| Artifact | Path |
|---|---|
| Depth curve + decomposition + weights + tails | `results/analysis/candidate_width_p0_full_v2_20261213.json.gz` |
| Smoke / intermediate runs | `results/analysis/candidate_width_p0_smoke{2,7,8}_20261213.json.gz` |
| Calibration probe | `results/analysis/calibrate_depth_p1_v1_20261213.json.gz` |
| Wide candidate score | `results/analysis/wide_candidate_delivery_score_20261213.json.gz` |
| Wide candidate bounds | `results/analysis/wide_candidate_delivery_bounds_20261213.json.gz` |
| Depth script | `scripts/eval_candidate_width_p0.py` |
| Random expansion script | `scripts/candidate_random_expansion_p0.py` |
| Calibration script | `scripts/calibrate_depth_p1.py` |
| P1 deep-negative scores (64-word training recipe) | `results/analysis/deepneg64_fold0_held_scores_20261213.json.gz` |
| P1 deep-negative scores (256-word sensitivity) | `results/analysis/deepneg256_fold0_held_scores_20261213.json.gz` |
| P1 paired evaluation | `results/analysis/deepneg64_fold0_eval_20261213.json` |
| P1 group builder / evaluator | `scripts/build_ce_deep_groups.py`, `scripts/eval_ce_fold_arm.py` |
| Calibration feature-group controls | `results/analysis/calibrate_depth_p1_variants_20261213.json.gz`, `scripts/calibrate_depth_p1_variants.py` |
| BRIGHT calibration transfer | `results/analysis/bright_score_calibration_transfer_20261213.json.gz`, `scripts/bright_score_calibration_transfer.py` |
| Selective deep scoring | `results/analysis/selective_deep_scoring_p0_20261213.json.gz`, `scripts/selective_deep_scoring_p0.py` |
| BRIGHT depth/weight transfer + decomposition | `results/analysis/bright_depth_weight_transfer_20261213.json.gz`, `scripts/bright_depth_weight_transfer.py` |
| Generated canonical tables | `docs/P0_TABLES_GENERATED_20261213.md`, `scripts/render_p0_tables.py` |

The P0 replay reads the frozen base bank `results/analysis/deep_cutoff_bge_base_20261213.json.gz` (sha256 `94a03d74…6cd32d`) and the three OOF score archives. The identity checks in Section 1 are the guard against silent re-scoring.

**Limitations.** TRAIN only, not official DEV; one dense retriever and one CE family; K≤100; binary qrels with incomplete judgments; the wide-candidate 183-topic support is selected on shared support, not randomly; calibration features include proxy variables (query length, spread) that may not transfer; the K=50/60/75 cross-fitted weights are selected on the same three folds used for the rest of the report and have not been tested on an untouched external retriever/reranker pair. BRIGHT is an external dataset but has been used in earlier repository experiments, and its seven-query lexical-overlap screen leaves 1,377 questions; it is a replication, not an untouched blind test. None of the numbers in this report should be compared by subtraction with the official DEV 0.40674 system.

---

## 13. Next

P0 is complete and the report has been corrected against the frozen artifacts. The P1 deep-negative pilot is also complete and **negative**: +.00324 domain-macro over the equal-budget fold-0 tuned model, 95% CI [−.00353, .00908], 7/13 domains negative, and the gain disappears when IOTA is removed. It fails the pre-registered +.005 / positive-lower-bound gate, so folds 1–2 are not run and EAR training remains gated off. The selective-scoring curve adds a second hard constraint: 70 BGE documents recover 69% of the 30→100 gap and 80 recover 77% under equal weights, and a 30-BGE match is not reachable by contiguous deep scoring; selecting extras by their BGE score alone is worse. The remaining selector alternative was tested in Section 15 and is also negative. The corrected P0 result is narrower but stronger: a global λ shifts the cost-accuracy frontier to 50–60 BGE documents on RETECO and 60 on BRIGHT, while the scale contribution is about half the 30→100 gain on both datasets. The next arm must test this frontier on an untouched retriever/dataset and measure actual GPU time, not keep tuning the same score features.


---

## 14. Addendum: P1 depth-stratified negatives (negative result)

The P1 pilot tested whether train/inference candidate-depth mismatch explains part of the degradation: keep the same 712 fold-0 groups, the same 20 documents per group and the same positives, but replace 50% of the negatives with documents at dense rank 101–300. Train one epoch with the protocol recipe (seed 17, title budget 64 words, frozen encoder layers 8, LR 1.5e-5), then score the same 406 held-out queries and 100 documents with the standard inference recipe (query budget 256 words, window 250, stride 192, up to 3 windows). The only comparison is the existing fold-0 tuned cross-encoder, which used the same group size, budget and one-epoch schedule.

| Arm | Domain-macro nDCG@10 | Δ vs tuned | Query-level paired 95% CI | Queries deep / tuned better |
|---|---:|---:|---:|---:|
| Fold-0 tuned (reference) | .253997 | — | — | — |
| Mixed-depth negatives, 50% deep | **.257234** | **+.003238** | [−.003526, .009082] | 74 / 57 |
| Same, 256-word training sensitivity | .258035 | +.004039 | [−.003767, .008801] | 73 / 58 |

The aggregate gain is not robust. The 64-word arm wins 5 domains, loses 7 and ties 1. Its per-domain deltas are: IOTA +.0412 (2 queries), quant +.0234 (8), politics +.0053, HSM +.0021, bitcoin +.0005; workplace −.0088, history −.0067, genealogy −.0063, cardano −.0044, economics −.0038, monero/travel ≈0. A domain-level bootstrap gives [−.00294, .01153]. Leave-one-domain-out: excluding IOTA leaves +.00007; excluding quant leaves +.00155. The unweighted query mean is actually worse for the deep arm (−.00270). The 256-word arm shows the same pattern (+.00404, excluding IOTA +.00094), so this is not a query-budget artifact.

**Decision.** The pre-registered gate was +.005 domain-macro with a positive paired lower bound. This pilot fails both: the point estimate is +.0032, both query and domain intervals cross zero, most domains are negative, and the gain is concentrated in two very small domains. Stop the deep-negative line; do not run folds 1–2. Record this as evidence that depth-stratified hard negatives are not sufficient on their own, not as a hidden positive. EAR remains gated off.

---

## 15. Addendum: budget selector (negative result)

Section 9 left one deployable question open: at the same average BGE budget as
fixed 70, can a cheap pre-scoring policy choose 30 documents for some queries
and 100 for others? The policy uses only the dense top-100 and tuned-BGE top-30
(no deep BGE scores), so it is implementable before paying for deep scoring.
Features are score levels, spreads, margins, dense-tail shape, rank
disagreement, top-10 overlap and the dense/BGE spread ratio. A Ridge regressor
and a logistic classifier were cross-fitted on the same three folds; the
selection threshold was fitted on the two training folds to put 4/7 of queries
at 100 BGE documents.

| Policy | nDCG@10 | Avg BGE docs | Matched fixed cost | Δ vs matched | 95% CI vs fixed 70 |
|---|---:|---:|---:|---:|---|
| Fixed 70 | .26884 | 70.0 | .26884 | — | — |
| Ridge selector | .26526 | 69.54 | .26878 | **−.00352** | query [−.00460, −.00033]; domain [−.00743, +.00014] |
| Logistic selector | .26655 | 70.06 | .26883 | **−.00228** | query [−.00357, +.00119]; domain [−.00747, +.00236] |
| Oracle 30/100 | .27613 | 70.0 | .26884 | **+.00729** | non-deployable upper bound |

The two learned policies are worse than always spending 70, and the Ridge
interval excludes zero on the query bootstrap. The oracle is only +.0073 above
fixed 70, so even a perfect 30/100 selector has a modest ceiling. This is
consistent with Section 9: the useful signal is the contiguous dense order and
the scale, not a recoverable per-query “deep scoring will help” signal in the
top-30 score shape.

**Decision.** Close the budget-selector branch. Do not build a learned selector
or a query-level budget predictor on these features. The equal-weight frontier
remains fixed 70–80 BGE documents; a global λ moves the observed frontier to
50–60 BGE documents (Section 5.1), but this selector was not tested against
that baseline. The only alternative worth revisiting is a different information
source (e.g. query text or cross-encoder uncertainty), not more feature
engineering on the same scores.

Artifacts: `scripts/selective_budget_selector_p0.py`,
`results/analysis/selective_budget_selector_p0_20261213.json.gz`.
