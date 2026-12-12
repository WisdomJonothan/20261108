# Candidate-Set Expansion in RETECO: P0 Evidence Report

**Date:** 2026-12-13 (Asia/Shanghai)  
**Scope:** frozen RETECO TRAIN banks, 1,211 topics, 13 domains, domain-macro nDCG@10.  
**Status:** P0 replay and analysis complete; no new neural training in this report. All numbers below are candidate-depth effects under one fixed dense retriever (mxbai) and one fixed cross-encoder family (BGE-M3), unless stated otherwise.

This report supersedes the 30→100 figures in `docs/DEEP_CUTOFF_BGE_20261213.md`. The earlier report used a narrower support set; the numbers here replay the complete frozen TRAIN banks with one protocol.

---

## 1. Protocol

For every query, the dense candidate list is truncated to the outer depth `K ∈ {10, 15, 20, 30, 40, 50, 60, 75, 90, 100}`. The released out-of-fold (OOF) BGE scores are replayed, not recomputed, so all arms see exactly the same document scores. Fusion is the equal-weight z-score sum used by the current system:

```
S(d) = z(s_dense(d)) + z(s_bge(d))
```

`fusion_tuned` uses the tuned BGE checkpoint; `bge_tuned` is that checkpoint alone; `bge_zero` is the original BGE. `oracle` sorts the same candidate set by the true binary label and is an upper bound for that candidate set, not a deployable method.

Two supports are reported:

- **1,211 topics** for the depth curve and fixed-scale arms.
- **183 topics** for decomposition, tails, random expansion and calibration, where every topic has a non-empty top-30 support and the same gold labels across arms. This keeps the decomposition an exact identity.

The 183-topic support is not a random sample of the 1,211; it is the subset with complete shared support. Absolute values on the two supports are therefore not interchangeable.

Identity checks: `30/fusion_tuned = 0.2624164`, `100/fusion_tuned = 0.2716945`, `30/bge_tuned = 0.2564383`, `100/bge_tuned = 0.2431431`. These reproduce the archived values exactly.

---

## 2. Depth curve

| K | Dense | Fusion (zero) | BGE zero | BGE tuned | Oracle | Candidate recall |
|---:|---:|---:|---:|---:|---:|---:|
| 10 | .23498 | .24129 | .23282 | .23877 | .36786 | .3422 |
| 15 | .23498 | .25483 | .24645 | .25829 | .44417 | .4171 |
| 20 | .23498 | .25408 | .24295 | .25646 | .48982 | .4658 |
| 30 | .23498 | .25799 | .23658 | .25644 | .55468 | .5331 |
| 40 | .23498 | .25982 | .23972 | .25692 | .59900 | .5769 |
| 50 | .23498 | .25959 | .23743 | .25247 | .63109 | .6104 |
| 60 | .23498 | .25967 | .23422 | .24815 | .65246 | .6332 |
| 75 | .23498 | .26086 | .23352 | .24881 | .68602 | .6682 |
| 90 | .23498 | .25997 | .23167 | .24654 | .70384 | .6897 |
| 100 | .26120 | .26120 | .22702 | .24314 | .71166 | .7016 |

Dense is constant by construction because truncating a deeper list does not change the dense order inside the shallower prefix. It becomes `fusion_zero` at K=100 only because the fusion arm at K=100 has both signals available; the dense column is the first-stage ranking, not a fusion arm.

**Findings.**

1. Fusion keeps improving through 100: +.01370 over K=30, with a monotone-ish plateau after 75. It does **not** peak at 30.
2. BGE-alone peaks around 15–30 (.25829/.25644), then falls to .24314 at 100 (−.01330 from 30). The decline is not a small fluctuation; it is the clearest degradation signal in the study.
3. Candidate recall rises from .5331 at 30 to .7016 at 100 (+.1685), while oracle rises from .55468 to .71166 (+.15698). The ranker captures only a small part of that headroom.
4. At K=100 fusion is only .01055 above BGE-alone, whereas at K=30 fusion is +.00604. The gap widens because BGE-alone loses ground, not because fusion gains disproportionately.

---

## 3. Where the change comes from (183-topic exact decomposition)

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

1. At K=30, using the 100-document reference scale raises fusion from .26242 to .26694 (**+.00452**, about 74% of the full K=100 fusion score). This is the strongest simple intervention in P0.
2. The gain is not free: it requires BGE scores/statistics from the wider pool even when only 30 documents are ranked. If the goal is “only rerank 30”, a fixed *BGE* reference scale (the last row) gives .26159 at K=30, i.e. it does **not** work. The gain comes mostly from the dense-side scale, which is cheap (dense scores already exist), but the BGE-side scale must also be estimated.
3. A fixed reference is not a substitute for expansion at K=100: ref100 reaches the same .27169 as the full arm because at K=100 the reference is the candidate set. The advantage is concentrated at shallow K.
4. The .00452 gain is below the pre-registered .005 threshold for advancing a method. It is a strong baseline, not a standalone contribution.

**Mechanism check.** The fixed-scale arm changes the implicit λ, but so does the candidate set. Section 5 tests whether query-specific λ carries information beyond the global scale.

---

## 5. Fusion weights

At K=100:

| Arm | nDCG@10 |
|---|---:|
| Equal weight (current) | .27169 |
| Cross-fitted per-query weight (CV) | .27057 |
| Global oracle weight (λ=1.8, grid edge) | .27293 |
| Query-permuted weights (mean of 20 shuffles) | .26603, 95% CI [.26080, .27087] |

**Findings.**

1. The global oracle λ=1.8 is at the edge of the search grid, so the true optimum may lie outside the grid. Even at the edge the gain is only +.00123, within the noise of a single TRAIN evaluation.
2. Cross-fitted per-query weights **lose** .00112 to equal weights. The current per-query distribution is not a reliable predictor of the best query-specific weight.
3. Permuting weights across queries costs .00566 on average, so the query-weight pairing is not pure noise. But the effect is modest and does not translate into a deployable gain: a model that predicts λ has to beat equal weights, and the CV arm does not.
4. Domain-specific weights are not supported: with 13 domains and 1,211 topics, domain-level fitting is a high-variance exercise; the leave-one-domain-out calibration results in Section 7 also show no stable domain pattern.

**Decision.** Do not build a learned per-query λ predictor as the main method. Keep the fixed-reference scale as a baseline and investigate depth-conditioned calibration only if it beats this baseline on shared support.

---

## 6. Score tails and random expansion

### 6.1 Tails (183 topics)

For each topic, let `u_max` be the highest BGE score among unjudged candidates, `u_top5` the mean of the top five unjudged scores, and `g_max` the highest gold score. `P(u_max > g_max)` is the empirical probability that at least one unjudged candidate outranks every gold document.

| K | Arm | mean #unjudged | mean u_max | mean u_top5 | P(u_max > g_max) |
|---:|---|---:|---:|---:|---:|
| 30 | Fusion | 20.03 | .3902 | .2615 | .2568 |
| 100 | Fusion | 63.06 | .4361 | .2789 | .4208 |
| 30 | BGE | 20.03 | .2230 | .1441 | .2077 |
| 100 | BGE | 63.06 | .2569 | .1486 | .3388 |

Two cautions:

- “Unjudged” is not “wrong”. The RETECO qrels are incomplete for many documents; the tail contains both hard negatives and unjudged positives. The monotone rise in `u_max` is therefore a mixture of more competition and more unjudged relevant documents.
- The tail grows with K even for a fixed model, which is exactly why a fixed score threshold cannot be depth-invariant. This motivates depth-conditioned calibration, but it does not by itself prove that high-scoring unjudged documents cause the exits.

### 6.2 Random expansion (183 topics, fixed top-30 + random extras)

Each query keeps its original top 30 and adds 10/20/40/70 documents sampled from the next 70 dense positions. The pool is held fixed; only the number of extra competitors changes.

| Added | Arm | nDCG@10 | Pool oracle |
|---:|---|---:|---:|
| 0 | Fusion | .26242 | .55468 |
| 10 | Fusion | .26166 | .58491 |
| 20 | Fusion | .26274 | .60794 |
| 40 | Fusion | .26056 | .64240 |
| 70 | Fusion | .26389 | .67454 |
| 0 | BGE | .25644 | .55468 |
| 10 | BGE | .25816 | .58491 |
| 20 | BGE | .25775 | .60794 |
| 40 | BGE | .25614 | .64240 |
| 70 | BGE | .25643 | .67454 |

**Finding.** With the competitor pool and the score scale held fixed, adding documents does not reproduce the BGE-alone degradation. Fusion and BGE are essentially flat, and the oracle rises substantially. The degradation in the real K=100 arm is therefore **not** a pure “more documents = lower nDCG” effect. It is driven by the interaction of (a) which documents enter, (b) the normalization scale, and (c) the model’s treatment of deep candidates. Random expansion is a useful control and a negative result against a simplistic “dilution” story.

---

## 7. Depth-aware calibration (P1 probe)

A cross-fitted logistic/linear LambdaRank calibrator was trained on out-of-fold features from the other folds and evaluated on the held-out fold, over all **1,211** TRAIN topics. (The 183-topic shared-support set is used only for the exact decomposition in Sections 3 and 6; it is not the calibration support.) Features include dense score/rank, BGE score/rank, rank disagreement, score margins and spreads, log query length, n windows, and domain one-hots.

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
method that matches 100 BGE at 30 BGE. The defensible deployment point is
70–80 BGE documents for a 1–3% relative drop; matching 100 BGE requires 100.

---

## 10. Hypothesis verdicts

| Hypothesis | Evidence | Verdict |
|---|---|---|
| H1: high-scoring wrong documents cause exits as K grows | Tail maxima rise with K; BGE-alone exits rise sharply; fusion suppresses exits | **Supported as a mechanism, not yet causal** — unjudged labels confound the tail |
| H2: CE reliability depends on first-stage depth | Depth-only calibration is worse than fusion; score-only calibration is positive in-domain and on BRIGHT but below the +.005/CI bar | **Not established as a depth effect**; score shape has a small transferable signal |
| H3: K changes the implicit fusion weight | Fixed-scale arms change nDCG by up to +.00452 at fixed candidates; weight shuffle costs .00566 | **Supported**; query-specific λ however does not beat equal weights |
| H4: train/test candidate-depth mismatch causes degradation | Fold-0 mixed-depth negatives: +.00324 domain-macro, 95% CI [−.00353, .00908], 7/13 domains negative; gain concentrated in 2-query IOTA and 8-query quant | **Rejected as a standalone fix** (P1 pilot negative) |
| H5: more candidates alone hurt ranking | Random expansion is flat; BGE degradation disappears when pool/scale are controlled | **Rejected as a standalone explanation** |
| H6: 30-BGE selective scoring can match 100 BGE | Contiguous 30→100 curve is monotone; 30 .26242, 50 .26646, 70 .26884, 100 .27169 | **Rejected**; 70–80 BGE recovers 69–77% of the gap, not all of it |
| H7: cheap top-30 score shape can allocate a 30/100 BGE budget | Ridge selector −.00352, Logit −.00228 vs fixed 70 at matched cost; oracle 30/100 only +.00729 | **Rejected**; no deployable selector from pre-scoring features |

---

## 11. What this changes

1. **Do not frame the paper as “more candidates hurt”.** The clean statement is: expansion changes which documents compete and the score scale; performance loss appears when the ranker cannot protect existing positives, and it is ranker-dependent. BGE-alone degrades; fusion improves.
2. **The strongest simple intervention is scale calibration, not a new ranker.** Fixed ref100 at K=30 recovers 74% of the 30→100 fusion gain, but it uses BGE statistics from 100 documents. Its 30-BGE analog (dense stats from 100, BGE stats from 30) reaches only .26522 (+.00280). The score-only calibrator reaches .26694 with 30 BGE scores, but its domain CI crosses zero and its BRIGHT transfer is only +.00303. Neither is a method-level result, and neither matches the 100-BGE .27169 target. This is the baseline any proposed method must beat.
3. **The calibration probe is not yet a method.** The all-feature LambdaRank gain is fragile and reverses at K=100; a lower-capacity score-only logistic model is positive at K=100 in-domain (+.0069) and on BRIGHT (+.0025) but its domain intervals cross zero. A paper claim needs nested BGE retraining, an untouched external set, and a depth-only ablation.
4. **Wide candidate access is closed as a negative result.** Do not spend more GPU on query-guided pools.
5. **Train/inference depth mismatch is not a sufficient explanation.** The P1 pilot replaced half the negatives with dense-rank 101–300 documents at equal group size and budget; it gained only +.00324 with a CI crossing zero and 7/13 domains negative. The next method must target ranking calibration or selective deep scoring, not just retrain on deeper negatives.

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

The P0 replay reads the frozen base bank `results/analysis/deep_cutoff_bge_base_20261213.json.gz` (sha256 `94a03d74…6cd32d`) and the three OOF score archives. The identity checks in Section 1 are the guard against silent re-scoring.

**Limitations.** TRAIN only, not official DEV; one dense retriever and one CE family; K≤100; binary qrels with incomplete judgments; the 183-topic support is selected on shared support, not randomly; calibration features include proxy variables (query length, spread) that may not transfer. None of the numbers in this report should be compared by subtraction with the official DEV 0.40674 system.

---

## 13. Next

P0 is complete. The P1 deep-negative pilot is also complete and **negative**: +.00324 domain-macro over the equal-budget fold-0 tuned model, 95% CI [−.00353, .00908], 7/13 domains negative, and the gain disappears when IOTA is removed. It fails the pre-registered +.005 / positive-lower-bound gate, so folds 1–2 are not run and EAR training remains gated off. The selective-scoring curve adds a second hard constraint: 70 BGE documents recover 69% of the 30→100 gap and 80 recover 77%, but only 100 reproduces .27169. A 30-BGE match is not reachable by contiguous deep scoring, and selecting extras by their BGE score alone is worse. The remaining selector alternative was tested in Section 15 and is also negative. Any next arm must either accept the 70–80 BGE cost-accuracy frontier or find a genuinely different information source; do not keep tuning the same score features.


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
or a query-level budget predictor on these features. The deployable frontier
remains fixed 70–80 BGE documents; the only alternative worth revisiting is a
different information source (e.g. query text or cross-encoder uncertainty),
not more feature engineering on the same scores.

Artifacts: `scripts/selective_budget_selector_p0.py`,
`results/analysis/selective_budget_selector_p0_20261213.json.gz`.
