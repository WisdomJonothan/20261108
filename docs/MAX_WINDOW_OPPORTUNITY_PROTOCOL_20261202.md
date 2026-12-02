# Does the number of scored passages distort final fusion?

## Motivation and status

Native source-phrase expansion adds only eight qrel-positive newcomers across 433 historical questions; all final nDCG changes come from surviving candidates. Concentrate next on the reliability of existing-candidate scoring. The canonical cross-encoder takes the maximum across document windows. Documents receive different numbers of chances to obtain a high score, and the resulting per-query distribution is subsequently z-normalized for dense fusion.

This is a new exploratory test of an established MaxP aggregation issue. Passage aggregation itself is prior work, including [PARADE](https://arxiv.org/abs/2008.09093) and the [BEIR reference study](https://cs.uwaterloo.ca/~jimmylin/publications/Kamalloo_etal_SIGIR2024.pdf). Its value here depends on an observed connection to fusion behavior and independently reproducible improvement. Do not present a length correction as a novel architecture.

## Freeze before additional scores

Rescore the identical native 433-query candidate unions with the unchanged BGE checkpoint, original query composition, document windows and batch recipe. Retain every window logit, not just its maximum. This permits full replay and measured pooling comparisons. Existing logits and all previous records remain intact. Assert each retained maximum reproduces its separately stored document score and compare to the prior cache. No generation or training is performed in this phase.

Primary comparison uses the original 100-candidate pool and original dense scores. Secondary transfer repeats on existing independent MuSiQue and temporal-news pools, reporting their own denominators. All are already used research panels; successful discovery still requires a newly reserved confirmation set. Official dev/test remain closed.

For each question compute the empirical window-score CDF leaving out the document being scored. Use the midpoint-smoothed rank CDF F=(number of lower other-document window scores + 0.5 number of equal scores + 0.5)/(number of other-document windows + 1). Compare these fixed document statistics:

1. Original maximum logit.
2. Uncorrected tail statistic -log(1-F(max)). This isolates nonlinear score calibration.
3. Opportunity-adjusted statistic -log(1-F(max)^m), where m is the document's number of windows.
4. Mean window logit and normalized log-mean-exp with temperature 1 as ordinary aggregation controls.

Use the same candidate-local z normalization and fixed 1:1 dense fusion for all arms. Record CE-only results separately. No coefficient is tuned. The empirical CDF contains both relevant and irrelevant passages and windows are correlated, so the statistic is a ranking feature, not a calibrated hypothesis-test probability. Report window count, passage overlap and duplicate-window sensitivity rather than treating independence as established.

Before complete window retention, prediction or label evaluation, add the already frozen CE coefficient 2 and RRF(k=60) on the same original pool as simple controls. Coefficient 2 retains its earlier external-development provenance; it is not newly fitted here. A calibrated-score claim must also report its difference from these stronger controls. This adds no model inputs and no parameter search.

Report paired nDCG changes, per-domain effects, step coverage, scoring cost, score-vs-window-count relationships and relevance-stratified effects. No alternative pooling policy advances from this exploratory phase unless it improves on both native panels and beats uncorrected calibration on both. The initial diagnostic can close this route without further training. A stronger claim additionally requires the independently reserved confirmation and temporal-news validation.
