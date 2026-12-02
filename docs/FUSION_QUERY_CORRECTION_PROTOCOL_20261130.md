# Fixed-candidate query correction: registered next comparison

## Motivation and scope

Three-seed query adaptation improves component rankings, while its fixed-CE
fusion can still trail the original pipeline. Candidate membership and dense
score shape both contribute. This experiment retains the original dense
top-100 membership and learns a query-side correction for the final ordering.
All documents, CE scores and normalization populations are identical across
the correction arms. An adapted arm uses two query encodings (original query
for candidate retrieval, adapted query for scoring) and the same 100-document
CE budget. The frozen reference uses one encoding. This is a late correction
experiment, not an increase of first-stage Recall@100.

## Fixed training comparison

Use the original 450 RETECO fitting queries and their exact 128-document
training pools. All 450 frozen dense top-100 lists must be subsets of these
pools; preparation checks this before training. Compute canonical title-mode,
250/192-BGE-token max-window CE scores on the complete top-100 lists using the
unchanged BGE checkpoint SHA256
`0227ff42dca10494dde631590b8a45fc659f1fa92e54a4aa25e87acacd24e682`.
Never estimate normalization statistics from sampled negatives.

Fit two objectives: (1) nDCG@10-weighted pairwise loss on standardized dense
scores plus the existing full-128 frozen-distribution KL penalty, and (2) the
same objective on the equal-z dense-plus-CE score plus the same KL penalty.
Both loss terms have coefficient 1. The pair weight is the absolute change
in discounted gain for a relevant/nonrelevant swap; ranks beyond ten have
zero discount, so a swap touching either side of ten is included. Normalize
by the sum of active pair weights per query. Queries with no effective pair
contribute zero pair loss and retain the KL penalty. CE logits are constant.

The dense-only pairwise objective separates a change in ranking loss from
the effect of including CE decisions in training. Both new objectives use
the same 131,072 trainable adapter parameters, optimizer, domain weights,
eight epochs, and seeds 431/432/433. Fit the two predetermined domain-excluded
models and the full-450 transfer model for each objective/seed: eighteen new
fits, no checkpoint or epoch selection. Keep all token/update/initialization
budgets matched. Existing pooled, positive and KL checkpoints are retained
as controls; their original fitting manifests must match.

The fixed CE was trained previously on RETECO training data. Whole-domain
exclusion in this round applies to query adaptation, not to the entire CE
pipeline. Native panels are development/diagnostic data with prior exposure.
Independent external questions and labels never enter fitting.

## Inference and controls

First assess the already graded fourth external block (96 MuSiQue questions,
32 temporal-news questions) as development. Retain its original frozen top-100
lists and canonical CE cache. Compare the frozen fusion, archived pooled,
positive/KL query adapters, and both newly trained objectives. For every
adapted family/seed report ordinary equal-z fusion, reference-variance
normalization (adapted scores centered and divided by frozen dense standard
deviation), and fixed RRF k=60. None of these rules has a tuned coefficient.
They share candidate IDs and CE scores. All adapted correction arms use two
query inputs; all top-100 recall values are equal by construction.

Primary contrasts use ordinary equal-z inference: fused-objective query
training versus dense-only pairwise training, versus archived KL, and versus
the frozen fusion. Calibration-only controls retain the original KL weights
and change only score combination. Record every seed and all controls,
including declines. Use the established joint seed/query-source bootstrap
within fixed hop/temporal strata, with pointwise intervals.

## Confirmation gate

Advance to a fresh confirmation block only if the fused-objective arm's
MuSiQue mean exceeds frozen fusion, dense-only pairwise training, ordinary
KL fusion, KL reference-variance fusion and KL RRF by at least 0.002 each;
each seed must improve over frozen fusion and ordinary KL. Its mean temporal
news loss against frozen must be no worse than 0.005. This gate selects no
hyperparameter; it determines whether to spend a reserved confirmation block.
If the gate fails, end this comparison and retain all results without opening
another fresh block or evaluating official dev.

If the gate passes, reserve 16 unique new questions per MuSiQue hop stratum
by deterministic forward scan after position 385, excluding all earlier IDs
and normalized texts, and 32 temporal-news questions at positions 264–295.
Freeze every arm's predictions before grading. Evaluate all registered
seeds, not a best seed. This smaller MuSiQue block respects the remaining
four-hop question inventory. Its size and all strata remain explicit.

## Cost and research claim

Report separate canonical-CE target creation cost, eighteen training fits,
two-query inference cost, all input/padded tokens, windows/batches, actual
timing, memory and hardware-specific GPU-hours per thousand questions. Shared
CE caching is experimental reuse, not a deployed call reduction. API charges
and generated tokens are zero. This tests a specific mechanism and has
precedents in fusion-aware learning and index-preserving adaptation; method
novelty will be assessed from the completed contrasts rather than assumed.
The maintained official-dev reference stays 0.40674178096988606.

Unit clarification (2026-12-02): the previous wording called the 250/192 document window units words. The unchanged `windows_of` implementation slices BGE tokenizer token IDs. This corrects the description only; no input, score or experiment parameter changed. The separate 256-word query pre-cap remains as implemented.
