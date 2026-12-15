# What Remains to Rerank? First-Stage Retrieval, Candidate Separability, and the Benefit of Deeper Neural Reranking

**Date:** 2026-12-15

**Status:** empirical report; not a paper draft and not a submission claim.

**Scope:** RETECO TRAIN (1,211 topics), BRIGHT (1,384), BEIR SciFact (300), BEIR NFCorpus (323), BEIR FiQA (648), SciDocs (1,000; mxbai/BM25 cross-check and E5 second-encoder check), BEIR ArguAna (1,406; distribution-shift check with mxbai+BGE), BEIR TREC-COVID (50 queries; BM25-pool restricted probe), BEIR Touché-2020 (49 queries; BM25-pool restricted probe), BEIR Quora (200 queries), BEIR NQ (200 queries), BEIR DBPedia-Entity (200 queries), BEIR Climate-FEVER (200 queries) (all four BM25-pool restricted probes), BEIR CQADupStack (12 domains, 457,199 documents, 13,145 queries; official data and full-corpus pipeline prepared, no final scores evaluated in this phase), plus the frozen SemEval-2027 DEV system (519 topics).

## 0. Revision note

This report replaces the earlier informal claim that reranking depth gives a stable gain and that a global fusion weight can recover most of it. The corrected position is narrower:

- Depth helps on RETECO and BRIGHT. On the external BEIR analysis datasets the point estimates are small and the paired intervals all include zero: SciFact +.00070 [−.00404,+.00617], NFCorpus +.00012 [−.00419,+.00455], FiQA +.00228 [−.00068,+.00537].
- A RETECO-fitted global weight **does not transfer**; on NFCorpus it is significantly worse than equal weighting.
- Fixed-reference normalization is worth about half of the RETECO depth gain and about half of the BRIGHT 2×2 depth decomposition, but is negligible or negative externally.
- The frozen SemEval artifact is deterministic on replay; the live system has not been shown stable.
- A headroom diagnostic now separates the SciFact ceiling effect from NFCorpus and FiQA, where relevant documents exist beyond rank 30 but BGE does not score them highly enough to realise the gain.
- The effect is **model-pair dependent**: a BM25 first stage reverses NFCorpus (+.00768 vs +.00012) and enlarges FiQA (+.01672 vs +.00228). On frozen mxbai pools, Qwen3-Reranker-0.6B leaves the SciFact/NFCorpus totals null but gives FiQA +.00430 [+.00112,+.00783]; on BM25 pools it gives SciFact +.00940 (ns), NFCorpus +.01016 [+.00403,+.01694], and FiQA +.02022 [+.01461,+.02626]. Qwen's FiQA absolute level is below BGE, and its normalization component is positive on all three datasets (NFCorpus Qwen−BGE scale +.00402 [+.00002,+.00792]).
- A random 100-case audit of deep non-gold entrants finds 17 relevant, 58 partial, 25 off-topic (90% agreement, κ=.824); the extreme-tail 4/8/8 rate is not the population rate.
- FiQA's deep-relevant count was corrected to 238 documents over 187 queries (13.95% of judged relevant documents); the earlier 658/347/38.6% figures counted relevant documents that were not in the retrieved top-100. RETECO's top-10 flow is 329 distinct deep non-gold entrants and 25 displaced shallow positives over 24 queries; 120/15 are the 499-query subset, not the full set.
- Cross-retriever matching shows that the BM25-deep documents which succeed are disproportionately already in the mxbai top 30: FiQA BGE 41/43 and Qwen 34/38; NFCorpus 19/27 and 33/40; SciFact 3/3 and 7/7. The reverse direction is much smaller. This is descriptive, not causal, but it explains why a weaker first stage can look like it has more depth headroom.
- The 68 FiQA common queries carry only 20.6% of the +.01443 BM25−dense gap; 84 BM25-only queries carry 67.8%. NFCorpus is the opposite extreme: its 122 common queries carry 86.0% of +.00756. The common-query subset is therefore not a general proxy for the total effect.
- The candidate and score effects interact on NFCorpus: `I=G_D−G_C−G_B+G_A=+.01303 [+.00259,+.02340]` (Holm .0397); SciFact and FiQA interactions are unresolved. Candidate and score are joint determinants, not independent knobs.
- A fixed-candidate FiQA sweep, holding the BM25 top-100 set and pure-reranker scores fixed, drives the BGE depth gain monotonically from +.0353 at pure BM25 order to −.0095 at pure mxbai order; the first-stage recall@30 rises .381→.482 over all 648 queries (.548→.693 over the 450 evaluable queries) and the first-stage/BGE Spearman rises .386→.655. This is the cleanest separability evidence; the random-order arm is a manipulation check, not a quality-matched baseline.
- SciDocs (1,000 queries, 25,657 documents) now has the same mxbai-vs-BM25 BGE check rather than only an E5 run. mxbai+BGE is flat (.22993→.22983, −.00010 [−.00173,+.00151]); BM25+BGE gains +.00153 [+.00005,+.00302]. mxbai remains far higher in absolute nDCG (.2299 vs .1646), so the sign again follows the candidate pool and the reranker, not the corpus. The provenance asymmetry is large: 97 BM25-deep documents are promoted, 82 (84.5%) were already in the mxbai top 30; in the reverse direction 62 mxbai-deep documents are promoted, 26 (41.9%) were already in the BM25 top 30.
- E5-large-v2 is a second dense retriever, but it does **not** reproduce a positive depth gain. The earlier E5 K30 numbers were computed by sorting all 100 candidates and then discarding documents whose initial rank exceeded 30; corrected prefix-restricted evaluation gives SciFact +.00109 [−.01247,+.01661], NFCorpus −.01584 [−.02439,−.00761], FiQA +.00481 [−.00619,+.01550], and SciDocs −.00686 [−.01072,−.00296]. Equal-z E5+BGE fusion is positive only on FiQA (+.01164 [+.00698,+.01620]); NFCorpus is −.00114, SciDocs +.00098 (ns), SciFact −.00186. The earlier positive E5 claims are withdrawn. On the same E5 pools Qwen gives NFCorpus **+.00535 [+.00075,+.01045]** (Qwen−BGE +.00649 [+.00249,+.01072]), SciDocs **+.00234 [+.00042,+.00437]** (Qwen−BGE +.00136 [−.00072,+.00349], unresolved), SciFact +.00131 [−.00518,+.00801] (ns), and FiQA +.00995 [+.00490,+.01513] (smaller than BGE +.01164; Qwen−BGE −.00169, ns); the E5 pool therefore has no reranker-independent sign. The cross 30,573 checks and the E5 38,611 checks both pass (69,184 total).
- Candidate-source × first-stage-score 2×2s on SciFact, NFCorpus, and FiQA show that z-normalization does not make mxbai and BM25 scores interchangeable (D−A −.0752 [−.1026,−.0479], −.0665 [−.0842,−.0493], and −.1704 [−.1932,−.1487]); the depth gain is jointly determined: candidate source is the larger average effect, but NFCorpus has a resolved candidate×score interaction (+.01303 [+.00259,+.02340], Holm .0397). The effective raw-weight diagnostic is separate from the deployed z-fusion and is reported as an in-sample check, not a method.
- Two evaluation scripts previously read cached `rel` rather than full qrels. FiQA's dense caches drop positives for 244 of 648 queries (420 documents); correcting this changes the constructed competitor-mix curve (all-BM25 K30 .35424→.33316, all-mxbai K30 .49510→.45783, K100 .46319→.43221), but preserves the monotone reversal (+.09905 to −.02562). SciFact, NFCorpus, and SciDocs caches pass the full-qrels audit.
- The SciDocs Qwen−BGE difference was mis-subtracted (+.001994); the correct difference is +.001358 [−.000719,+.003493], so Qwen's advantage over BGE on that pool is unresolved. Qwen's own depth gain remains +.002338 [+.000415,+.004372].
- Fixed-budget selection is now evaluated with standard truncated three-way RRF selecting globally from the mxbai top-100, not only with the earlier fixed-head K40 prototype. At K25, FiQA reaches .4974/.4951 (BGE/Qwen) and exceeds the stronger K100+E5 baseline (Qwen resolved, BGE borderline); NFCorpus and SciFact do not reach that baseline, and SciDocs is significantly below it (.227742 vs .230458, −.002716 [−.004922,−.000525]). Adding BM25 support terms to K100 does not beat K100+E5 in any primary cell; the only resolved support comparison is negative on SciDocs. The earlier fixed-head K40 label-oracle result is retained only as a labelled prototype; the fixed-head exact DP oracle shows only +.0006–.0043 of headroom, and neither a relevance learner nor a binary marginal-utility pilot beats standard RRF. No deployable learned selector is claimed.
- ArguAna (1,406 queries, 8,674 documents, one relevant per query) is now a fifth public external collection. The 2026-12-15 correction removes each query's same-ID document from every candidate list (1,298/1,406 queries affected; top-101 then remove self then truncate to 100). Frozen RRF K25 now scores .680489 versus .695157 for sequential K25 (difference −.014668 [−.020896,−.008675]), .685199 for K100+E5 (−.004709 [−.010186,+.000429], unresolved), .689721 for support20 (−.009231, resolved negative), and .683405 for plain K100; it is also below RRF-only .515950. The earlier .471528/.479527 table and its comparisons are withdrawn as a self-match bug. Only BGE on the mxbai pool was run; no Qwen result exists for ArguAna. Stage timings are in §4.9 and §7.

- TREC-COVID (50 queries, 171,332 documents) and Touché-2020 (49 queries, 382,545 documents) were evaluated on a restricted BM25-pool protocol: BM25 top-100 lists define a candidate union (4,370 and 4,845 documents), and only that union is scored by mxbai, E5, BGE, and Qwen. This is not the open-corpus mxbai top-100 protocol and cannot be presented as a full-corpus replication. On TREC-COVID the frozen RRF K25 is unresolved against K100+E5 for BGE (difference +.001297 [−.006223,+.008908]) and Qwen (+.001669 [−.008473,+.012137]); Qwen K25 beats sequential K25 (+.007231 [+.000417,+.014399]). On Touché-2020 Qwen K25 beats K100+E5 (+.017221 [+.003012,+.032228]) but is far below support20 (.363322) and RRF-only (.396149); the restricted probe therefore has no universal K25 conclusion.
- Real component timing on SciFact (5,183 documents, 20 queries, one shared RTX 3090) is reported in §4.17: BM25 index build 1.18 s, corpus encoding 68.5/68.6 s for mxbai/E5, rerank K25/K100 means 414.9/1545.3 ms (BGE) and 1285.8/4975.4 ms (Qwen), and the composed query path (both dense encoders, both retrievers, selection, rerank) drops from 1694.3 to 563.9 ms (BGE) and 5124.4 to 1434.8 ms (Qwen) at K25 versus K100. These are shared-GPU, short-corpus, 20-query measurements, not a deployment SLA.
- A 2026-12-15 audit corrected the set-exchange label sign and widened labels to the full 25×75 grid (1,875 exchanges per query per reranker), separated BGE/Qwen inputs with pair audits, removed query self-matches on ArguAna, replaced with-replacement permutation sampling by true permutations, and verified leak-free direct triage (18 checks). The corrected marginal/learning/triage numbers and the new protected-head, global-K25 decomposition, adaptive-head, local-exchange, and identity-audit experiments are in §4.18. The earlier 2026-12-14 exchange-utility table, marginal BGE/Qwen duplication, and diagonal ArguAna numbers are invalid and must not be cited.
- On a 200-query Quora external probe with a restricted BM25 top-100 pool union (19,047 documents; dense and rerankers scored only inside the pool), the exact two-stage K15 selector does not improve on two-way RRF K15: BGE .809092 vs .811415 (difference −.002322 [−.007050,+.000889]) and Qwen .804950 vs .805541 (−.000590 [−.003526,+.002091]). Both intervals include zero; this is a scope-limited external check, not an open-corpus replication (§4.20).
- On 200-query restricted BM25-pool probes for NQ (19,593-document union) and DBPedia-Entity (18,469-document union), dense and reranker scores are confined to the pool. Exact two-stage K15 versus two-way RRF K15 is unresolved on both rerankers: NQ BGE .587924 vs .588835 (−.000911 [−.005772,+.003535]), Qwen .519534 vs .518883 (+.000650 [−.000575,+.002355]); DBPedia-Entity BGE .362963 vs .362940 (+.000023 [−.002670,+.002632]), Qwen .353440 vs .355125 (−.001685 [−.005020,+.001464]). NQ two-stage is significantly below K100+E5 on both rerankers; these are scope-limited probes, not open-corpus replication (§4.20).
- On a 200-query restricted BM25-pool probe for Climate-FEVER (11,498-document union), dense and reranker scores are confined to the pool. Exact two-stage K15 versus two-way RRF K15 is negative and unresolved on both rerankers: BGE .297762 vs .299862 (−.002100 [−.006550,+.002263]), Qwen .297621 vs .300315 (−.002695 [−.006665,+.001133]). Qwen two-stage is significantly below K100+E5 (−.011606 [−.020994,−.002438]); this is another scope-limited probe, not open-corpus replication (§4.20).
- An expanded SciFact budgeted system benchmark (§4.21) measures two-way K15, exact two-stage K15, three-way K25, and full K100 in one actual query-path harness, plus a two-round split of two-stage K15. On the shared server, two-stage K15 uses 121,388/137,773 reranker tokens (BGE/Qwen) versus 777,949/855,495 for K100, while the corpus is only 5,183 documents, the run has 20 queries, and heavy tenancy inflates encoding/timing; it is not a served SLA.

- Truncated multi-retriever ranks and small candidate replacements were re-examined in the third phase (2026-12-16). The corrected V2 no longer reranks the displaced known document twice (maximum union with the final set is K=15; zero over-budget queries). Dataset-stratified paired bootstrap is now used throughout; V1=.549994, V2=.558499 (V2−two-stage +.000519 [−.002009,+.003026]), V3=.557225 (V3−two-stage −.000755 [−.002054,+.000364]).
- A single BM25-ranked replacement in the two-way K15 pool improves macro nDCG@10 to **.560117** (two-way .555600; +.004517 [+.002301,+.006941]); G/L/C = new +.004887, removed −.001225, shared +.000856. Replacing one document with BM25 top, dense top, E5 top, three-way RRF top, or next-mxbai gives .560117, .556232, .556982, .558225, .556232. M4 unique diagnostics: in 655/1271 queries the BM25 replacement j was outside E5 top-100; j was relevant in 71, entered top-10 in 387; the removed document was relevant in 57 and in top-10 in 326.
- With the BM25 missing-rank term corrected at the boundary, the three-way first stage gives direct .558151 versus standard .552860; its two-stage counterpart gives .557015 versus .557980. Boundary minus standard changes the second-stage contribution by −.006255 [−.010264,−.002538] (sign flipped relative to standard). Boundary versus the matched weight control is unresolved (+.001262 [−.000262,+.002812]). On the four restricted external collections, same-information three-way RRF K15 (.507033) exceeds two-stage (.504161) by .002872 [.000880,.004883], reversing the +.005120 three-way advantage seen on the three primary datasets.
- M1 visible-depth sweeps show that boundary correction matters mainly when the visible BM25 depth is shallow: with standard direct scoring at BM25 depth 10/25/50/100 the values are .557695/.553753/.554269/.552860; with boundary they are .556254/.557446/.557864/.558151. M3 multi-swap curves peak at one BM25 replacement and then fall; at m=15 the score collapses. P1 stage-1-width controls show that K15 current width max(25,K) (.557980) exceeds fixed-50 (.555672) and double-K (.557268), while K25/K40 current width makes the two-stage policy identical to three-way RRF (.559158/.558096) and fixed or doubled widths are lower.
- M2 candidate-protocol controls (SciFact/NFCorpus/FiQA, 1,271 queries) confirm that the information available inside the candidate pool changes the selection conclusion. Two-stage vs two-way is resolved negative under mxbai-pool restricted auxiliaries (B−A −.003866 [−.006956,−.000873]) and C−A is −.054018; D−C is unresolved. Two-stage beats direct three-way by +.005120 in A, but is .001061 below it in D. This is evidence that the truncated-rank mechanism, not only the selector weight, determines the observed benefit.
- CQADupStack official data were prepared from `BeIR/cqadupstack` and `BeIR/cqadupstack-qrels` (12 domains, 457,199 documents, 13,145 queries, 23,703 qrel rows), uploaded with a frozen full-corpus pipeline, and intentionally not scored or evaluated here.

Seven process corrections are recorded here so they are not repeated:

1. The first SciFact run was invalid: `--lambdas 0,0.05,3` was parsed as `start=0, stop=0.05, step=3`, leaving only λ=0. The corrected parser is `start,step,stop` with `np.arange(start, stop + 1e-9, step)`. All numbers below use the corrected run.
2. An earlier audit said the SemEval live repeat was blocked because the six cross-encoder checkpoints were unpublished. They are present locally with pinned MD5s. The actual blocker is different: the full live chain also needs the original Qwen3-8B/4B and the 4B/8B reranker weights. A 16 GB Qwen3-8B base checkpoint is present under `/homeB`, but the 4B-Instruct and Qwen3-Reranker-4B entries under `/homeC/wujiaheng/RETECO/models` are empty directories, and the Qwen3-Reranker-8B and Yuanbao checkpoints are absent. No live-repeat claim is made.
3. The Qwen FiQA reports' internal `cross` blocks were computed with candidate-local `rel`; that inflates the ideal DCG and makes A/D look about .038 higher on the mxbai pool. Against the full FiQA qrels, mxbai A .511646→.473608 and D .516372→.477909. Every Qwen FiQA number in this report — on mxbai and BM25 pools — uses the full-qrels recomputation in `results/analysis/qwen_fiqa_analysis_20261213.json` and `results/analysis/qwen_bm25_fiqa_analysis_20261213.json`; the raw reports are kept only as run logs.
4. The earlier candidate×score 2×2 used a tokenization mismatch and the wrong BGE-score map for cell B; its B/C/D cells were invalid. The corrected script counts BM25 query terms as a set, reads BGE from the matching candidate-pool report (`missing_bge=0`), and reproduces both the dense and BM25 diagonals exactly (all four diagonal checks have diff 0.0). This report uses only `cross_*_fixed_*` and `cross_depth_*`; the earlier `cross_scifact_20261213` / `cross_nfcorpus_20261213` / `cross_fiqa_20261213` artifacts are superseded.
5. The first E5 report had a K30 evaluation bug: it sorted all 100 BGE scores and then filtered the top-10 by initial rank <= 30, so the K30 ranking could contain fewer than ten documents. It affected 271/300 SciFact, 291/323 NFCorpus, 634/648 FiQA, and 875/1,000 SciDocs queries. All E5 numbers now come from `scripts/reanalyze_e5.py` and the fixed caches `e5_*_fixed_20261214.json.gz`; the oracle also sorts by graded relevance instead of candidate order. The old `e5_*_20261214.json.gz` files are raw score caches only.
6. `constructed_competition.py` and `cross_dataset_multiplicity.py` read cached `rel`; FiQA's dense caches omit positives for 244 queries (420 documents). The scripts now take the full qrels and the audit is in `scripts/audit_full_qrels.py`; SciFact/NFCorpus/SciDocs caches pass. The corrected FiQA constructed values are in §4.13. The SciDocs Qwen−BGE difference is corrected to +.001358 [−.000719,+.003493] and is no longer called significant.
7. The earlier fixed-head K40 prototype and its label-based oracle have been relabelled: the legacy rank-1000 RRF and greedy label selection are not the standard definitions. All current selection claims use standard truncated three-way RRF with missing ranks contributing zero, a fixed-budget exact DP oracle for the headroom bound, and held-out-dataset learners; the old Greedy Oracle is retained only as a comparison and is not a bound. The review's K25/global-RRF, selection-scale decomposition, permutation, symmetric-control, and learner checks are reported in §4.15.

## 1. Questions and decision rules

The report asks five questions.

**RQ1 — Depth.** Does moving the reranker from the dense top-30 to the top-100 improve nDCG@10, and does the direction replicate outside RETECO/BRIGHT?

**RQ2 — Normalization.** At fixed candidates, how much does changing the score-normalization reference recover? Is that share stable across datasets?

**RQ3 — Calibration transfer.** Can one global fusion weight, selected out-of-fold, replace deeper reranking? Does a RETECO-fitted weight transfer to another dataset?

**RQ4 — Cost.** What do K=50/60/100 cost in wall time, tokens, and peak GPU memory on a real RTX 3090?

**RQ5 — Freeze stability.** Is the frozen 0.40674 SemEval system reproducible at the artifact level, and what is known about live-run stability?

Decision rules used here, fixed before the external runs were interpreted:

- A depth effect is called replicated only if the point estimate is positive and its paired 95% interval excludes zero on the new dataset.
- A calibration method is called useful only if it beats equal-z out-of-fold with a positive interval on at least two datasets, not merely on the dataset used to fit it.
- A cost frontier is called deployable only if quality is statistically indistinguishable from K=100 on at least two datasets while tokens or time fall materially.
- “Not significant” means the interval includes zero. It does not mean the effect is zero; it means this sample does not establish it.

These rules are deliberately conservative. Five datasets with different qrel densities and candidate headroom are not enough to support a universal law.

## 2. Protocol

### 2.1 Data and labels

| Dataset | Split | Queries | Corpus | Relevance | Role |
|---|---|---:|---:|---|---|
| RETECO | TRAIN, 3-fold OOF | 1,211 | 13 domains | graded qrels, domain macro | in-domain development |
| BRIGHT | full released set | 1,384 | 12 collections | binary/graded per collection | reused external replication |
| BEIR SciFact | test | 300 | 5,183 | qrels/test.tsv, 0/1 | external analysis |
| BEIR NFCorpus | test | 323 | 3,633 | graded qrels/test.tsv | external analysis |
| BEIR FiQA | test | 648 | 57,638 | binary qrels/test.tsv | external analysis |
| SciDocs | test | 1,000 | 25,657 | qrels/test.tsv | directional external collection; mxbai/BM25 and E5 checks |
| BEIR ArguAna | test | 1,406 | 8,674 | qrels/test.tsv, one relevant per query | directional distribution-shift check; mxbai+BGE |

RETECO and BRIGHT were used in the earlier P0 analysis. SciFact, NFCorpus, and FiQA were not used to choose the depth, λ, or normalization rules in this report; they are the external analysis checks here, although all are public and may appear in encoder pretraining data. SciDocs, ArguAna, TREC-COVID, and Touché-2020 are additional public collections added later as directional checks, not replications of the original protocol; TREC-COVID and Touché use a restricted BM25-pool protocol and are not open-corpus runs.

For BEIR, retrieval uses the corpus and queries only. Qrels are read after the ranking is fixed, for nDCG@10, and for the out-of-fold global-CV λ selection described below; the query's own label does not enter its own score or its fold's λ. No qrel or gold label enters dense retrieval, BGE scoring, or fixed-reference statistics. The RETECO-λ transfer uses no BEIR qrels at all.

### 2.2 Ranking pipeline

1. Dense retrieval: `mxbai-embed-large-v1`, cosine similarity, top-100 per query. The query prefix is `Represent this sentence for searching relevant passages: `; documents are mean-pooled without a prefix.
2. Reranking: `BAAI/bge-reranker-v2-m3` cross-encoder, fp16, max length 512, one window; the official BEIR depth runs use batch 8, and the 100-query timing benchmark uses batch 8. The earlier RETECO/BRIGHT banks use the frozen tuned cross-encoder; the BEIR runs use the public base checkpoint, not a RETECO-finetuned one.
3. Fusion: per query, z-score the dense score and the BGE score over the scored candidate set, then sum with weight λ on BGE:
   `score = z(dense) + λ · z(bge)`.
   Equal-z means λ=1.
4. Fixed-reference: standardize BGE scores with the top-30 mean/std and dense scores with the top-100 mean/std, then sum. This isolates the score-scale change from the candidate-set change.
5. Global CV: one λ per K, selected on the other two RETECO folds (or, on BEIR, selected by 3-fold CV over queries), then applied out-of-fold. It is a single global number, not a per-query or per-domain weight.
6. RETECO-λ transfer: the λ selected on RETECO at the same K, applied unchanged to BRIGHT/SciFact/NFCorpus/FiQA. This is a transfer test, not a refit.
7. Oracle: λ selected on the same evaluation queries. It is an upper bound only and is never presented as deployable.

### 2.3 Metrics and uncertainty

The metric is `trec_eval`-style nDCG@10 with **linear qrels gains** and every judged relevant document in the ideal DCG (`scripts/beir_metrics.py`). Dataset scores are macro-averages over queries; RETECO is additionally macro over 13 domains. Intervals are paired query bootstrap (4,000 draws, seed 17) for the external BEIR runs, and the previously documented paired/domain bootstrap for RETECO/BRIGHT. Domain-macro point estimates and query-level intervals answer different questions; both are reported where available.

## 3. Headline cross-dataset result

All BEIR numbers below use **trec_eval-style `ndcg_cut_10` with linear qrels grades** (`scripts/beir_metrics.py`). This matters for NFCorpus, whose qrels are graded; the exponential-gain implementation used in the earlier draft inflated its absolute nDCG.

| Dataset | N | Equal-z K30 | Equal-z K100 | Depth Δ (K30→K100) | 95% CI | Scale effect | Candidate effect |
|---|---:|---:|---:|---:|---|---:|---:|
| RETECO TRAIN | 1,211 | .262416 | .271695 | **+.009278** | [+.004498, +.015005] | +.00524 | +.00404 |
| BRIGHT | 1,384 | .158945 | .167307 | **+.008362** | not computed | +.004098 | +.004264 |
| BEIR SciFact | 300 | .772548 | .773250 | +.000701 | [−.004040, +.006168] | −.000040 | +.000741 |
| BEIR NFCorpus | 323 | .397469 | .397591 | +.000122 | [−.004189, +.004549] | **−.002781** | +.002903 |
| BEIR FiQA | 648 | .484358 | .486642 | +.002284 | [−.000682, +.005374] | +.000993 | +.001291 |

Notes:

- RETECO and BRIGHT scale/candidate effects are the 2×2 decomposition defined in §5; their CIs are not paired against K100 in the current artifact.
- BEIR scale and candidate effects are equal-weight averages of the two 2×2 contrasts. Their paired query bootstrap intervals are reported in §5. The interaction term is zero by construction of the average, but the two underlying contrasts need not agree.
- The RETECO interval is the shared-support bootstrap; the external intervals are paired query bootstrap. Do not compare interval widths mechanically across datasets.
- The scale/candidate columns are averages of the two 2×2 orderings, so they sum exactly to the total (no separate interaction term). The scale share is 56.4% on RETECO and 49.0% on BRIGHT. The fixed-reference intervention at K30 is a different, single-path quantity: it recovers +.004525, or 48.8% of the RETECO gain. Do not use 48.8% and 56.4% interchangeably.

The direction is clear. The depth gain that motivated the project is real on RETECO and BRIGHT, but it is **not established** on any external BEIR analysis dataset. On SciFact the candidate effect is positive but small and the total interval spans zero. On NFCorpus the candidate effect is positive, while the scale effect is significantly negative and cancels it. FiQA has the largest external point estimate (+.00228) and the largest oracle gain, but its interval still includes zero and its scale/candidate components are individually uncertain. The three failures have different mechanisms; “external datasets have no headroom” is not a sufficient explanation.

## 4. External datasets in detail

### 4.1 SciFact

SciFact has 300 test queries and 5,183 documents. Dense top-30 gives .746049 when re-sorted by the dense score (the retrieval-order variant is .747279; 115 near-tie inversions, same candidate set). Equal-z fusion raises that to .772548 at K30, a +.026499 gain over dense alone. The oracle over K and λ is only .774039 at K30, so the remaining ranking headroom is about .0015.

| K | BGE only | Equal-z | Fixed-ref100 | RETECO-λ transfer | Oracle λ | Oracle |
|---:|---:|---:|---:|---:|---:|---:|
| 30 | .745438 | .772548 | .772683 | .773548 | 1.35 | .774039 |
| 50 | .737870 | .773547 | .771583 | .769041 | 1.10 | .773684 |
| 60 | .738358 | .773549 | .771583 | .767976 | 1.10 | .773675 |
| 75 | .736924 | .775127 | .773250 | .769746 | 1.00 | .775127 |
| 100 | .732601 | .773250 | .773250 | .770313 | 0.80 | .774856 |

Three observations:

- BGE alone **degrades** from .745438 at K30 to .732601 at K100 (−.012837). This is the same qualitative failure seen on RETECO.
- Fusion is flat: .772548 → .773250, +.000701, CI [−.004040, +.006168]. The K75 point is .775127, but that is a single point on a flat surface, not a trend.
- Fixed-reference at K30 gives .772683, +.000134, paired CI [−.003122, +.003699]. That is negligible.

The RETECO-λ transfer is +.001000 at K30, CI [−.001521, +.004347], but negative at K50–K100 (K100 −.002936). No external SciFact cell supports a calibration gain.

### 4.2 NFCorpus

NFCorpus has 323 test queries and 3,633 documents. Dense top-30 is .392629 when re-sorted by the dense score (retrieval order .394606); equal-z at K30 is .397469; the in-sample oracle is .403285.

| K | BGE only | Equal-z | Fixed-ref100 | RETECO-λ transfer | Oracle λ | Oracle |
|---:|---:|---:|---:|---:|---:|---:|
| 30 | .362927 | .397469 | .394183 | .391992 | 0.75 | .403285 |
| 50 | .357598 | .396320 | .396213 | .391817 | 0.75 | .403340 |
| 60 | .354496 | .396286 | .396852 | .391995 | 0.60 | .403238 |
| 75 | .351548 | .398702 | .397901 | .391753 | 0.65 | .403447 |
| 100 | .344749 | .397591 | .397591 | .387100 | 0.65 | .404004 |

BGE alone falls from .362927 to .344749 (−.018178). Fusion is again flat: +.000122, CI [−.004189, +.004549]. Fixed-reference at K30 is **.394183, −.003286, paired CI [−.005811, −.000950]** — significantly worse than equal-z. This is the clearest external failure of the fixed-reference rule.

The RETECO-λ transfer is negative at every K; at K100 it is −.010491, CI [−.016710, −.004419]. The RETECO weight is too large for this data.

### 4.3 FiQA

FiQA has 648 test queries and 57,638 documents, with binary qrels. Dense score-order nDCG@10 is .446757 at K30; equal-z fusion at K30 is .484358, and BGE alone is .457840. Equal-z rises to .486642 at K100, a gain of +.002284 with 95% CI [−.000682, +.005374]. The BGE-only arm falls by .014960 over the same range. The 2×2 components are scale +.000993 [−.001437, +.003593] and candidates +.001291 [−.000216, +.003085]; both are positive but neither is resolved.

The RETECO-λ transfer is +.000069 at K30 [−.004239, +.004309] and −.000121 at K100 [−.005983, +.005919]. FiQA thus gives no transfer gain and no significant depth gain, despite having the largest oracle gain of the external sets: the depth oracle rises .698433→.812468 (+.114035), recall rises .6546→.7811, 187 of 648 queries have a relevant document beyond rank 30, and 238 of 1,706 judged relevant documents are deep. Fusion captures 2.0% of that oracle gain.

### 4.4 What replicates and what does not

**Replicates:** BGE-alone degradation under deeper candidates. RETECO tuned BGE loses .013295 from K30 to K100; SciFact loses .012837; NFCorpus loses .018178; FiQA (public BGE) loses .014960. The sign is consistent on all four datasets where the arm was run. Fusion protects against this loss: on RETECO fusion gains .009278, on SciFact, NFCorpus, and FiQA it is flat-to-small-positive rather than negative.

**Does not replicate:** a positive depth gain from fusion. RETECO +.009278 and BRIGHT +.008362 are positive; SciFact +.000701, NFCorpus +.000122, and FiQA +.002284 all have intervals spanning zero. Depth is not a universal free improvement.

**Does not replicate:** the value of fixed-reference normalization. It recovers 48.8% of the RETECO depth gain and about half of the BRIGHT 2×2 decomposition, but is +.000134 on SciFact and −.003286 on NFCorpus. The FiQA fixed-reference path (B−A) is +.000962, but it is not separately bootstrapped and is small relative to the external uncertainty. The normalization gain is not a property of “depth” as such; it is a property of the particular score distributions and candidate pools.

**The three external cases have different mechanisms.** SciFact has almost no depth-specific headroom: only 1.7% of its judged relevant documents are at ranks 31–100. NFCorpus has 10.1% deep relevant documents and its scale effect is negative. FiQA has 13.95% deep relevant documents and +.114 oracle headroom, yet captures only 2.0%; its scale and candidate components are both small and uncertain. This distinction is the reason the paper needs the headroom diagnostic and the decomposition, not just a cross-dataset table.

### 4.5 Depth headroom: candidate availability is necessary, not sufficient

A natural explanation for the flat external results is that the first 30 documents already contain nearly all relevant material. To test that, `scripts/headroom_diagnostic.py` computes a **true depth-oracle nDCG@10** from the retrieved pool: relevant documents in the pool are placed first, and the ideal DCG uses every judged relevant document in the qrels, so relevant documents missing from the pool are penalised. This is deliberately harsher than an “oracle over the pool only” calculation.

| Dataset | Queries | Depth oracle@10, K30→K100 | Recall@30→@100 (domain macro) | Deep relevant share | BGE@10, K30→K100 | Fusion@10, K30→K100 | Fusion capture |
|---|---:|---:|---:|---:|---:|---:|---:|
| RETECO TRAIN | 1,211 | .554684→.711659 (+.156975) | .4963→.6611 | 16.5% | .256438→.243143 (−.013295) | .262416→.271695 (+.009278) | 5.9% |
| BEIR SciFact | 300 | .945377→.962044 (+.016667) | .9450→.9617 | 1.7% | .745438→.732601 (−.012837) | .772548→.773250 (+.000701) | 4.2% |
| BEIR NFCorpus | 323 | .584934→.696897 (+.111963) | .2746→.3761 | 10.1% | .362927→.344749 (−.018178) | .397469→.397591 (+.000122) | 0.1% |
| BEIR FiQA | 648 | .698433→.812468 (+.114035) | .6546→.7811 | 13.95% | .457840→.442880 (−.014960) | .484358→.486642 (+.002284) | 2.0% |

1. **SciFact has little *depth-specific* headroom.** The top 30 already contain 94.5% of judged relevant documents; adding ranks 31–100 can raise the depth oracle only +.0167. Only 5 of 300 SciFact queries have any deep relevant document, so the dataset has little power to detect a depth effect. This is **not** a claim that SciFact ranking is near-perfect: its K30 depth oracle is .945 while fusion is .773, leaving .172 of ordinary ranking headroom that better scoring could target.
2. **NFCorpus has substantial depth headroom but does not realise it.** The depth oracle rises +.1120 and candidate recall rises +.1015, yet fusion gains only +.000122. BGE-alone simultaneously loses .018178. The deep relevant documents exist, but the BGE scores do not identify them, and the scale correction is negative.
3. **FiQA has the largest external headroom and still captures almost none of it.** Its depth oracle rises +.1140, recall rises +.1265, 13.95% of judged relevant documents are deep, and 187 of 648 queries have at least one; fusion gains +.002284 (2.0% capture) with an interval spanning zero. This rules out “no deep positives” as the explanation for FiQA and again points to score identification.
4. **RETECO has both.** It has .1570 depth headroom and a positive, if modest, fusion gain (+.009278), while BGE-alone still degrades.

The FiQA separability check makes the score-identification mechanism concrete. Under mxbai, 238 deep relevant documents occur over 187 queries, but only 7 of them (2.94%) enter the full-100 equal-z top-10; the query-macro rate at which BGE scores a deep positive above a shallow non-gold document is 48.1% (pair-weighted 47.2%). Under BM25 the deep set is smaller (183 documents over 152 queries), yet 43 (23.50%) enter the top-10 and the win rate is 78.2% (pair-weighted 78.1%). The difference is therefore not candidate availability alone: BM25 leaves fewer deep positives, but they are much more separable by BGE. This is consistent with the candidate×score 2×2 and with FiQA's reversal under BM25. Artifact: `results/analysis/fiqa_separability_20261213.json`; script: `scripts/fiqa_separability.py`.

#### Common-query separability and candidate-role decomposition

The 238-vs-183 comparison above pools different queries. To control query difficulty, we restrict to queries where **both** first stages have at least one deep positive (rank 31–100, gold) and at least one shallow non-gold competitor (rank 1–30); this yields 68 FiQA queries and 120 NFCorpus queries (SciFact has only 1). On this common set we cross the source of the deep positive with the source of the shallow competitor, keeping BGE or Qwen fixed. A = mxbai positive/mxbai competitor, B = mxbai/BM25, C = BM25/mxbai, D = BM25/BM25; the score is the pairwise win rate of the deep positive over the shallow competitor. The average effects are `positive=((C−A)+(D−B))/2` and `competitor=((B−A)+(D−C))/2`; ties count 0 initially.

| Dataset | Reranker | Queries | A | B | C | D | Positive source | Competitor source |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| FiQA | BGE | 68 | .506 | .543 | .701 | .715 | **+.1834 [+.1202,+.2494]** | +.0253 [−.0051,+.0569] |
| FiQA | Qwen | 68 | .552 | .667 | .695 | .790 | **+.1332 [+.0802,+.1873]** | **+.1053 [+.0763,+.1342]** |
| NFCorpus | BGE | 120 | .334 | .397 | .423 | .477 | **+.0846 [+.0442,+.1236]** | **+.0584 [+.0299,+.0865]** |
| NFCorpus | Qwen | 120 | .319 | .475 | .385 | .516 | **+.0539 [+.0144,+.0919]** | **+.1430 [+.1128,+.1725]** |

Even on the same queries, BM25's deep positives are easier for both rerankers to separate: the D−A total is +.2087 on FiQA/BGE, +.2386 on FiQA/Qwen, +.1429 on NFCorpus/BGE, and +.1970 on NFCorpus/Qwen. The decomposition differs by reranker. On FiQA, BGE's gain is mostly the positive source (+.1834) with a small competitor term; Qwen also gains from a harder competitor set (+.1053). On NFCorpus, Qwen is more competitor-sensitive (+.1430) than BGE (+.0584). The Qwen−BGE difference in the competitor effect is **+.0800 [+.0541,+.1064]** on FiQA and **+.0846 [+.0619,+.1089]** on NFCorpus; the positive-effect difference is negative, −.0502 [−.1055,+.0038] and −.0307 [−.0610,−.0005]. With ties counted as 0.5 the pattern is unchanged. This is exploratory: the common-query filter selects easier/denser cases, SciFact has no power, and the intervals are paired query bootstrap without multiplicity correction. It supports the mechanism but does not establish a general law.

Pool alignment check: the same 300/323 query rows and the same top-100 candidate sets are used throughout. Recomputing dense-only nDCG from `retrieval.first[:K]` gives SciFact .747279 and NFCorpus .394606; re-sorting the frozen dense scores gives .746049 and .392629 because 115 SciFact pairs are near-ties with tiny score inversions. The fusion curves sort the dense scores, so the tables and text use the score-sorted values; the candidate set is identical either way.

The P0 curve’s `candidate_recall` is a query mean (.5331 at K30, .7016 at K100); the table above uses a domain macro (.4963/.6611). Both are computed from the same 100-document pool.

### 4.6 Model-pair transfer: BM25 first stage

The mxbai-first-stage results do not tell us whether depth is a property of the corpus or of the retriever/reranker pair. We therefore replaced the first stage with a simple Okapi BM25 index (k1=0.9, b=0.4), took its top 100, and reranked with the same public BGE-M3 and the same official linear-gain metric. This is a deliberate stress test, not a competitive retrieval system: BM25+BGE is weaker in absolute nDCG than mxbai+BGE on all three datasets. The BM25 index and the reranker receive the same `(title + " " + text).strip()` document string; FiQA documents have no title field, so its v2 result is numerically identical to v1, while the SciFact/NFCorpus v2 reruns verify that the unified text path reproduces the reported ranking metrics.

| Dataset | A: 30/30 | D: 100/100 | Scale (95% CI) | Candidates (95% CI) | Total (95% CI) |
|---|---:|---:|---:|---:|---:|
| SciFact | .697421 | .698057 | −.002937 [−.006485,−.000495] | +.003573 [+.000343,+.008268] | +.000636 [−.004059,+.005715] |
| NFCorpus | .323439 | .331118 | +.002918 [+.000284,+.005670] | +.004761 [+.001505,+.008662] | +.007679 [+.003343,+.012571] |
| FiQA | .299486 | .316202 | +.004746 [+.001642,+.008175] | +.011970 [+.008146,+.016453] | +.016716 [+.011832,+.022334] |

SciFact replicates the dense-first-stage pattern: flat overall (+.000636, CI crosses zero), with a negative scale component and a positive candidate component. NFCorpus **reverses** the dense-first-stage conclusion: with BM25 candidates it gains +.007679 [.003343,.012571], and both scale (+.002918) and candidate availability (+.004761) are positive with intervals excluding zero. The paired BM25−dense difference in total effect is +.007557 [.001129,.013839], driven by scale (+.005699 [.002068,.009344]). FiQA is the strongest model-pair result: total +.016716 [.011832,.022334], with both components positive, and a BM25−dense total difference of +.014432 [.008506,.020704]. FiQA's BM25+BGE absolute nDCG is only .316, far below dense+BGE (.486), yet its depth gain is an order of magnitude larger. The weaker first stage is not “better” overall; it leaves a deeper set in which BGE can recover additional positives.

These results are the strongest evidence against a corpus-only story. NFCorpus did not become easier: its BM25+BGE absolute nDCG (.331) is below dense+BGE (.398). What changed is which documents occupy ranks 31–100 and how their scores compete. A weaker first stage leaves more recoverable material for deeper BGE reranking; the dense first stage already put most of the recoverable material in the top 30, or put it there with scores that make the deep set redundant. The result also means the report cannot say “depth never helps on NFCorpus”; it can say “depth does not help under the mxbai dense pool, but does under a BM25 pool.” That is a model-pair interaction. It is now replicated on two of three external datasets (NFCorpus and FiQA), and the Qwen reranker below tests the reranker axis. A second BM25 configuration and a second dense retriever are still needed before promotion to a general mechanism.

#### Second reranker: Qwen3-Reranker-0.6B

To separate first-stage effects from reranker effects, we replaced BGE-M3 with the public Qwen3-Reranker-0.6B on the same frozen mxbai top-100 pools. The model is used with its official chat-template yes/no logits (log-softmax over true/false), one 1,024-token pair, batch 2. This is a different truncation budget from BGE's 512, so absolute levels and token costs are not directly comparable; only the within-reranker depth decomposition is.

| Dataset | A: 30/30 | D: 100/100 | Scale (95% CI) | Candidates (95% CI) | Total (95% CI) | Qwen−BGE total |
|---|---:|---:|---:|---:|---:|---:|
| SciFact | .770299 | .773937 | +.002295 [−.002210,+.007313] | +.001342 [−.001717,+.005487] | +.003638 [−.001884,+.009778] | +.002936 [−.003225,+.009446] |
| NFCorpus | .404596 | .405942 | +.001240 [−.002293,+.004715] | +.000105 [−.004158,+.004043] | +.001346 [−.003194,+.005899] | +.001224 [−.003094,+.005491] |
| FiQA | .473608 | .477909 | +.002545 [+.000083,+.005199] | +.001756 [−.000003,+.004274] | +.004301 [+.001121,+.007833] | +.002017 [−.002202,+.006379] |

On the frozen mxbai pools, Qwen does not rescue the external depth gain on SciFact or NFCorpus: both totals are positive but their intervals cross zero, and the Qwen−BGE total differences are also indistinguishable from zero. FiQA is the exception: Qwen's total is +.004301 [+.001121,+.007833], resolved and driven by a positive scale component (+.002545), while its candidate component does not exclude zero. Even there Qwen's absolute level is below BGE (A .4736 vs .4844), and the Qwen−BGE total difference is not resolved (+.002017 [−.002202,+.006379]). Its normalization component is positive on all three datasets, whereas BGE's is approximately zero on SciFact and significantly negative on NFCorpus (−.002781). The Qwen−BGE scale difference is +.002335 [−.003603,+.008625] on SciFact, **+.004021 [+.000022,+.007920]** on NFCorpus, and +.001552 [−.001907,+.005051] on FiQA. That is the cleanest evidence that the scale component is reranker-dependent, not a property of the corpus. Qwen's own ranking also degrades with depth (SciFact .772451→.767880; NFCorpus .394885→.391558; FiQA .454801→.443148), so positive fusion totals are competition effects rather than a better reranker. Qwen is slower than BGE: 1,076 s/12.90M tokens (SciFact), 1,241 s/14.34M tokens (NFCorpus), and 2,106.8 s/20.05M tokens (FiQA), peak 2,557 MiB. The Qwen FiQA report's own `cross` block was computed with candidate-local `rel`, which inflates its A/D by about .038; the table uses the full-qrels recomputation in `qwen_fiqa_analysis_20261213.json`.

##### Qwen on BM25 candidates

The reranker axis and the first-stage axis interact, so we also ran Qwen on the BM25 top-100 pools (same 1,024-token protocol). On these pools the depth decomposition is positive almost everywhere, and for NFCorpus and FiQA the totals are resolved:

| Dataset | A: 30/30 | D: 100/100 | Scale (95% CI) | Candidates (95% CI) | Total (95% CI) | Qwen−BGE total |
|---|---:|---:|---:|---:|---:|---:|
| SciFact | .700992 | .710396 | +.000961 [−.003529,+.005270] | +.008442 [−.001351,+.020637] | +.009404 [−.002046,+.022668] | +.008768 [−.002693,+.021900] |
| NFCorpus | .336730 | .346886 | +.001976 [−.000745,+.004948] | +.008180 [+.002996,+.014324] | +.010156 [+.004029,+.016942] | +.002477 [−.002574,+.007750] |
| FiQA | .284353 | .304571 | +.007012 [+.004680,+.009725] | +.013206 [+.008380,+.018571] | +.020217 [+.014609,+.026263] | +.003501 [−.002007,+.009316] |

With BM25 candidates, Qwen's SciFact total is still unresolved (+.009404), but NFCorpus becomes resolved (+.010156) and FiQA gives the largest external depth gain in this study (+.020217). The FiQA gain has both a resolved scale component (+.007012) and a resolved candidate component (+.013206). This does **not** show that Qwen is a better reranker: on FiQA its absolute level is significantly below BGE (A .284353 vs .299486; Qwen−BGE A difference −.015133 [−.022222,−.008011]), and the Qwen−BGE total difference is not resolved (+.003501). Qwen loses absolute quality but its score distribution makes the deeper FiQA candidates more separable under fusion. On NFCorpus and SciFact, Qwen's absolute level is higher than BGE's, yet the Qwen−BGE total differences still cross zero. The defensible claim is therefore narrower than “Qwen helps”: the same reranker produces different depth decompositions on different candidate pools, and a resolved gain can coexist with a lower absolute nDCG. Qwen-alone curves on BM25 pools also rise with depth (SciFact .7287→.7448, NFCorpus .3470→.3532, FiQA .3313→.3748), whereas Qwen-alone curves on mxbai pools fall; that reversal is consistent with candidate separability rather than a universal reranker property.

#### Candidate source × first-stage score (SciFact, NFCorpus, FiQA)

The BM25 experiment changes the candidate source and the first-stage score at once. To separate them, we ran a 2×2 on SciFact, NFCorpus, and FiQA with the BGE reranker fixed. A = mxbai candidates + mxbai first-stage score; B = mxbai candidates + BM25 score; C = BM25 candidates + mxbai score; D = BM25 candidates + BM25 score. Each cell z-scores its own first-stage score over its scored pool, z-scores BGE over the candidate pool, and fuses with λ=1. The BGE scores are read from the corresponding dense or BM25 report; every cell has a BGE score for every candidate (`missing_bge=0`), so no value is imputed. This is a diagnostic, not a deployable hybrid retriever.

| Cell | Candidates | First-stage score | SciFact K30 | SciFact K100 | Depth gain | NFCorpus K30 | NFCorpus K100 | Depth gain |
|---|---|---|---:|---:|---:|---:|---:|---:|
| A | mxbai | mxbai | .772548 | .773250 | +.000701 [−.004040,+.006168] | .397469 | .397591 | +.000122 [−.004189,+.004549] |
| B | mxbai | BM25 | .736027 | .728974 | −.007052 [−.015917,+.003345] | .364392 | .353387 | −.011005 [−.020371,−.001902] |
| C | BM25 | mxbai | .732172 | .742605 | +.010433 [−.002132,+.024636] | .347208 | .352978 | +.005771 [−.000480,+.012019] |
| D | BM25 | BM25 | .697421 | .698057 | +.000636 [−.003914,+.005594] | .323439 | .331118 | +.007679 [.003343,+.012571] |

For FiQA the four cells are A .484358→.486642 (+.002284 [−.000607,+.005438]), B .438650→.411312 (−.027338 [−.036275,−.018468]), C .357286→.405695 (+.048409 [.035066,.063163]), and D .299486→.316202 (+.016716 [.011726,.022142]).

The informative quantity is not the level of D but how each intervention changes the **depth gain** `G_X = nDCG_X(K100) − nDCG_X(K30)`. Writing `candidate = ((G_C−G_A)+(G_D−G_B))/2` and `score = ((G_B−G_A)+(G_D−G_C))/2`, SciFact gives candidate +.008710 [−.001656,+.018975], score −.008776 [−.015747,−.001966], total −.000066 [−.007019,+.006923]; NFCorpus gives candidate +.012166 [+.004721,+.019548], score −.004609 [−.010254,+.000950], total +.007557 [+.001129,+.013839]; FiQA gives candidate +.045089 [+.035321,+.055388], score −.030657 [−.038633,−.023278], total +.014432 [+.008490,+.020702]. The average candidate effect is larger than the score effect, but the two are not independent: the NFCorpus interaction below is resolved, so “candidate pool, not score” is too strong. The defensible statement is that candidate source and first-stage score jointly determine the depth gain. The score swap goes the other way: moving from mxbai to BM25 scores at fixed candidates *loses* depth gain on all three datasets, significantly so on SciFact and FiQA.

This also corrects the earlier claim that only D has a resolved positive depth gain. On FiQA, C (BM25 candidates + **mxbai** scores) gains +.048409 [.035066,.063163], larger than D's +.016716 [.011726,.022142]; the BM25 score is not what makes the deep FiQA documents recoverable. SciFact's total is flat because a positive candidate-source point estimate is cancelled by a significantly negative score effect. The absolute nDCG of B/C/D remains far below A (for example FiQA A .4844 vs D .2995), so a depth gain is not evidence for a better retriever. A z-score is not a common calibration across score families: changing the candidate source can help, but borrowing the other retriever's scores is not a free intervention.

#### Effective fusion weight and depth

The deployed fusion is `z(dense)+λ·z(BGE)` with λ=1. The standardized weight is fixed, but that does **not** mean the effective weight in raw score space is fixed: ranking by equal-z is equivalent to ranking by

`d + (σ_d/σ_b)·b`

so the relative raw weight is the ratio `σ_d/σ_b` and can drift as the pool grows. The median per-query change from K30 to K100 is **+7.17%** on SciFact, **+13.01%** on NFCorpus, and **+8.61%** on FiQA (script `lambda_eff_analysis.py`, output `lambda_eff_dense_v4_20261214.json`). The drift is real and largest on NFCorpus.

To test whether the drift drives the depth result, we froze each query’s K30 effective weight, expanded the candidate set to 100, and recomputed nDCG@10 with raw scores. The query-level gains are +.000915 [−.000312,+.003155] on SciFact, +.002398 [−.000642,+.005498] on NFCorpus, and +.001260 [−.000136,+.002980] on FiQA. None is resolved. This is the same intervention as the C cell of the normalization 2×2 when the K30 statistics are held fixed (the C cell uses K100 candidates with K30 statistics), and it agrees with the C−A direction: freezing the K30 weight does not create the depth gain. The drift can therefore contribute to the ranking changes, but it is not sufficient to explain the gain; the earlier claim that standardization completely absorbs the ratio was wrong.

Rank churn is also real: the mean share of top-10 positions replaced from K30 to K100 is 4.5% (SciFact), 8.1% (NFCorpus), and 4.9% (FiQA) under z-fusion; under raw-score fusion with the cell’s own λ_eff it is 3.0%, 4.4%, and 3.1%. (The earlier 8.9/16.2/9.9 figures double-counted each replacement—an exit and an entry—and are superseded.)

A raw-score fusion at the median K100 λ_eff is an in-sample stress test. It gives K30→K100 .773686→.774253 on SciFact (depth +.000567 [−.003027,+.004912]), .393990→.398193 on NFCorpus (+.004203 [+.001203,+.007801]), and .486657→.488659 on FiQA (+.002002 [−.000306,+.004707]). The K100 levels are close to or slightly above equal-z, but NFCorpus starts .0035 lower, so this is a change of baseline, not evidence that a deployable global weight recovers the gain.

#### What the extra depth actually recovers

The depth gain says that adding candidates changes nDCG; it does not say *which* documents cause the change. We therefore matched every BM25 deep relevant document (BM25 rank 31–100) to its mxbai rank, and then checked whether the document entered the fused top-10 at K100. This is a query-and-document join across the two first-stage rankings, not a comparison of aggregate curves. The forward direction is BM25 candidates into a dense retriever; the reverse direction is the symmetric dense-candidate check.

| Dataset | Reranker | Deep relevant | mxbai 1–30 | mxbai 31–100 | mxbai >100 | Entered top-10 | From mxbai 1–30 |
|---|---|---:|---:|---:|---:|---:|---:|
| SciFact | BGE | 22 | 20 | 1 | 1 | 3 | 3 (100%) |
| SciFact | Qwen | 22 | 20 | 1 | 1 | 7 | 7 (100%) |
| NFCorpus | BGE | 692 | 204 | 202 | 286 | 27 | 19 (70.4%) |
| NFCorpus | Qwen | 692 | 204 | 202 | 286 | 40 | 33 (82.5%) |
| FiQA | BGE | 183 | 132 | 30 | 21 | 43 | 41 (95.3%) |
| FiQA | Qwen | 183 | 132 | 30 | 21 | 38 | 34 (89.5%) |

The entries are not proportional to the buckets: on FiQA, 72% of the BM25 deep relevant documents are already in the mxbai top 30, yet those documents supply 41/43 of BGE's successful entrants. NFCorpus is starker: the mxbai-top-30 bucket is 29.5% of the 692 deep relevant documents, but supplies 19/27 of BGE's entrants. The reverse direction is much smaller (FiQA: 238 dense deep relevant, 7 BGE entrants, 4 from BM25 top 30; NFCorpus: 1,265 dense deep relevant, 23 BGE entrants, 14 from BM25 top 30), so the asymmetry is not a generic “deep documents always win” effect. It is consistent with the stronger dense retriever having already placed many reranker-identifiable documents in its shallow pool.

This is descriptive, not a causal estimate. A document can be in both top-30 pools, and the leave-one-out nDCG contribution is not additive across queries. The point is narrower: the documents that make BM25 deeper reranking look useful are disproportionately documents that mxbai had already surfaced, so “BM25 needs more depth” and “the dense retriever has exhausted its easy documents” can describe the same set of documents from two sides.

#### Which queries carry the depth difference?

The common-query experiment answers whether a query has deep relevant documents in both retrievers, but it does not say how much of the overall BM25−dense difference those queries carry. We partitioned FiQA into four mutually exclusive strata using the full qrels and the two K30–K100 candidate sets: both retrievers gain a new relevant document, only BM25 does, only mxbai does, or neither does. Contribution is the stratum size times its mean paired depth difference, divided by the total.

| Stratum | FiQA queries | Mean BM25−mxbai gain | Contribution | Share of +.01443 |
|---|---:|---:|---:|---:|
| Both have new relevant | 68 | +.02828 | +.00297 | 20.6% |
| BM25 only | 84 | +.07548 | +.00978 | 67.8% |
| mxbai only | 119 | −.00851 | −.00156 | −10.8% |
| Neither | 377 | +.00557 | +.00324 | 22.5% |

The 68 common queries are therefore not a proxy for the whole FiQA difference: they carry only 20.6% of the net. The BM25-only stratum, 84 queries, carries 67.8%. On NFCorpus the common stratum is 122 queries and carries 86.0% of the +.00756 difference; the BM25-only stratum has only 14 queries. SciFact has one common query and is too sparse for this decomposition. These shares are net descriptive allocations, not causal proportions; the negative mxbai-only stratum is why the shares do not sum to 100% in a simple additive reading. The different concentration is itself a dataset property: FiQA's effect is carried by queries where only BM25 has new relevant material, while NFCorpus's effect is carried by queries where both retrievers do.

#### Candidate source and score interact

The average candidate and score effects can hide a non-additive interaction. With `I = G_D − G_C − G_B + G_A`, where each `G_X` is the K30→K100 gain in cell X of the candidate×score 2×2:

| Dataset | Interaction | Paired 95% CI | Bootstrap p | Holm p |
|---|---:|---|---:|---:|
| SciFact | −.00204 | [−.01749, +.01270] | .790 | 1.000 |
| NFCorpus | **+.01303** | **[+.00259, +.02340]** | .0133 | .0397 |
| FiQA | −.00207 | [−.01767, +.01321] | .788 | 1.000 |

Only NFCorpus has a resolved interaction. The sign is informative: on NFCorpus, changing the score source hurts less when the candidate source is also changed, so the two interventions are not separable there. On SciFact and FiQA the interaction is small and unresolved. The paper therefore reports candidate and score effects as joint determinants, not as two independent knobs; the NFCorpus interaction is the reason the additive decomposition is labelled an average effect, not a structural decomposition.

#### Automated consistency checks

`test_depth_consistency.py` recomputes 30,573 checks over the three datasets: every report has the expected query count and unique qids; every K30 candidate list is a prefix of K100; every K30 score equals its K100 counterpart; every cell's diagonal matches the standard report per query; the two candidate×score diagonals are zero; the A/D reports are exactly the same per query; the four query strata sum to the total; the interaction identity holds; and the provenance buckets sum to the entrant count. All checks pass. The maximum diagonal deviation is **2.22×10⁻¹⁶**, i.e. float64 rounding. Missing BGE scores now raise `ValueError` instead of silently appending zero; all three current datasets have `missing_bge=0`.

#### Controlled first-stage ordering

The candidate×score 2×2 changes the document set as well as the order, so it cannot isolate the effect of first-stage order alone. We therefore fixed the FiQA BM25 top-100 document set per query, kept one pure reranker (BGE or Qwen), and reordered the same 100 documents by `w·z(BM25) + (1−w)·z(mxbai)`, for `w ∈ {1, .75, .5, .25, 0}`. K100 is the same document set and the same reranker scores in every arm; only the K30 subset changes. No fusion weight is used in the final ranking.

| BM25 weight | BGE K30 | BGE K100 | BGE depth gain | Qwen depth gain |
|---:|---:|---:|---:|---:|
| 1.00 | .33316 | .36845 | +.03529 [.02385,.04783] | +.04320 [.03026,.05751] |
| 0.75 | .35771 | .36845 | +.01073 [.00372,.01853] | +.01581 [.00631,.02644] |
| 0.50 | .37302 | .36845 | −.00457 [−.00780,−.00128] | −.00174 [−.00666,+.00375] |
| 0.25 | .37384 | .36845 | −.00539 [−.00803,−.00285] | −.00257 [−.00538,+.00049] |
| 0.00 | .37799 | .36845 | −.00954 [−.01318,−.00614] | −.00433 [−.00723,−.00122] |

The depth gain decreases monotonically as the first stage is made more mxbai-like: from +.0353 at pure BM25 ordering to −.0095 at pure mxbai ordering for BGE over all 648 queries (198 have no positive qrels and contribute zero). On the 450 evaluable queries the same means are +.0508 to −.0137. The first-stage recall@30, now using the complete qrels rather than the candidate-local relevant count, rises from .3807 to .4815 over the full 648-query denominator (.5482 to .6934 over the 450 evaluable queries), and the Spearman correlation between the first stage and BGE rises from .386 to .655 over the same sweep; the deep-vs-shallow BGE win rate falls from .782 to .519 (deep-positive queries only). The cache now stores all available rows in plain JSON with `n_relevant_full` and `recall30` fields; the old gzip summary and the candidate-local recall are superseded. This is the cleanest evidence for the separability account: with the document set and reranker fixed, a K30 subset that is already easy for the dense retriever removes most of the value of expanding to 100. A random-order control gives a much larger gain (+.209), but its K30 candidates are nearly random, so it is a manipulation check, not a quality-matched baseline. The same sweep on SciFact/NFCorpus does not produce a monotone curve (SciFact +.0088→−.0064 with a dip; NFCorpus +.0020→−.0069, positive only at pure BM25), so only the FiQA sweep is used as controlled evidence; the other two are retained as artifacts and are not part of H16.

### 4.7 Reranker-only depth across datasets and settings

The cross 2×2 uses the fused score, so its depth gain is not the same quantity as the pure reranker's K30→K100 gain. We therefore report a nine-test family of reranker-only gains: three datasets by three settings (mxbai+BGE, BM25+BGE, BM25+Qwen). Each cell reranks only the first k candidates with the reranker, uses full qrels, and pairs K100 with K30 on the same queries. All nine are computed from the standard per-query reports, not from the cross cache.

| Dataset | mxbai+BGE | BM25+BGE | BM25+Qwen |
|---|---:|---:|---:|
| SciFact | −.01284 [−.02221,−.00173], Holm .090 | +.00878 [−.00261,+.02166], Holm .277 | **+.01614 [+.00360,+.03146], Holm .045** |
| NFCorpus | **−.01818 [−.02693,−.00985], Holm <.001** | +.00183 [−.00387,+.00780], Holm .569 | +.00621 [−.00044,+.01364], Holm .213 |
| FiQA | **−.01496 [−.02181,−.00801], Holm <.001** | **+.03529 [+.02363,+.04763], Holm <.001** | **+.04346 [+.03039,+.05757], Holm <.001** |

The sign is set by the candidate pool and the reranker, not by the dataset alone: mxbai+BGE is negative on all three, while BM25+BGE and BM25+Qwen are positive on all three, with Qwen larger than BGE in each dataset. The family has nine tests but the query sets are reused across settings; the same 648 FiQA queries, for example, enter three cells. Holm and BH are therefore sensitivity checks against selective reporting, not evidence of nine independent replications. SciFact's mxbai+BGE interval excludes zero but its Holm p is .090; we report it as unresolved after correction. P-values come from 4,000 paired bootstrap resamples of the per-query gain; zero p-values are displayed as <.001. Artifact: `results/analysis/cross_dataset_multiplicity_20261214.json`; script: `scripts/cross_dataset_multiplicity.py`.

### 4.8 SciDocs: a second collection with the same mxbai/BM25 contrast

SciDocs (1,000 test queries, 25,657 documents, qrels/test.tsv) was added after the three BEIR test sets. It is a scientific-document retrieval collection, so it is a distribution shift rather than a new high-quality benchmark: the best absolute nDCG@10 here is only .230. We ran the same two first stages as the BEIR cross-check, with the public BGE-M3 reranker and equal-z fused scores. K30 uses only the first 30 candidates; K100 uses the first 100. No qrels enter retrieval or reranking.

| First stage | Reranker | K30 | K100 | Depth gain (95% CI) | Bootstrap p |
|---|---|---:|---:|---|---:|
| mxbai + BGE | fused equal-z | .229930 | .229831 | −.000099 [−.001725,+.001511] | .903 |
| mxbai | BGE only | .200652 | .186675 | **−.013977 [−.018008,−.009964]** | <.001 |
| BM25 + BGE | fused equal-z | .164559 | .166090 | **+.001531 [+.000054,+.003020]** | .039 |
| BM25 | BGE only | .165068 | .169043 | **+.003974 [+.000406,+.007577]** | .035 |

The pattern is the same as the three BEIR datasets, but with an unusually clear split between absolute level and depth sign. mxbai+BGE has a much higher absolute nDCG (.2299 vs .1646 for BM25+BGE), yet its depth gain is a flat null; BM25+BGE starts lower and gains +.0015. The pure-reranker arms make the point sharper: BGE alone *loses* .0140 with depth on mxbai candidates, while it gains +.0040 on BM25 candidates. A higher-quality first stage does not imply more depth value; here it implies a shallow prefix that already contains most of what the reranker can use.

The bidirectional provenance counts mirror the BEIR asymmetry. Of 500 BM25-deep relevant documents, 97 are promoted into the BGE top 10, and 82 of those 97 (84.5%) were already in the mxbai top 30. In the reverse direction, 777 mxbai-deep relevant documents are available, but only 62 are promoted into the BGE top 10, and only 26 (41.9%) were already in the BM25 top 30. The BM25 depth gain is therefore largely recovering documents that the dense first stage had already found but ordered lower, not documents that only BM25 could reach. This is descriptive; the counts are conditional on the two retrieved pools.

The collection is a directional check, not a replacement for the BEIR test sets. Its qrels are sparse relative to the corpus (many queries have one or two relevant documents), its absolute nDCG is low, and only the BGE reranker was run on the mxbai/BM25 pool; the Qwen-on-SciDocs evidence elsewhere in this report uses the E5 pool, not this one. The result is nevertheless useful because it is the only additional collection where both first stages and the same reranker were run end to end.

### 4.9 ArguAna: a distribution-shift check

ArguAna (BEIR argument retrieval; 1,406 test queries, 8,674 arguments, one relevant document per query) is a further directional check, not a benchmark on which any parameter was fitted. **Self-match correction (2026-12-15):** 1,298 of 1,406 query IDs also occur in the corpus; the original candidate builder left the query's own argument in the lists. We now take every retriever's top 101, remove the document whose ID equals the qid, and truncate to top 100 before any fusion or reranking. All removed self-matches were non-relevant; BGE reuse matched old (qid, doc) scores, and only 1,298 newly exposed pairs were scored. nDCG@10 uses the complete official qrels. Only BGE on the mxbai pool was run; there is no Qwen run and no 2×2 for this collection.

| K | RRF K (select globally) | Sequential K |
|---:|---:|---:|
| 10 | .635718 | .699732 |
| 15 | .668344 | .701066 |
| 20 | .672477 | .698806 |
| 25 | **.680489** | **.695157** |
| 30 | .683243 | .696030 |
| 40 | .682951 | .690784 |
| 50 | .683664 | .688947 |
| 100 | .685199 | .685199 |

The corrected frozen standard three-way RRF selector is below sequential K25 by −.014668 [−.020896,−.008675] (p=.0002), below K100+E5 (.685199) by −.004709 [−.010186,+.000429] (p=.0844; unresolved), and below both K100 support baselines: support20 (.689721) by −.009231 [−.011988,−.003855] and support10 (.690822) by −.010332 [−.013016,−.004967]. It is unresolved against plain K100 equal-z (.683405). The average RRF top-25 contains 19.37 documents from the mxbai top-30 and 5.63 from the tail. K100 RRF without any reranker is .515950; the comparison to reranked K25 is therefore not a depth baseline. Support20/support10 do beat K100+E5 here (+.006162 [+.002600,+.007067] for support20; +.005463 [+.002420,+.007168] for support10), so support non-transfer is a primary-cell finding, not a universal rule. Corrected stage timings were BM25 257.6 s, mxbai 131.0 s, E5 98.0 s, and BGE 24.3 s for the 1,298 newly exposed pairs (old BGE scores reused for unchanged pairs); the earlier 140,600-pair timing run is not the current candidate protocol.

ArguAna reinforces the negative transfer of the frozen K25 selector: it is significantly below sequential K25 and below both support baselines on another external collection, while the comparison with K100+E5 is unresolved. Because only BGE on the mxbai pool and no Qwen comparison are available, and the absolute level (.68) is not comparable to the sparse-label SciDocs task, we treat this as a distribution-shift check rather than a replication.

### 4.12 Second dense retriever: E5-large-v2

The primary external pipeline uses one dense retriever (mxbai). To test whether the depth result is a single-encoder artifact, we replaced the dense first stage with E5-large-v2, kept the public BGE-M3 reranker and the official linear-gain nDCG@10, and reran SciFact, NFCorpus, FiQA, and SciDocs over full qrels. E5 retrieves its own top-100; K30 reranks only the first 30 candidates. No qrels enter retrieval or scoring.

| Dataset | E5+BGE K30 | E5+BGE K100 | Depth gain | E5-alone | E5 recall@30/100 | E5 oracle@30/100 |
|---|---:|---:|---|---:|---|---|
| SciFact (300) | .732216 | .733301 | +.001086 [−.012473,+.016607] | .722260 | .9103/.9627 | .9112/.9629 |
| NFCorpus (323) | .358499 | .342657 | **−.015842 [−.024388,−.007608]** | .372481 | .2538/.3377 | .5602/.6612 |
| SciDocs (1,000) | .186305 | .179445 | **−.006861 [−.010721,−.002962]** | .204830 | .3184/.4491 | .4109/.5476 |
| FiQA (648) | .445061 | .449867 | +.004807 [−.006188,+.015497] | .411437 | .5969/.7452 | .6438/.7831 |

E5 is weaker in absolute nDCG than mxbai+BGE on every reported collection (SciFact .7333 vs .7733; NFCorpus .3427 vs .3976; SciDocs .1794; FiQA .4499 vs .4866). The corrected result is **not** a replication of a positive depth effect: NFCorpus and SciDocs are significantly negative, SciFact and FiQA are unresolved. The earlier claim that E5 gives positive depth on NFCorpus, SciDocs, and FiQA was an artifact of the K30 bug and is withdrawn. This does not make E5 evidence for the opposite universal claim either; it shows that the sign is retriever-specific and that a second encoder can remove the apparent benefit.

Equal-z fusion of E5 and BGE (the same `Z(E5)+Z(BGE)` form used elsewhere) gives:

| Dataset | Fusion K30 | Fusion K100 | Depth gain |
|---|---:|---:|---:|
| SciFact | .748600 | .746745 | −.001856 [−.009045,+.005291] |
| NFCorpus | .384823 | .383681 | −.001142 [−.004654,+.002385] |
| FiQA | .458368 | .470006 | **+.011638 [+.006981,+.016201]** |
| SciDocs | .209113 | .210093 | +.000980 [−.000440,+.002440] |

Only FiQA has a resolved positive E5 fusion gain. The E5 source also shows the provenance pattern: FiQA has 255 deep relevant documents (E5 ranks 31–100); pure BGE promotes 102 into its top-10, of which 86 were already in the mxbai top-30; the equal-z fusion promotes 35, of which 32 were already in mxbai top-30. BM25 contributes 43 BGE entrants, 41 already in mxbai top-30. The extra deep relevant documents are therefore mostly documents the dense retriever already had in its shallow pool, not new reachable evidence.

The same E5 pools were scored with Qwen3-Reranker-0.6B. On NFCorpus, Qwen turns the negative BGE depth gain into a resolved positive one: Qwen A .392260, D .397611, total **+.005351 [+.000748,+.010446]**; BGE on the same pool is −.001142. Qwen also beats BGE at both depths there (Qwen−BGE total +.006493 [+.002486,+.010715]). On SciFact the Qwen total is +.001312 [−.005176,+.008015], unresolved, and the Qwen−BGE total is +.003168 [−.006183,+.012876]. On FiQA, Qwen A .448384, D .458334, total +.009950 [+.004898,+.015129], resolved but smaller than the BGE gain on the same pool (+.011638); Qwen−BGE total is −.001688 [−.007276,+.004020], unresolved.

| Dataset | Qwen K30 | Qwen K100 | Qwen depth gain | Qwen−BGE total |
|---|---:|---:|---|---:|
| SciFact | .743989 | .745302 | +.001312 [−.005176,+.008015] | +.003168 [−.006183,+.012876] |
| NFCorpus | .392260 | .397611 | **+.005351 [+.000748,+.010446]** | **+.006493 [+.002486,+.010715]** |
| FiQA | .448384 | .458334 | **+.009950 [+.004898,+.015129]** | −.001688 [−.007276,+.004020] |
| SciDocs | .217571 | .219909 | **+.002338 [+.000415,+.004372]** | +.001358 [−.000719,+.003493] |

On SciDocs, Qwen A .217571, D .219909, total +.002338 [+.000415,+.004372], resolved; Qwen−BGE total is +.001358 [−.000719,+.003493], unresolved. The earlier +.001994 value was a subtraction error and is corrected here. Thus the E5 pool does not have a single reranker-independent sign: BGE is negative on NFCorpus while Qwen is positive; on FiQA both are positive but BGE is larger; on SciDocs BGE is unresolved and Qwen positive, but Qwen is not significantly better than BGE. This is a reranker-by-pool interaction, not evidence that either reranker is uniformly better.

The E5 run is a single second encoder, not a sweep; SciDocs is a new task (scientific document retrieval) and its low absolute level makes it a directional check, not a second high-quality benchmark. SciDocs mxbai/BM25 is reported in §4.8; ArguAna is now a separate mxbai+BGE distribution-shift check in §4.9 and has no Qwen run.

### 4.13 Constructed competitor-source mixes

The controlled sweep changes the ordering of a fixed BM25 pool. A complementary construction changes the *source composition* of the K30 prefix while holding K100 fixed. For each query, K100 is a fixed round-robin union of the BM25 top-100 and the mxbai top-100 (first 100 unique documents). K30 is then built from `n_bm25` documents from the BM25 ranking and `30-n_bm25` from the mxbai ranking, with duplicate slots filled from the two rankings. The BGE scores and full qrels are held fixed; only the source of the shallow documents changes. The ratios are `30+0` (all BM25), `28+2`, `20+10`, `10+20`, `2+28`, and `0+30` (all mxbai).

| Dataset | 30+0 | 28+2 | 20+10 | 10+20 | 2+28 | 0+30 |
|---|---:|---:|---:|---:|---:|---:|
| FiQA (648) | +.0991 | +.0339 | +.0022 | −.0168 | −.0193 | −.0256 |
| NFCorpus (323) | +.0234 | +.0054 | −.0122 | −.0142 | −.0164 | −.0147 |
| SciFact (300) | +.0268 | +.0060 | −.0074 | −.0123 | −.0160 | −.0092 |

FiQA and NFCorpus fall monotonically as the K30 prefix is made more mxbai-like; SciFact is non-monotone at the all-mxbai endpoint. On FiQA, using full qrels, the mean K30 nDCG rises from .3332 to .4578 while K100 is fixed at .4322, so the depth gain reverses sign. The mean BGE relevant-vs-nonrelevant win rate within K30 falls from .937 to .843 on FiQA and from .815 to .718 on NFCorpus. This is the constructed analogue of the controlled ordering result: the same total candidate pool is not enough; if the shallow prefix already contains the documents the reranker would promote, increasing K adds little. The construction is a manipulation, not a deployable retriever, and K100 is a mixed union rather than either standard report's pool. Artifacts: `results/analysis/constructed_competition_fiqa_fullqrels_20261214.json` (FiQA full-qrels correction) and `results/analysis/constructed_competition_{nfcorpus,scifact}_20261214.json` (caches already match full qrels).

### 4.14 Statistical design, independence, and context length

The nine-cell reranker-only family reuses the same benchmark queries across three settings. There are 2,271 unique test queries but 3,813 query-setting cells, and the same query also contributes to several cross 2×2 cells. The paired bootstrap intervals treat queries as exchangeable within a cell and resample the observed per-query gains; they do not model dependence across the nine cells, and the Holm/BH adjustments are family-wise sensitivity checks rather than a claim of nine independent replications. The controlled and constructed experiments add within-query manipulations, not new independent query samples. A genuinely independent paired design would draw fresh queries from the target distribution, pre-register one setting per query, and replicate the whole pipeline; that is not what these public-benchmark analyses provide.

The E5 and BGE comparisons are also not context-length matched. BGE-M3 in the primary pipeline is scored with 512-token pairs, whereas the Qwen3-Reranker-0.6B runs use one 1,024-token pair per document with batch 2. Long documents are truncated at these limits, and neither limit was swept. The reranker comparisons therefore answer a question about this fixed scoring protocol, not about the rerankers' behavior with unbounded context. Token counts and wall times are protocol-specific and should not be extrapolated to other truncation budgets.

### 4.15 Fixed-budget candidate selection, decomposition, and exact oracle

The review's larger correction is to drop the restriction that the mxbai top-30 must be kept and to select globally from an open candidate pool. We now define **standard truncated three-way RRF** over the mxbai top-100 pool:
\[
S_{\mathrm{RRF}}(d)=\sum_{r\in\{\mathrm{mxbai},E5,\mathrm{BM25}\}}\frac{1[d\in L_r]}{60+\operatorname{rank}_r(d)},
\]
where each \(L_r\) is truncated at 100 and a missing rank contributes zero. The previous implementation used only E5 and BM25 and fell back to rank 1000 for missing documents; that legacy definition is retained only as a labelled comparison. Unless stated otherwise, all selection, decomposition, and oracle numbers below use the standard RRF definition and select globally from the union pool.

With a fixed budget of 25 or 40 reranked documents, standard RRF is applied globally; the selected documents are reranked and fused with the reranker using the same equal-z-plus-support score as before. Table 4.15a compares K25 RRF with sequential K25 (next 25 mxbai documents), K40 RRF, K100 equal-z, and the stronger same-information K100+E5 baseline. The last column is the paired RRF K25 minus K100+E5 difference.

| Dataset | Reranker | Sequential K25 | RRF K25 | RRF K40 | K100 equal-z | K100+E5 | RRF K25−K100−E5 (95% CI) |
|---|---|---:|---:|---:|---:|---:|---|
| FiQA | BGE | .487961 | **.497397** | .494334 | .486642 | .492442 | +.004955 [−.000022,+.009890] |
| FiQA | Qwen | .483777 | **.495120** | .491927 | .477909 | .490160 | +.004961 [+.000505,+.009361] |
| NFCorpus | BGE | .399424 | **.401021** | .400731 | .397591 | .401257 | −.000235 [−.005420,+.005365] |
| NFCorpus | Qwen | .404356 | **.409225** | .408471 | .405942 | .406578 | +.002647 [−.001702,+.007826] |
| SciFact | BGE | .774764 | **.775105** | .776482 | .773250 | .776663 | −.001558 [−.004983,+.000944] |
| SciFact | Qwen | .775823 | **.777077** | .776629 | .773937 | .776900 | +.000177 [−.008960,+.007687] |
| SciDocs | BGE | .229628 | .227742 | .228520 | .229831 | .230458 | −.002716 [−.004922,−.000525] |

Against sequential selection at the same budget, RRF gains +.009436 [+.003390,+.015461] (FiQA BGE) and +.011344 [+.005645,+.017017] (FiQA Qwen); NFCorpus +.001598 (BGE) and +.004870 (Qwen), SciFact +.000340 (BGE) and +.001254 (Qwen), all four with intervals spanning zero. Against the stronger K100+E5 baseline, only FiQA Qwen resolves. Thus open-pool selection is promising on FiQA, but the six-cell result is not uniformly better than the previous fixed-head K40 prototype.

On SciDocs (1,000 queries, BGE only), the same frozen selector does not reproduce the FiQA result. Sequential K25 is .229628, RRF K25 is .227742, RRF K40 is .228520, K100 equal-z is .229831, and K100+E5 is .230458. The paired RRF K25−K100+E5 difference is **−.002716 [−.004922,−.000525]** (p=.0142), so the frozen budget is significantly below the stronger baseline; it is also unresolved against K100 (−.002089 [−.004657,+.000460]) and sequential K25 (−.001886 [−.004635,+.000869]). It exceeds only K100+BM25-support20 (.226881) by +.000861 [−.001541,+.003334]. The selector chooses a mean of 18.062 head (initial rank ≤30) and 6.938 tail documents, versus 16.938/8.062 for FiQA. The full SciDocs budget curve is not flat: RRF rises .211224→.220705→.223466→.227742→.228392→.228520→.228920→.230458 at K=10,15,20,25,30,40,50,100, while sequential K10–K50 stays between .229556 and .232008 (K100 = .230458). The frozen global selector is therefore below sequential at every intermediate budget, not only at K25. SciDocs' low absolute nDCG (~.23) makes this a distribution-shift check rather than a high-quality benchmark, but it is a direct negative result for a universal K25 claim.

We also tested whether adding BM25 support terms to the K100 fusion baseline closes the gap. The support20 score is equal-z(mxbai+BGE)+20/(19+r_E5)+20/(19+r_BM25); support10 uses 10/(19+r) for each. Table 4.15c shows that neither stronger three-way support baseline beats K100+E5 on any of the seven dataset/reranker cells: the only resolved comparison is SciDocs, where support20 is significantly worse (−.003577 [−.005813,−.001352]); support10 is also worse there (−.002286 [−.004039,−.000603]). K25 versus support20 is unresolved in every cell. BM25 support therefore adds information but does not establish a stronger K100 baseline; the K25 comparison should be read as against K100+E5, not as a claim against either support variant.

| Dataset | Reranker | K100 equal-z | K100+E5 | support20 (E5+BM25) | support10 (E5+BM25) | support20−E5 (95% CI) | K25−support20 |
|---|---|---:|---:|---:|---:|---|---|
| FiQA | BGE | .486642 | .492442 | .493624 | .490161 | +.001182 [−.004202,+.006601] | +.003773 [−.002917,+.010315] |
| FiQA | Qwen | .477909 | .490160 | .493418 | .488477 | +.003259 [−.002306,+.009058] | +.001702 [−.004302,+.007535] |
| NFCorpus | BGE | .397591 | .401257 | .401492 | .399660 | +.000235 [−.003641,+.004302] | −.000470 [−.005755,+.005033] |
| NFCorpus | Qwen | .405942 | .406578 | .407542 | .406883 | +.000963 [−.002031,+.003991] | +.001684 [−.003263,+.007171] |
| SciFact | BGE | .773250 | .776663 | .774867 | .775077 | −.001796 [−.004512,+.000360] | +.000238 [−.003667,+.003820] |
| SciFact | Qwen | .773937 | .776900 | .771366 | .775944 | −.005534 [−.013073,+.002043] | +.005711 [−.005680,+.016055] |
| SciDocs | BGE | .229831 | .230458 | .226881 | .228172 | −.003577 [−.005813,−.001352] | +.000861 [−.001541,+.003334] |

The new 2×2 decomposition separates candidate-set change (\(C_0\to C_1\)) from standardization-statistics change (\(P_0\to P_1\)): \(\text{candidate}=\tfrac12[(M_{10}-M_{00})+(M_{11}-M_{01})]\), \(\text{scale}=\tfrac12[(M_{01}-M_{00})+(M_{11}-M_{10})]\), and candidate + scale = total exactly. Table 4.15b reports both standard RRF and legacy RRF on the same FiQA/NFCorpus/SciFact caches.

| Dataset | Reranker | Definition | Candidate (95% CI) | Scale (95% CI) | Total |
|---|---|---|---:|---:|---:|
| FiQA | BGE | standard | +.001045 [−.000029,+.002728] | +.002586 [−.000402,+.005681] | +.003632 |
| FiQA | BGE | legacy | +.001096 [+.000017,+.002774] | +.002903 [−.000379,+.006249] | +.003999 |
| FiQA | Qwen | standard | +.001539 [+.000230,+.003257] | +.000684 [−.001552,+.002810] | +.002223 |
| FiQA | Qwen | legacy | +.001530 [+.000211,+.003252] | +.001661 [−.000814,+.004192] | +.003192 |
| NFCorpus | BGE | standard | +.000322 [−.000907,+.001581] | −.000087 [−.001855,+.001760] | +.000235 |
| NFCorpus | BGE | legacy | +.000506 [−.000737,+.001851] | −.000530 [−.002538,+.001461] | −.000023 |
| NFCorpus | Qwen | standard | +.000966 [−.000510,+.002715] | +.000534 [−.001073,+.002228] | +.001500 |
| NFCorpus | Qwen | legacy | +.001250 [−.000275,+.003072] | −.000684 [−.004259,+.001962] | +.000566 |
| SciFact | BGE | standard | +.001314 [−.000144,+.004088] | +.000353 [−.001415,+.002853] | +.001667 |
| SciFact | BGE | legacy | +.001314 [−.000144,+.004088] | −.000153 [−.002190,+.002393] | +.001162 |
| SciFact | Qwen | standard | +.001096 [−.001801,+.005044] | +.000138 [−.003116,+.003648] | +.001233 |
| SciFact | Qwen | legacy | +.001096 [−.001801,+.005044] | +.000067 [−.003164,+.003527] | +.001162 |

The candidate component is resolved only for FiQA Qwen (and for the legacy FiQA BGE/Qwen variants); the scale component is never resolved, and no other dataset has a resolved total. This is why the earlier claim that E5 selection alone has a stable effect is too strong: the decomposition attributes most of FiQA's standard gain to standardization, with only a small candidate contribution.

To replace the old greedy tail oracle with a true upper bound, we fixed the mxbai top-30 head and the standardization statistics on that head, then solved exactly for the ten of 70 tail documents that maximize final nDCG@10 under the frozen score. A dynamic program tracks how many of the selected documents are tail documents while scanning the full 100 documents in final-score order; this is exact, not a greedy search, and the head itself is always selected.

| Dataset | Reranker | Fixed-scale RRF | Exact oracle | Headroom | Queries with positive headroom |
|---|---|---:|---:|---:|---:|
| FiQA | BGE | .489522 | .490120 | +.000598 | 5 |
| FiQA | Qwen | .487119 | .488369 | +.001249 | 9 |
| NFCorpus | BGE | .401300 | .404093 | +.002793 | 18 |
| NFCorpus | Qwen | .405530 | .408950 | +.003420 | 18 |
| SciFact | BGE | .777023 | .779038 | +.002015 | 3 |
| SciFact | Qwen | .774613 | .778950 | +.004337 | 2 |

The exact headroom is much smaller than the label-oracle differences reported earlier. It is concentrated in a handful of queries (5/648 and 9/648 on FiQA; 3/300 and 2/300 on SciFact), so a selector can only help where a relevant tail document exists and the chosen replacement changes the top-10. The **Greedy Oracle** in the earlier strategy table is retained only as a greedy label heuristic: it is not a bound and is not used for the new headroom claim. The new exact oracle is the correct bound for the fixed-head, frozen-scale protocol.

A cross-query permutation test checks whether the effect comes from pairing query-specific selection decisions with the right query. For 10,000 draws, we replace a query's selected set by another query's set and average the resulting nDCG@10. The standard definition yields FiQA BGE +.001565 (one-sided permutation p=.0295), FiQA Qwen +.000610 (p=.186), NFCorpus BGE +.001595 (p=.0393), NFCorpus Qwen +.003432 (p=.0003), SciFact BGE +.000009 (p=.364), and SciFact Qwen −.001458 (p=.851). With the legacy definition the FiQA gains are larger (+.001898, p=.0115; +.001276, p=.0225), while SciFact remains unresolved. The pairing signal is therefore concentrated on FiQA and NFCorpus and disappears on SciFact; selection effects should not be generalized across datasets.

We also strengthened the competition control so the comparison does not depend on the order of tail construction. The four variants are: original (mxbai tail chosen first), independent, symmetric intersection (both tails drawn from the same non-relevant pool), and swapped order. The table reports mxbai-tail minus BM25-tail nDCG@10 for the same 538/268/284 head-entering queries:

| Dataset | Reranker | Original | Independent | Symmetric intersection | Swapped order |
|---|---|---:|---:|---:|---:|
| FiQA | BGE | −.020855 | −.016241 | −.020855 | −.012605 |
| FiQA | Qwen | −.016245 | −.018301 | −.023717 | −.012846 |
| NFCorpus | BGE | −.025626 | −.020027 | −.025626 | −.015714 |
| NFCorpus | Qwen | −.010649 | −.014410 | −.016138 | −.012486 |
| SciFact | BGE | −.005087 | −.003942 | −.005087 | +.000029 |
| SciFact | Qwen | −.006536 | −.006243 | −.007644 | −.005905 |

All 24 variants are negative except the SciFact BGE swapped-order point estimate (+.00003, interval spanning zero). Five of six original FiQA/NFC intervals excluded zero; the SciFact BGE original interval slightly crossed zero. The sign and order-of-magnitude are robust to independent versus shared non-relevant pools, which rules out the simplest construction-order artifact, although the magnitude is protocol-dependent.

Finally, we compared the standard three-way RRF selector with a first-pass learned selector. The learned model fixes the mxbai top-30 and uses only first-stage features (mxbai rank/score statistics, E5 rank, BM25 rank, RRF score, rank gaps, and presence flags) to choose 10 of the 70 tail documents; a LightGBM LambdaRank model is trained on the other two datasets' full qrels and tested on the held-out dataset. It is a relevance predictor, not yet a marginal-utility learner. With E5 fusion at K40 it does not beat standard RRF: FiQA BGE .492320 vs .494334 (difference −.002014 [−.006059,+.002170]), FiQA Qwen .486684 vs .491927 (−.005243 [−.009172,−.001397]); NFCorpus BGE .396385 vs .395387 (+.000998 [−.002280,+.004253]), NFCorpus Qwen .405534 vs .408471 (−.002937 [−.006299,−.000197]); SciFact BGE .771894 vs .773424 (−.001529 [−.006708,+.003047]), SciFact Qwen .776046 vs .776629 (−.000583 [−.003076,+.001274]). The learned baseline is therefore useful as a negative control: a flexible supervised selector trained on two datasets transfers worse than simple RRF, and its only significant comparisons are negative. A marginal-utility objective and a held-out collection remain necessary before claiming a learned method.

To address that objective directly, we also trained a LightGBM binary classifier on the same first-stage features. Each mxbai 31–100 tail candidate is labelled 1 when adding it alone to the mxbai top-30 increases E5-fused nDCG@10 (BGE fusion), and 0 otherwise; the label therefore concerns the marginal value of a candidate rather than its own relevance grade. Models are trained on the other two collections and tested on the held-out collection. With E5 fusion at K40, FiQA scores .489313 versus .491927 for standard RRF (difference −.002614 [−.005613,+.000446]); NFCorpus scores .402784 versus .408471 (−.005687 [−.010193,−.001830]); SciFact scores .777688 versus .776629 (+.001059 [−.004729,+.006835]). No cell beats RRF, and the only resolved cell is negative. The pilot uses first-stage features only, so the same selected set is evaluated under both BGE and Qwen; its ordering also remains below RRF in FiQA/NFCorpus. These are single-candidate labels, not the value of the selected set: a set-level marginal-utility learner may still help, but the direct label variant does not survive the review test.

Cost accounting is partly available offline. From the measured K100 Qwen cross-encoder runs, proportional K25/K40 estimates (no new GPU run) are: FiQA 16,200/25,920 pairs and 526.7/842.7 s vs 64,800 pairs and 2,106.8 s at K100; NFCorpus 8,075/12,920 pairs and 310.3/496.5 s vs 32,300 and 1,241.2 s; SciFact 7,500/12,000 pairs and 269.1/430.5 s vs 30,000 and 1,076.3 s. The measured local CPU latency of the standard three-way RRF selection on a synthetic 100-document pool is about .10–.12 ms per query (median; 2,000 repeats). These are replay estimates only: encoder indexing, second-retriever serving, disk/network I/O, GPU scheduling, and memory (peak 2,557 MiB at K100) are not included, so they do not substitute for an end-to-end deployment benchmark.

SciDocs and ArguAna are executed end to end through the frozen K25 selector (the full mxbai/BM25 rows were retained on the analysis server, and the summary/rows were copied back); their negative results are reported above. ArguAna uses only mxbai+BGE (no Qwen or support variants of its own), so it is a distribution-shift check.

TREC-COVID (50 queries, 171,332 documents, 24,673 graded positive qrels; BM25 top-100 union 4,370 documents) and Touché-2020 (49 queries, 382,545 documents, 932 positive qrels; BM25 top-100 union 4,845 documents) were run as **restricted BM25-pool probes**: the BM25 top-100 lists define the candidate union, and mxbai, E5, BGE, and Qwen score only that union. This is not the open-corpus mxbai top-100 protocol, so these numbers are protocol checks rather than replications. On TREC-COVID the frozen RRF K25 (BGE .805584, Qwen .801463) is unresolved against K100+E5 (.804287/.799794; difference +.001297 [−.006223,+.008908] BGE and +.001669 [−.008473,+.012137] Qwen); Qwen K25 beats sequential K25 (+.007231 [+.000417,+.014399], p=.0368), while BGE K25−sequential is +.004785 [−.002245,+.012089]. On Touché-2020 BGE K25 (.328847) is unresolved against K100+E5 (.325648; +.003199 [−.007382,+.014180]); Qwen K25 (.318175) is above K100+E5 (+.017221 [+.003012,+.032228], p=.0134) and K100 (+.022168 [+.000963,+.041157]), but both rerankers are far below the K100 support20/support10 baselines (BGE .370788/.352660; Qwen .363322/.342426) and below RRF-only (.396149; K25−RRF-only −.067303 BGE and −.077974 Qwen, both intervals exclude zero). On this pool the reranker-fused ranking is worse than rank fusion alone, so the restricted probe does not support a universal K25 gain. The frozen selector uses no qrels; the probes have the same no-label rule as the other selection runs.

Artifacts: `results/analysis/global_candidate_selection_{fiqa,nfcorpus,scifact}_20261214.json`, `scidocs_global_selection_20261214.json`, `scidocs_global_selection_rows_20261214.json.gz`, `arguana_global_selection_20261215.json`, `arguana_global_selection_rows_20261215.json.gz`, `three_way_k100_{fiqa,nfcorpus,scifact}_20261214.json`, `selection_scale_decomposition_{fiqa,nfcorpus,scifact}_20261214.json`, `fixed_scale_exact_oracle_{fiqa,nfcorpus,scifact}_20261214.json`, `selection_permutation_{fiqa,nfcorpus,scifact}_20261214.json`, `symmetric_tail_competition_{fiqa,nfcorpus,scifact}_20261214.json`, `learned_tail_selector_20261214.json`, `marginal_utility_pilot_20261214.json`, `k25_cost_estimate_20261214.json`, `expansion_oracle_{fiqa,nfcorpus,scifact}_20261214.json`; scripts `arguana_candidates.py`, `selection_common.py`, `global_candidate_selection.py`, `scidocs_global_selection.py`, `analyze_scidocs_global_selection.py`, `three_way_k100_baseline.py`, `selection_scale_decomposition.py`, `fixed_scale_exact_oracle.py`, `selection_permutation_test.py`, `symmetric_tail_competition.py`, `learned_tail_selector.py`, `marginal_utility_pilot.py`, `k25_cost_estimate.py`, `expansion_oracle.py`, `test_selection_consistency.py`.

### 4.16 Calibration, set-level learning, dynamic budget, and direct triage

The candidate set is fixed to the frozen global RRF K25 (or K40 where stated), so these experiments change only calibration, selection, or reranking work, not which candidates entered the budget. `selection_calibration.py` compares six calibration methods on the same K25 candidate set: `pool_z` (mean/std of the selected pool, the reference), `head_z` (mean/std fixed from mxbai ranks 1–30), `dense100` (dense statistics from the full mxbai top-100, reranker statistics on the pool), `robust_z` (median and 1.4826×MAD on the pool), `rank_fusion` (within-pool reciprocal-rank fusion of dense, reranker, and E5 rank), and `learned` (logistic regression on z-dense, z-reranker, and E5 support, trained leave-one-dataset-out on the primary collections). Table 4.16a shows K25 nDCG@10; each comparison is method minus `pool_z` (paired query bootstrap, 10,000 draws). The 2026-12-15 rerun adds actual reranking cost: Head Z must score the union of mxbai top-30 and the selected set, averaging 38.0617 documents on FiQA at K25; Pool Z/RRF and the other methods score K=25. BGE/Qwen pair audits pass with 648/323/300 queries and zero identical score rows.

| Dataset | Reranker | Pool Z | Head Z | Dense100 | Robust Z | Rank fusion | Learned |
|---|---|---:|---:|---:|---:|---:|---:|
| FiQA | BGE | .497397 | .492793 | .495445 | .494295 | .476870 | .493082 |
| FiQA | Qwen | .495120 | .491948 | .493923 | .495988 | .480233 | .490572 |
| NFCorpus | BGE | .401021 | .403528 | .402180 | .398984 | .401347 | .401530 |
| NFCorpus | Qwen | .409225 | .406416 | .409109 | .406443 | .409790 | .411470 |
| SciFact | BGE | .775105 | .774896 | .775016 | .774954 | .764079 | .769955 |
| SciFact | Qwen | .777077 | .773879 | .773652 | .774282 | .766825 | .768165 |

No calibration variant consistently beats Pool Z. Resolved differences are all negative: FiQA BGE Head Z −.004604 [−.009190,−.000153] and Rank Fusion −.020527 [−.031927,−.010301]; SciFact Qwen Head Z −.003198 [−.007403,−.000119], Dense100 −.003425 [−.007589,−.000300], and Learned −.008913 [−.017494,−.000273]. NFCorpus Qwen Learned is +.002244 [−.000582,+.005227], the only positive point estimate of note, and is unresolved. Pool Z is therefore the conservative default; calibration is not a source of a general gain, and Head Z is additionally not cheaper (it reranks more documents).

**Set-level learner (corrected).** `learned_set_selector.py` trains a LightGBM LambdaRank selector on first-stage features only (never the reranker score), using leave-one-dataset-out cross-validation and the 25-document global RRF set. The 2026-12-15 correction fixes the sign of the inside-set exchange label (`inside = -mean_j Δ(i,j)`, `outside = mean_i Δ(i,j)`) and evaluates the full 25×75 grid (1,875 exchanges per query per reranker; 2,383,125 total pairs), using fixed top-100 normalization statistics. BGE and Qwen utility labels are built and modelled separately. Table 4.16b reports the learned selector minus RRF K25. Relevance labels lose significantly on FiQA (BGE −.007408 [−.012695,−.002194], Qwen −.005778 [−.011156,−.000798]); NFCorpus/SciFact point estimates are positive for relevance but unresolved (NFCorpus +.000636/−.000977; SciFact +.001852/+.001462). Corrected utility labels are no longer catastrophically negative, but they are still below RRF on the learned selector: absolute nDCG is FiQA .496195/.484401, NFCorpus .398523/.405974, SciFact .764209/.776281, all lower than the corresponding RRF K25. The old 25×12 exchange table and its −.149579/−.576138 values were produced by an incorrect sign and incomplete labels and are withdrawn. No learned selector is claimed.

| Method | FiQA BGE | FiQA Qwen | NFC BGE | NFC Qwen | SciFact BGE | SciFact Qwen |
|---|---:|---:|---:|---:|---:|---:|
| Relevance Δ vs RRF K25 | −.007408 | −.005778 | +.000636 | −.000977 | +.001852 | +.001462 |
| Utility nDCG (RRF K25 .497397/.495120, .401021/.409225, .775105/.777077) | .496195 | .484401 | .398523 | .405974 | .764209 | .776281 |

**Marginal-utility pilot (corrected).** `marginal_utility_pilot.py` now audits the BGE and Qwen report pair (no identical rows; distinct score hashes) before replay. The corrected nDCG@10 values are: FiQA RRF K25 .494334 (BGE) / .491927 (Qwen), utility pilot .491118/.489343; NFCorpus .400731/.408471 vs .399836/.403235; SciFact .776482/.776629 vs .776087/.776871. The earlier artifact in which every BGE=Qwen row was identical is invalid.

`dynamic_budget.py` uses the same first-stage features to regress nDCG at K=25/40/100, then chooses the budget maximizing predicted nDCG minus λ(K−25)/75; training is leave-one-dataset-out. With λ=.005 the mean chosen budget remains 49–56 documents (FiQA BGE 52.8, NFC BGE 50.5, SciFact Qwen 55.7), so the policy does not deliver the intended low-budget regime. Its nDCG is also below fixed K25 in four of six cells (FiQA BGE .495270 vs .497397; FiQA Qwen .493847 vs .495120; NFC BGE .398690 vs .401021; NFC Qwen .406936 vs .409225); SciFact BGE (.775678 vs .775105) and SciFact Qwen (.777939 vs .777077) are slightly above. A label-aware oracle uses a mean budget of 26.3–32.1 and reaches .410172–.506450, confirming that budget adaptation has potential but the learned predictor is not accurate enough.

**Leak-free direct triage.** `direct_triage.py` was rewritten so the policy never sees the true reranker score of a document it skips or drops: retain_high replaces the top-r predicted documents' reranker z with predictions and z-scores retained and reranked documents separately; filter_bottom removes r documents and re-standardizes only the remaining reranked scores. At r=0 every cell exactly equals the full RRF K25 baseline. The accompanying `test_unscored_invariance.py` passes 18 checks, including NaN/random sentinels for unscored documents. With r=10 (15 reranked documents) FiQA BGE/Qwen retain falls to .481437/.487118, NFCorpus to .390237/.392742, and SciFact to .760926/.764448; r=20 (5 reranked) gives .482593/.486035, .398525/.403658, and .763777/.768332. All retain/filter variants remain below the corresponding full RRF K25; there is no quality-neutral triage point. The old 2026-12-14 direct-triage table is superseded because it used true within-pool z-scores for skipped documents.

Real component timing is measured by `end_to_end_benchmark.py` on SciFact (5,183 documents, 20 queries, shared GPU); results are reported in §4.17. The earlier Qwen K100 replay estimates (FiQA/NFCorpus/SciFact) estimated proportional K25/K40 cost but did not include encoder/index or I/O, so they remain an estimation aid rather than a system benchmark and are superseded for cost reporting by §4.17.

A descriptive query-strata analysis (`budget_query_strata.py`) asks which queries can stay at K25 without losing against K100+E5. On FiQA, K25 is at least tied with K100+E5 on 92.4% (BGE) and 93.8% (Qwen) of queries, but the median difference is zero and K25 is strictly better on only 16.5%/16.4%. Larger relevant sets are where K25 gains most (FiQA 4+ relevant mean +.009569 BGE, +.005942 Qwen), while single-relevant queries rely mostly on ties. On NFCorpus and SciFact, K25 is still at least tied on 80.8–97.5% of strata, but mean differences are near zero or negative (for example SciFact Qwen 2–3 relevant −.0093, 4+ −.0148). Thus a low-budget default is defensible as a tie-heavy choice, not as a query-level predictor of when deep reranking will help; a deployable dynamic policy needs better features than these coarse labels.

Artifacts for this subsection (2026-12-15 corrected where applicable): `results/analysis/selection_calibration_20261215.json`, `dynamic_budget_20261214.json`, `direct_triage_20261215.json`, `learned_set_selector_20261215.json`, `marginal_utility_pilot_20261215.json`, `budget_query_strata_20261214.json`; scripts `selection_calibration.py`, `dynamic_budget.py`, `direct_triage.py`, `learned_set_selector.py`, `marginal_utility_pilot.py`, `budget_query_strata.py`, `test_unscored_invariance.py`.

### 4.17 Real component timing on SciFact

`end_to_end_benchmark.py` measures the actual query path rather than replaying stored candidate scores. The benchmark uses SciFact's 5,183-document corpus and 20 queries on one shared RTX 3090 (CUDA 1, BGE batch 2, Qwen batch 2, one window: BGE 512 tokens, Qwen 1,024 tokens). The corpus and query counts are deliberately small, so the absolute numbers are a component record, not a deployment SLA; the GPU was shared and the dense encoder/reranker processes were not served concurrently. Each per-query row below is mean / p50 / p95 in milliseconds.

| Component | Mean / p50 / p95 (ms) | Other measured values |
|---|---:|---|
| BM25 query | 16.1 / 13.6 / 31.0 | index build 1.180 s |
| mxbai corpus encoding | — | 68.47 s for 5,183 docs |
| mxbai query encode | 43.8 / 41.0 / 79.9 | peak 746.1 MiB |
| mxbai retrieval | 24.6 / 23.6 / 40.2 | |
| E5 corpus encoding | — | 68.64 s for 5,183 docs |
| E5 query encode | 38.8 / 37.8 / 66.2 | peak 746.1 MiB |
| E5 retrieval | 25.5 / 25.7 / 38.9 | |
| RRF selection | 0.145 / 0.126 / 0.152 | K25 candidate set |
| BGE rerank K25 | 414.9 / 398.2 / 569.0 | 500 pairs, 204,130 tokens, peak 1,114.2 MiB |
| BGE rerank K100 | 1545.3 / 1532.6 / 2204.6 | 2,000 pairs, 777,949 tokens |
| Qwen rerank K25 | 1285.8 / 1193.5 / 1876.4 | 500 pairs, 229,623 tokens, peak 2,557.4 MiB |
| Qwen rerank K100 | 4975.4 / 4879.8 / 6483.4 | 2,000 pairs, 855,495 tokens |

The composed query-path sum includes both dense encoders, both retrievals, selection, and reranking, but excludes corpus encoding, index construction, model loading, and serving overhead. At K25 versus K100 it falls from 1,694.3 to 563.9 ms for BGE (−66.7%) and from 5,124.4 to 1,434.8 ms for Qwen (−72.0%); the reranker stage alone falls by 73.2% and 74.2%, and tokens by 73.8% and 73.2%. These are the first real component measurements in this report, and they reinforce the cost direction while not establishing a quality-neutral budget. Storage is also measured: the SciFact zip is 2.82 MB, `corpus.jsonl` 8.11 MB, model directories are 671.3 MB (mxbai), 1,341.3 MB (E5), 2,293.2 MB (BGE), and 1,207.5 MB (Qwen), and each dense corpus embedding is 21.23 MB; no persistent dense index was written and BM25 index memory was not measured. CPU concurrency is measured only as a small 20-query check: BM25 at 1/2/4 workers gives 75.15/57.00/51.66 qps (p50 13.99/30.77/63.18 ms, p95 25.24/51.03/129.04 ms), and selection gives 4,114/6,470/4,700 qps (p50 .135/.108/.091 ms). GPU concurrency and a served end-to-end system remain unmeasured.

Artifacts for this subsection: `results/analysis/end_to_end_scifact_20261214.json`; script `end_to_end_benchmark.py`.

### 4.18 Corrected labels, protected heads, K25 decomposition, adaptive heads, and local exchange

This section contains the 2026-12-15 audit and the follow-up experiments requested by the review. All protocols, artifacts, and scripts are listed at the end of the section.

**Input identity and permutation audit.** `audit_reranker_identity.py` compares the primary BGE/Qwen report pairs: FiQA/NFCorpus/SciFact contain 648/323/300 queries, zero identical reranker-score rows, distinct SHA-256 score hashes, identical mxbai dense vectors (max abs difference 0), and maximum absolute BGE-vs-Qwen score differences 11.4043/11.0830/11.0313. This detects slot swaps and cache duplication, but historical reports carry no cryptographic model signature, so it cannot independently prove the original model file identity. `selection_permutation_test.py` now draws a true without-replacement permutation per replicate (`np.stack([rng.permutation(n) ...])`), replacing the earlier with-replacement `rng.integers` sampling. Standard three-way selectors (true mean, true−permuted mean, one-sided p; 10,000 draws): FiQA BGE .492299/+.001565/.0294, Qwen .488367/+.000610/.1901; NFCorpus BGE .401271/+.001595/.0363, Qwen .408405/+.003432/.0003; SciFact BGE .776675/+.000009/.3573, Qwen .775997/−.001458/.8462. The legacy selector numbers and the 2026-12-14 permutation artifacts predate this fix; the corrected artifacts are `selection_permutation_{fiqa,nfcorpus,scifact}_20261215.json`.

**Protected-head grid.** For each K/H, the set is `C_{K,H}=D_{1:H} ∪ Top_{K-H}(RRF(d), d in D_{H+1:100})`, with sequential, two-way RRF, and three-way RRF variants; H≤K, K∈{15,20,25,30,40}, H∈{0,5,10,15,20,25}. H=0 recovers global RRF, H=K recovers the sequential prefix, and both identities hold. Table 4.18a gives the requested H10/K25 values (BGE/Qwen), with the corresponding sequential/global-RRF/K100+E5 reference in parentheses.

| Dataset | Protected H10+K15 | Sequential K25 | Global RRF K25 | K100+E5 |
|---|---:|---:|---:|---:|
| FiQA | .493616 / .491357 | .487961 / .483777 | .497397 / .495120 | .492442 / .490160 |
| NFCorpus | .400460 / .408047 | .399424 / .404356 | .401021 / .409225 | .401257 / .406578 |
| SciFact | .776721 / .778162 | .774764 / .775823 | .775105 / .777077 | .776663 / .776900 |
| SciDocs (BGE only) | .228101 | .229628 | .227742 | .230458 |
| ArguAna fixed (BGE only) | .688699 | .695157 | .680489 | .685199 |

FiQA is the only cell where protected H10/K25 beats sequential K25 with a resolved interval (BGE +.005655 [+.000212,+.011431]; Qwen +.007581 [+.003014,+.012232]); it remains below global RRF K25 (BGE −.003781 [−.006708,−.000782]; Qwen −.003763 [−.005828,−.001870]). On SciDocs and corrected ArguAna it is below sequential K25 and below K100+E5, so the protected-head heuristic does not validate as a general selector. The full K×H grid (including top10 coverage of K100) is in `protected_head_selection_20261215.json`.

**Global K25 candidate/scale decomposition.** This replaces the fixed-head K40 prototype. For each query, the candidate component is the average of the candidate change under fixed P0/P1 references, and the scale component is the average of the reference change under fixed C0/C1; total is `M(C1,P1)−M(C0,P0)` and all identity errors are ≤5.55e-17. Table 4.18b gives means with paired 95% intervals.

| Dataset | Reranker | Candidate | Scale | Total |
|---|---|---:|---:|---:|
| FiQA | BGE | +.005957 [+.001867,+.010069] | +.003478 [−.000917,+.008046] | +.009436 |
| FiQA | Qwen | +.007670 [+.003373,+.011949] | +.003674 [+.000391,+.007044] | +.011344 |
| NFCorpus | BGE | +.003505 [−.001145,+.008517] | −.001907 [−.005308,+.001206] | +.001598 |
| NFCorpus | Qwen | +.002451 [−.002032,+.007086] | +.002419 [−.000775,+.006615] | +.004870 |
| SciFact | BGE | −.001825 [−.006361,+.002386] | +.002165 [−.001037,+.006271] | +.000340 |
| SciFact | Qwen | −.001231 [−.008900,+.005402] | +.002485 [+.000088,+.005765] | +.001254 |

Candidate selection is resolved positive on FiQA for both rerankers; scale is resolved positive on FiQA Qwen and SciFact Qwen and unresolved elsewhere. No family-wise multiplicity correction is claimed for this exploratory decomposition.

**Adaptive head selection and regret.** `selection_regret_analysis.py` uses leave-one-dataset-out LightGBM over the same first-stage features plus head-overlap/rank-gap signals to choose H∈{0,5,10,15,20,25} at K25, compared with fixed H=0/H=10, sequential K25, K100+E5, and a label-aware fixed-H oracle. Adaptive minus fixed H=0 (RRF K25) is unresolved in every cell: FiQA BGE −.001504 [−.005641,+.002884], FiQA Qwen −.001623 [−.005243,+.001988], NFCorpus BGE +.001395 [−.001821,+.004472], NFCorpus Qwen −.000089 [−.002214,+.002075], SciFact BGE +.000689 [−.001707,+.003135], SciFact Qwen +.001345 [−.000849,+.004237]. Adaptive is also below fixed H=10 on NFCorpus BGE/Qwen and on SciFact BGE. The oracle shows headroom (.508553/.503930 FiQA, .412629/.416285 NFCorpus, .779839/.782040 SciFact), but the first-stage policy does not realize it reliably; this is a negative adaptive-head result.

**Local exchange selector.** `local_exchange_selector.py` starts from sequential K25, considers the top-20 RRF outsiders as swap-in candidates, predicts single-swap utility from first-stage features with leave-one-dataset-out LightGBM, and allows at most B∈{3,5} swaps above a threshold τ. It never uses reranker scores as input. B3 and B5 at τ=0 give identical results in these runs (the model always stops early); the best point estimate is SciFact Qwen B5 at .781237, above global RRF K25 (.777077) and K100+E5 (.776900), but this single cell has no multiplicity correction and is not a consistent result. FiQA is negative (BGE .480406/.487961 sequential, Qwen .475951/.483777), NFCorpus BGE is .401012 vs .399424 sequential and .401021 RRF, NFCorpus Qwen is .407349 vs .404356/.409225, SciFact BGE is .772351 vs .774764/.775105. Local exchange is therefore an exploratory negative result, not an accepted method.

**Negative results and scope.** The protected head, adaptive head, and local exchange experiments do not meet the review's acceptance bar of a consistent gain over RRF K25 or K100+E5 with an average rerank count ≤30. The corrected full-grid learner also fails to beat RRF. The only positive safety checks are: corrected label sign/full grid are implemented; BGE/Qwen identity is audited; ArguAna self-matches are removed; unscored-document invariance holds; and no method uses qrels at inference time.

Artifacts: `results/analysis/reranker_identity_audit_20261215.json`, `selection_permutation_{fiqa,nfcorpus,scifact}_20261215.json`, `protected_head_selection_20261215.json`, `global_k25_decomposition_20261215.json`, `selection_regret_analysis_20261215.json`, `local_exchange_selector_20261215.json`, `direct_triage_20261215.json`, `marginal_utility_pilot_20261215.json`, `selection_calibration_20261215.json`, `learned_set_selector_20261215.json`, `arguana_global_selection_20261215.json`, `arguana_global_selection_rows_20261215.json.gz`. Scripts: `audit_reranker_identity.py`, `selection_permutation_test.py`, `protected_head_selection.py`, `global_k25_decomposition.py`, `selection_regret_analysis.py`, `local_exchange_selector.py`, `direct_triage.py`, `test_unscored_invariance.py`.


### 4.19 Utility-aware candidate selection: exact two-stage K15, mechanisms, hypotheses, and negative method results (2026-12-15 second-phase protocol)

This subsection records the protocol specified for the second-phase study and the follow-up experiments completed offline on the frozen FiQA/NFCorpus/SciFact caches. Unless a row says otherwise, K=15, the candidate universe is the mxbai top-100, and BGE and Qwen are run as separate rerankers. The primary quantity below is the per-query average of the two rerankers (macro over the three balanced datasets); the user-supplied table labelled "BGE" numerically equals this per-query reranker average, while BGE-only and Qwen-only results are reported separately and are not mixed. The final fusion uses within-pool z-scores plus E5 support and no BM25 at the final step. All numbers are paired bootstrap comparisons where an interval is given.

**Exact two-stage K15 protocol (E1).** Stage 1 ranks the mxbai top-100 candidates by truncated three-way RRF S1(d)=1/(60+r_M(d))+1/(60+r_E(d))+1/(60+r_B(d)), with missing ranks contributing zero, and keeps the top 25. Stage 2 selects 15 of those 25 by S2(d)=Z_25(s_M(d))+P(r_E(d))+P(r_B(d)), where P(r)=20/(19+r) for r<=100 and zero otherwise. Only the 15 selected documents are reranked. Final ranking uses S_final(d)=Z_15(s_M(d))+Z_15(s_CE(d))+P(r_E(d)); BM25 is excluded from final fusion and the two z-scores are computed on the final 15. The comparison baseline is the two-way (mxbai+E5) RRF top-15, which also reranks 15 documents.

| Dataset | BGE baseline | BGE two-stage | Qwen baseline | Qwen two-stage | Reranker-average delta |
|---|---:|---:|---:|---:|---:|
| FiQA | .488542 | .495598 | .487149 | .490333 | +.005120 |
| NFCorpus | .405041 | .405001 | .407480 | .406522 | −.000499 |
| SciFact | .772514 | .775517 | .772875 | .774907 | +.002517 |

The reranker-average macro nDCG@10 rises from .555600 to .557980 (+.002379). The qrels contain 956/1225/313 relevant documents across FiQA/NFCorpus/SciFact (total 2,494); only the three-dataset total is identical across the collections. Per-dataset entering/leaving relevant counts for the two methods are 61/63, 109/112, and 7/2. Per-query macro decomposition (identity max abs error 2.08e-16 over 2,542 query-reranker cells) gives: new relevant documents +.010170, removed relevant documents −.003965, shared relevant-document rank change −.003826, total +.002379. Shared-rank contributions are −.004732 (FiQA), −.004416 (NFCorpus), and −.002330 (SciFact) — all three are negative. Query-reranker cells: 150 improved, 212 degraded, 909 unchanged. The 1,032 queries whose qrel-relevant set is identical between the methods contribute −.00212 to the macro average, confirming that candidate-set composition and competitor placement matter even when the relevant set does not change. Examples: FiQA qid 9556 is absent from both baselines and becomes rank 1 under both rerankers; FiQA qid 4188 moves from baseline ranks 7 (BGE)/8 (Qwen) to 11/14.

**E2/E3: candidate-set versus normalization.** Holding the fixed-top-100 final score fixed and changing only the candidate set (E2) gives FiQA .48818→.49226 (candidate effect +.004074, CI [−.001609,+.010340]), NFCorpus .40606→.40722 (+.001161 [−.002265,+.004511]), SciFact .77096→.77639 (+.005435 [−.000572,+.013005]). The 2×2 candidate/normalization factorial closes with residual 8.67e-19: macro candidate effect +.003557, normalization at the baseline candidate set +.000535, normalization at the two-stage set −.000643, interaction −.001177, total +.002379. Thus candidate selection is point-positive on all three collections under a fixed scale, but the pool-z normalization interacts negatively and cancels much of the NFCorpus/SciFact gain. With candidate set fixed, E3 variants (baseline → two-stage) are: pool_z .48785→.49297 / .40626→.40576 / .77269→.77521; fixed100_z .48818→.49226 / .40606→.40722 / .77096→.77639; fixed25_z .48939→.49362 / .40695→.40707 / .77278→.77672; minmax_pool .48959→.49199 / .40988→.40852 / .77089→.77501; rank_pool .48621→.48767 / .40917→.40779 / .76848→.77473; raw and center_pool are identical in ordering (.47649→.47861 / .39524→.39792 / .74970→.75453).

**E4: why shared relevant documents leave the top ten.** Shared-relevant contribution matches E1 exactly. Across BGE+Qwen, 82 shared-relevant documents drop out of the top ten (FiQA 11+16=27, NFCorpus 22+30=52, SciFact 2+1=3; total 82). The primary-cause classification of these exits is: new-relevant entrant 32, explicit non-relevant entrant 0, unjudged new entrant 46, shared promoted 4, normalization/other 0. The corresponding macro per-query loss attribution is .001026 (new relevant), .001998 (unjudged), and .000122 (shared promoted), summing to the .003146 macro dropped-top-10 loss. A normalization-induced drop (the same two-stage pool would place the document in the top ten under fixed top-100 scale) affects .007735 documents/query and .000625 nDCG, 19.86% of the dropped loss; it overlaps the primary causes. FiQA qid 4188/document 468108 illustrates the distinction: BGE moves rank 7→11 with primary cause unjudged and normalization-induced=true; Qwen moves 8→14 with primary cause unjudged and normalization-induced=false.

**E5: are the absent-from-test-qrels competitors actually relevant?** The official test qrels contain only positive grades, so "unjudged" means absent from the official test qrel files, not explicitly non-relevant. We extracted the worst-loss unjudged competitors (unique query-doc pairs: FiQA 45, NFCorpus 23, SciFact 6; leaver events across BGE+Qwen: 22/21/3) and wrote a 23-pair review sheet with query text, document text, ranks, and loss. Provisional single-assistant labels are 11 relevant, 7 partially relevant, 5 not relevant; the sheet is explicitly marked provisional and is not human double-blind adjudication. The labels are mixed, so no false-negative rate is claimed and unjudged entrants are not treated as a homogeneous source of error.

**E6: hindsight oracle ceilings.** Using full qrels and the fixed mxbai top-100 candidate universe, an exact label-aware dynamic program gives fixed100 subset nDCG at K=10/15/25/40/100: FiQA .8114/.8099/.8054/.7932/.4913; NFCorpus .6904/.6843/.6704/.6477/.4039; SciFact .9604/.9596/.9575/.9538/.7768. The corresponding ideal-pool ceilings are .8125/.6969/.9620; online reranking of the fixed pool gives .4913/.4039/.7768. The huge oracle-minus-online gap is a hindsight bound (oracle K15 minus two-stage: +.3169/+.2785/+.1844), not a deployable headroom estimate; it shows that selecting the 15 documents with labels would change quality far more than the observed online selector differences.

**E7–E12: exchange-utility diagnostics and simple learners.** The exchange-utility artifact uses two-way RRF K15 as the base, samples/aggregates single-swap labels over the mxbai top-100, and evaluates first-stage-only features and partial rerank information under leave-one-dataset-out validation. Macro nDCG@10 values: two-way RRF K15 .555600, exact two-stage K15 .557980, sequential K15 .551609, three-way RRF K15 .552860, full mxbai-100 .557333, linear fusion LODO .554648, dense top-15 .551570, E5 top-15 .546747, BM25 top-15 .520561. Local/exchange baselines: oracle one-swap .575120, local true-relevance rule .569104, random swap .556441, RRF2 top .557361, RRF3 top .558225, BM25 top .560117. Feature-only models: A_direct .558526, B_direct .558044, C_direct .557898, C_decomposed .558499; the per-document utility selector is .549994, whole-set ridge .557321, partial-rerank whole-set ridge .557373, whole-set oracle .565535. Single-document relevance explains little of the exchange delta (eta² incoming .0124/.0084 FiQA, .0013/.0013 NFCorpus, .019/.024 SciFact; removed .1672/.1184, .0122/.0013, 0/0), and component-wise prediction has very low Spearman correlations (typically |rho|<.10; SciFact removed is constant/undefined). Primary-carried CE features change V3 macro by less than .001. Bootstrap contrasts (dataset-equal stratified): A_direct−two_way +.002926 [.000804,.005248]; C_decomposed−two_way +.002899 [.000823,.005244]; C_decomposed−C_direct +.000810 [−.000328,.002104]; e11_per_doc−two_stage −.007986 [−.012584,−.003917]; whole_set_ridge_init−two_way +.001721 [−.000856,.004517]; whole_set_oracle−two_stage +.007555 [.006060,.009222]. These are exploratory exchange diagnostics, not a deployable selector.

**V1–V4 fixed-budget method tests.** V1 is the per-document utility top-15 selector (macro .549994), V2 is the decomposed local-exchange selector (macro .558499), and V3 is the two-round policy after fixing its two-stage signature and full query coverage: common = exact two-way RRF top-15 ∩ exact two-stage top-15; the remaining slots are filled by a leave-one-dataset-out LightGBM classifier trained on greedy full-information oracle subset labels, using first-stage and common-set CE features (with or without CE). V3 macro is .557225 with CE and .557145 without CE; its greedy-oracle ceiling is .569030. The common set averages 11.684/12.266/12.343 documents (FiQA/NFCorpus/SciFact), median 11/12/11, max 15; the complete query coverage is 648/323/300 and the baselines reproduce E1 exactly. Paired dataset-equal stratified-bootstrap contrasts: V1−two-stage −.007986 [−.012563,−.003780]; V2−two-stage +.000519 [−.002009,+.003026] (unresolved); V3−two-stage −.000755 [−.002054,+.000364]; V2−full100 +.001166 [−.002252,+.004355]; V3−full100 −.000109 [−.003212,+.002865]. No variant reaches the prespecified +.003 minimum same-budget target: V2's +.000519 is below it and unresolved, V1 and V3 are negative. V2 satisfies the K100 tolerance (≥−.003), the 85% rerank reduction, and the severe-regression reduction with respect to two-way K15 (.0277 vs .0371, a 25.4% relative reduction at a 0.10 threshold; V3 .0246, 33.7% reduction), but these are not quality gains over two-stage. V4 (set encoder) was not trained because V1–V3 showed no positive significant signal; this is an explicit conditional decision, not an omitted result.

Artifacts for this subsection: `results/analysis/two_stage_selection_20261215.json.gz`, `two_stage_decomposition_20261215.json.gz`, `two_stage_axes_20261215.json.gz`, `shared_ranking_causes_20261215.json.gz`, `unjudged_doc_audit_20261215.json.gz`, `oracle_reference_20261215.json.gz`, `utility_hypotheses_20261215.json.gz`, `two_round_budget_20261215.json.gz`, `utility_aware_methods_20261215.json.gz`. Scripts: `two_stage_selector.py`, `two_stage_decomposition.py`, `two_stage_axes.py`, `shared_ranking_causes.py`, `unjudged_doc_audit.py`, `oracle_reference.py`, `utility_hypotheses.py`, `two_round_budget.py`, `utility_aware_methods.py`, `test_two_stage_selection.py`, `test_two_stage_analysis.py`, `test_oracle_and_audit.py`, `test_utility_analysis.py`. Tests: 92 + 36 + 5,157 + 151 checks, all passing.

### 4.20 External validation on Quora, NQ, DBPedia-Entity, and Climate-FEVER: restricted BM25-pool protocol

The second-phase plan asks for five additional BEIR collections (CQADupStack, Quora, DBPedia-Entity, NQ, Climate-FEVER), a 6–8 dataset validation, and a fresh-data declaration. Four restricted BM25-pool probes (Quora, NQ, DBPedia-Entity, Climate-FEVER) were completed in this environment. CQADupStack was subsequently prepared from the official `BeIR/cqadupstack` corpus/queries and `BeIR/cqadupstack-qrels` test qrels (12 domains; 457,199 documents; 13,145 queries; 23,703 query-document rows), validated against those totals, and uploaded to the analysis server with a frozen per-domain full-corpus pipeline; its final scores were deliberately not evaluated in this phase. The earlier 5.34 GB / 23M+ document zip description was superseded by the official per-domain BEIR release. At the start the analysis server had about 10 GB free under `/homeC`, no outbound internet, and shared GPUs; local `D:` had little free space. A full open-corpus Quora pipeline (522,931 documents, 200 queries, with full-corpus mxbai/E5 encoding) was started but stopped before the dense stage completed; full-corpus encoding would take hours under the current shared load and no open-corpus result is claimed. NQ, DBPedia-Entity, and Climate-FEVER were streamed into the server and evaluated on the restricted protocol; the NQ ZIP and derived corpus working directory were deleted after use to keep disk headroom, and the DBPedia-Entity and Climate-FEVER ZIPs and extracted corpora were deleted after their probes completed. Their dense encoders and rerankers scored only their BM25 candidate unions. CQADupStack preparation is complete (manifest, per-domain zips, pipeline and frozen evaluation wrapper); no CQADupStack final score is reported or viewed. The four completed restricted probes remain a limited protocol validation, not a completed five-dataset open-corpus validation. Preparation artifacts are `results/analysis/cqadupstack_prepare_manifest_20261216.json` and scripts `cqadupstack_prepare.py`, `cqadupstack_pipeline.py`, `cqadupstack_evaluate.py`, `test_cqadupstack_prepare.py`.

Quora was streamed from BEIR (`quora.zip`: 522,931 documents, 15,000 test queries, 10,000 queries with qrels, 15,675 positive qrel pairs). The first 200 test queries were used. BM25 top-100 lists were built (index build 6.8 s, 200 queries 102.0 s), and their union contains 19,047 documents. mxbai dense, E5 dense, and BGE/Qwen reranker scores were computed only over that union per query; therefore the "mxbai top-100" in this probe is the mxbai top-100 **inside the BM25 union**, not the open-corpus dense top-100. `new_dataset_selection_analysis.py` replays the exact two-stage K15 protocol and the other selectors on these restricted rows. Table 4.20a gives nDCG@10, paired bootstrap 95% intervals over the 200 queries.

| Reranker | Two-way RRF K15 | Two-stage K15 | Two-stage − two-way [95% CI] | RRF K25 | K100+E5 | Two-stage − K100+E5 [95% CI] |
|---|---:|---:|---:|---:|---:|---:|
| BGE | .811415 | .809092 | −.002322 [−.007050,+.000889] | .811867 | .814593 | −.005501 [−.013494,+.002122] |
| Qwen | .805541 | .804950 | −.000590 [−.003526,+.002091] | .803328 | .801376 | +.003574 [−.002555,+.010285] |

Two-stage K15 also does not resolve against RRF K25: BGE −.002774 [−.007587,+.000823], Qwen +.001622 [−.002535,+.006788]. Two-way K15 versus sequential K15 is +.001757 [−.001614,+.006406] (BGE) and +.001702 [−.000346,+.004067] (Qwen); support20 gives .815805 (BGE) and .802814 (Qwen). Thus the restricted probe adds a sixth collection in distribution-shift mode, but it does not support the two-stage selector: the point estimate is slightly negative on both rerankers against two-way K15 and all intervals span zero. Absolute nDCG is not comparable with the open-corpus primary collections because of the restricted pool. Probe timings on the shared server (`cuda:2`, dense batch 16, BGE/Qwen batch 8) were: mxbai pool encode/rank 391.7 s, E5 523.0 s, BGE 61.0 s for 20,000 pairs, 613,777 tokens, peak 1,140.5 MiB; Qwen 128.4 s for 20,000 pairs, 1,920,145 tokens, peak 2,531.5 MiB. These overlap with other users' jobs and are component records, not an SLA.

Artifacts: `results/analysis/quora_restricted_selection_20261215.json.gz`, `quora_pool_probe_summary_20261215.json`. Scripts: `new_dataset_pipeline.py`, `bm25_pool_probe.py`, `new_dataset_selection_analysis.py`; independent check `test_external_and_system.py`.

NQ (`nq.zip`: 2,681,468 documents, 3,452 test queries with qrels, 4,201 qrel pairs) was also evaluated on its first 200 test queries. The BM25 pipeline (index plus 200 queries) took 1,598.3 s; the top-100 union contains 19,593 documents. mxbai/E5 dense and BGE/Qwen reranker scores were computed only inside that union. Table 4.20b gives nDCG@10 and paired bootstrap intervals over the 200 queries. Exact two-stage K15 versus two-way K15 is unresolved on both rerankers, and two-stage K15 is significantly below K100+E5: BGE −.019237 [−.032314,−.007392], Qwen −.015258 [−.026939,−.005224]. Against RRF K25, BGE is unresolved (−.001357 [−.007114,+.003810]) and Qwen is negative (−.004555 [−.011086,−.000410]).

| Reranker | Two-way RRF K15 | Two-stage K15 | Two-stage − two-way [95% CI] | RRF K25 | K100+E5 | Two-stage − K100+E5 [95% CI] |
|---|---:|---:|---:|---:|---:|---:|
| BGE | .588835 | .587924 | −.000911 [−.005772,+.003535] | .589281 | .607161 | −.019237 [−.032314,−.007392] |
| Qwen | .518883 | .519534 | +.000650 [−.000575,+.002355] | .524088 | .534791 | −.015258 [−.026939,−.005224] |

NQ probe timings on the shared server (`cuda:2`, dense batch 16, reranker batch 8): mxbai pool encode/rank 456.4 s, E5 350.0 s; BGE 106.0 s for 20,000 pairs, 3,799,533 tokens, peak 1,181.2 MiB; Qwen 313.9 s for 20,000 pairs, 4,967,691 tokens, peak 6,796.6 MiB. These are component records under shared load, not an SLA.

DBPedia-Entity (`dbpedia-entity.zip`: 4,635,922 documents, 467 test queries, 400 queries with qrels, 15,286 qrel pairs, 43,516 qrel rows including the header) was evaluated on its first 200 test queries. The BM25 pipeline (index plus 200 queries) took 1,117.2 s; the top-100 union contains 18,469 documents. Dense and reranker scores were computed only inside that union. Table 4.20c gives nDCG@10 and paired bootstrap intervals. Two-stage K15 versus two-way K15 is unresolved on both rerankers (+.000023 [−.002670,+.002632] BGE; −.001685 [−.005020,+.001464] Qwen). Two-stage K15 is significantly below K100+E5 on BGE (−.012641 [−.019556,−.006003]) and unresolved on Qwen (−.005261 [−.011861,+.001644]); against RRF K25, BGE is negative (−.005924 [−.010162,−.001910]) and Qwen unresolved (−.003226 [−.007259,+.000645]).

| Reranker | Two-way RRF K15 | Two-stage K15 | Two-stage − two-way [95% CI] | RRF K25 | K100+E5 | Two-stage − K100+E5 [95% CI] |
|---|---:|---:|---:|---:|---:|---:|
| BGE | .362940 | .362963 | +.000023 [−.002670,+.002632] | .368886 | .375603 | −.012641 [−.019556,−.006003] |
| Qwen | .355125 | .353440 | −.001685 [−.005020,+.001464] | .356666 | .358701 | −.005261 [−.011861,+.001644] |

DBPedia-Entity probe timings on the shared server (`cuda:2`, dense batch 16, reranker batch 8): mxbai pool encode/rank 162.4 s, E5 432.6 s; BGE 75.8 s for 20,000 pairs, 2,079,135 tokens, peak 1,181.2 MiB; Qwen 174.5 s for 20,000 pairs, 3,379,743 tokens, peak 4,875.6 MiB. Absolute nDCG values are not comparable with open-corpus primary collections because the candidate pools are restricted.

NQ and DBPedia-Entity artifacts: `results/analysis/nq_restricted_selection_20261215.json.gz`, `nq_pool_probe_summary_20261215.json`, `dbpedia_restricted_selection_20261215.json.gz`, `dbpedia_pool_probe_summary_20261215.json`; same scripts and independent check as Quora.

Climate-FEVER (`climate-fever.zip`: 5,416,593 documents, 1,535 test queries with qrels, 4,681 qrel pairs, 4,682 qrel rows including the header) was evaluated on its first 200 test queries. The BM25 pipeline (index plus 200 queries) took 4,654.6 s; the top-100 union contains 11,498 documents. Dense and reranker scores were computed only inside that union. Table 4.20d gives nDCG@10 and paired bootstrap intervals over the 200 queries. Two-stage K15 versus two-way K15 is unresolved on both rerankers (−.002100 [−.006550,+.002263] BGE; −.002695 [−.006665,+.001133] Qwen). Two-stage K15 is unresolved against K100+E5 on BGE (−.000006 [−.007070,+.007275]) and significantly below it on Qwen (−.011606 [−.020994,−.002438]); against RRF K25, BGE is unresolved (−.000216 [−.005638,+.005220]) and Qwen is negative (−.004923 [−.009901,−.000365]).

| Reranker | Two-way RRF K15 | Two-stage K15 | Two-stage − two-way [95% CI] | RRF K25 | K100+E5 | Two-stage − K100+E5 [95% CI] |
|---|---:|---:|---:|---:|---:|---:|
| BGE | .299862 | .297762 | −.002100 [−.006550,+.002263] | .297978 | .297768 | −.000006 [−.007070,+.007275] |
| Qwen | .300315 | .297621 | −.002695 [−.006665,+.001133] | .302544 | .309227 | −.011606 [−.020994,−.002438] |

Climate-FEVER probe timings on the shared server (`cuda:2`, dense batch 16, reranker batch 8): mxbai pool encode/rank 359.0 s, E5 148.1 s; BGE 191.2 s for 20,000 pairs, 7,191,483 tokens, peak 1,181.2 MiB; Qwen 799.9 s for 20,000 pairs, 8,568,615 tokens, peak 6,796.6 MiB. These are component records under shared load, not an SLA.

Climate-FEVER artifacts: `results/analysis/climate_restricted_selection_20261215.json.gz`, `climate_pool_probe_summary_20261215.json`; same scripts and independent check as Quora.

### 4.21 Budgeted system benchmark on SciFact

`budgeted_system_benchmark.py` extends the real-stage harness of §4.17. It measures two-way RRF K15, exact two-stage K15, three-way RRF K25, full K100, and a two-round split of exact two-stage K15 (same 15 selected documents, scored in two calls). It records BM25 query time, mxbai/E5 query encoders and retrieval, selection mean/p50/p95 and 1/2/4-worker concurrency, reranker latency/pairs/tokens/nDCG@10/Recall@10/QPS and peak GPU memory. The run used SciFact (5,183 documents, 20 queries, CUDA 0) on the shared server while other users' CPU/GPU jobs were active (load average about 26). Corpus encoding was 348.5 s for mxbai and 179.7 s for E5, versus 68.5/68.6 s in the quieter §4.17 run, so corpus-build time and concurrency numbers are not a clean comparison; query-stage means are recorded in run order, not interleaved.

| Method | Pairs | BGE mean / p95 ms | BGE tokens | BGE nDCG@10 | Qwen mean / p95 ms | Qwen tokens | Qwen nDCG@10 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Two-way RRF K15 | 300 | 197.64 / 217.37 | 121,835 | .8798 | 453.42 / 613.91 | 137,904 | .8426 |
| Two-stage K15 | 300 | 179.21 / 196.47 | 121,388 | .8653 | 440.50 / 543.74 | 137,773 | .8417 |
| Three-way RRF K25 | 500 | 287.12 / 319.97 | 204,130 | .8653 | 723.63 / 892.38 | 229,623 | .8588 |
| Full K100 | 2,000 | 1,138.18 / 1,245.94 | 777,949 | .8619 | 3,251.87 / 4,177.57 | 855,495 | .8443 |

Both rerankers use 300/500/2,000 pairs for the four budgets; the two-round split uses 300 pairs and mean/p95 150.20/164.35 ms (BGE) and 646.58/880.66 ms (Qwen) for two scorer calls, with no tokens or accuracy fields in that split entry. BGE peak was 1,114.2 MiB and Qwen peak 2,557.4 MiB. Reranker QPS (computed from mean latency) was 5.06/5.58/3.48/0.88 (BGE) and 2.21/2.27/1.38/0.31 (Qwen) for two-way/two-stage/K25/K100; Recall@10 for two-way K15/two-stage K15/three-way K25/K100 was .925/.875/.875/.875 (BGE) and .925/.925/.925/.875 (Qwen). Selection mean latencies were .102/.246/.177/.003 ms; 1/2/4-worker selection throughput (qps) was 5,083.7/5,142.4/4,333.1 for two-way K15, 2,215.9/3,565.0/2,891.8 for two-stage K15, 4,782.2/5,907.2/3,889.7 for three-way K25, and 18,479.9/15,611.4/12,960.3 for full K100. BM25 query mean/p95 was 11.90/18.21 ms (index build 1.10 s); mxbai query encode 47.38/63.82 ms and retrieval 15.03/24.05 ms; E5 query encode 17.48/18.99 ms and retrieval 0.88/5.53 ms.

Adding both dense query/retrieval paths and selection to one reranker call, plus the BM25 query cost (11.90 ms) for methods that need the third list while excluding corpus encoding, model loading and I/O as in §4.17, gives a sequential query-path sum of 278.51/380.0/1,219.0 ms for two-way K15/three-way K25/K100 with BGE (two-stage 272.13 ms) and 534.29/816.5/3,332.6 ms with Qwen (two-stage 533.41 ms). Two-stage K15 saves latency only relative to K100/full reranking; its difference from two-way K15 (272.13 vs 278.51 ms BGE; 533.41 vs 534.29 ms Qwen) is small and is not established as a speed advantage on this shared, unpaired machine measurement. These sums are dominated by reranker latency and are not paired head-to-head measurements under a controlled scheduler. Accuracy for these 20 queries was verified against the offline primary cache: BGE two-way/two-stage .879782/.865329 and Qwen .842556/.841662, confirming the selector/fusion implementation; the 20-query values are not a replacement for the full 300-query results. This benchmark is a component/query-path record on a shared machine, not a served end-to-end system or the full multi-round timing table requested in the plan.

Artifact: `results/analysis/budgeted_system_benchmark_scifact_20261215.json`; script: `budgeted_system_benchmark.py`; independent check `test_external_and_system.py`.


### 4.22 Blinded audit package for disputed documents (prepared, not completed)

The E4 disputed-document set contains 189 unique disputed (dataset, query, document) pairs: FiQA 75, NFCorpus 105, SciFact 9; 71 pairs have a leaver role and 118 an entrant role. `blind_audit_package.py` extracts query text and full document text (6,000-character cap), assigns randomized item IDs, and writes two independent annotator CSV sheets (189 rows each, independently shuffled, with only `item_id, query, doc_title, doc_text, grade` and blank `grade` fields) plus a separate adjudication key. The annotator-only ZIP is `blind_audit_sheets_20261215.zip`; `docs/BLIND_AUDIT_README_20261215.md` contains the grading rubric and protocol. The package has not been labeled by humans and is not a completed double-blind audit; two human annotators and adjudication are still required. The 189 disputed pairs cover only 63 independent dataset-query pairs and are a targeted dispute set, not a random sample; they can support case-level review but cannot estimate a dataset-level or corpus-level false-negative/unjudged rate. Independent check `test_blind_audit_package.py` validates the package structure and confirms that no grades or provenance fields are exposed in the sheets.


### 4.23 Budget robustness of the utility study (K=10/20/25/40)

The offline E7-E12/V1-V4 harness was repeated at the four additional budgets K=10/20/25/40 with unchanged features, labels, LODO folds and LightGBM settings; the stage-1 width for the two-stage selector was max(25,K), so K=25 and K=40 rerank every stage-1 document and the two-stage policy reduces exactly to three-way RRF at those widths. All exchange-decomposition identities close below 2.64e-16, and the K=15 rows are the committed single-budget artifact. Values below are reranker-average macro nDCG@10 over FiQA/NFCorpus/SciFact; BGE and Qwen are reported separately in the artifact. Independent check `test_budget_sweep.py`: **1,038 checks, 0 failures** (including direct recomputation of both strong baselines at every K).

| K | two-way RRF | two-stage | three-way RRF | sequential | full top-100 | V2 decomposed | V1 per-doc | V3 whole-set oracle |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 | .548474 | .555073 | .539247 | .542707 | .557333 | .552009 | .549334 | .567488 |
| 15 | .555600 | .557980 | .552860 | .551609 | .557333 | .558499 | .549994 | .565535 |
| 20 | .556421 | .557974 | .558011 | .553564 | .557333 | .558944 | .551695 | .563777 |
| 25 | .557456 | .559158 | .559158 | .554351 | .557333 | .558763 | .553623 | .563317 |
| 40 | .557855 | .558096 | .558096 | .555421 | .557333 | .558014 | .548695 | .559781 |

Per-reranker macro values (BGE/Qwen): two-way K10 .548644/.548304, K15 .555366/.555835, K20 .555540/.557303, K25 .556277/.558636, K40 .556853/.558858; two-stage K10 .555231/.554915, K15 .558705/.557254, K20 .557381/.558566, K25 .557841/.560474, K40 .557182/.559009; V2 K10 .552920/.551098, K15 .557649/.559348, K20 .558135/.559753, K25 .557541/.559985, K40 .557069/.558959.

Two-stage beats two-way in every budget and both rerankers, but the reranker-average gap shrinks from +.00660 at K10 to +.00238 at K15, +.00155 at K20, +.00170 at K25 and +.00024 at K40. V1 per-document utility selection remains below two-stage at all five budgets; V2 is above two-way at every budget but above two-stage only at K15 and K20, and the K=25/K=40 policy has the complete top-100 rerank reference at .557333, so budget robustness does not produce a new deployable method. The whole-set oracle ceiling also narrows as K grows (.567488 at K10 to .559781 at K40), as expected when more live reranker scores are observed. This sweep is offline and label-exploratory; it does not replace the served timing or external human audit requirements.

Artifact: `results/analysis/budget_sweep_20261215.json.gz`; scripts: `budget_sweep.py`, `test_budget_sweep.py`.



### 4.24 Truncated multi-retriever ranks, small candidate replacements, and candidate-protocol controls (2026-12-16)

This third-phase offline study uses the same frozen 1,271-query FiQA/NFCorpus/SciFact pool and the two rerankers. All new confidence intervals use 10,000 paired bootstrap draws stratified by dataset and give each dataset equal weight; the query unit binds both rerankers before averaging and aggregation. The experiments are mechanism diagnostics and exploratory controls, not a new deployable method.

**F1/F2 revision and statistical repairs.** In `utility_hypotheses.py` V2's known set could include the displaced document `e` and select it again after removing it from the base set; the known set is now `[j for j in common if j != e][:min(10, K-1)]`. The revised artifact records `v2_budget_max_union=15`, `v2_budget_over_queries=0`, and `v2_known_contains_e=0`. `utility_aware_methods.py`, `utility_hypotheses.py`, `budget_sweep.py`, and `oracle_reference.py` now use dataset-stratified paired resampling (and paired per-query reranker headroom for the oracle), replacing flat concatenation and averaged interval endpoints. Revised macro values are V1 .549994, V2 .558499, V3 .557225; V2−two-stage +.000519 [−.002009,+.003026], V3−two-stage −.000755 [−.002054,+.000364]. The whole-set oracle is label-aware and is reported as an oracle, not deployable headroom.

**F4 single BM25 replacement baseline.** Start from the two-way RRF K15 set, remove its minimum-two-way-RRF document, add the highest-BM25-ranked document outside that set, then rerank and fuse exactly as in the pre-specified two-stage protocol (no BM25 term in the final fusion). The macro nDCG@10 is **.560117** (FiQA .493208/.494467, NFCorpus .408171/.410323, SciFact .775899/.778635 for BGE/Qwen), i.e. +.004517 over two-way (.555600; CI [.002301,+.006941]). The exact set-change identity closes to <1e-12: new +.004887, removed −.001225, shared-rank +.000856. One replacement with dense top gives .556232, E5 top .556982, three-way-RRF top .558225, and next-mxbai .556232; BM25 top is the strongest single-swap rule. Relative to two-stage the difference is +.002137 [−.000358,+.004579], unresolved. M4 unique-query diagnostics: j (the BM25 replacement) is outside E5 top-100 in 655/1,271 queries, is relevant in 71, enters top-10 in 387; the removed document is relevant in 57 and was in top-10 in 326. The gain is therefore not a large injection of newly relevant documents; it mostly reorders or mildly improves the pool while preserving easy relevant documents.

**F5 missing-rank term intervention.** Define for BM25 rank r with first-stage depth cutoff 100: standard `1/(60+r)`, boundary `1/(60+r) − 1/(60+100+1)`, and weight control `(1−61/161)/(60+r)`. Only the BM25 term in the three-way first stage changes. Direct three-way K15 macro becomes .552860 (standard), .558151 (boundary), .556889 (weight control); two-stage 25→15 becomes .557980 (standard), .557015 (boundary), .558144 (weight control). The second-stage contribution moves from +.005120 to −.001135, so the boundary-minus-standard interaction is −.006255 [−.010264,−.002538]. Boundary versus the matched weight control is unresolved (+.001262 [−.000262,+.002812]); the data do not identify boundary correction separately from a scale adjustment. Artifact: `results/analysis/truncation_mechanism_20261216.json.gz`.

**F6 same-information three-way comparator on the four restricted external sets.** Adding the same three-way RRF K15 and K25 comparators to the four 200-query BM25-pool probes gives macro two-way .505364, two-stage .504161, three-way K15 .507033, three-way K25 .506830, K100+E5 .512403. Two-stage minus three-way K15 is −.002872 [−.004883,−.000880] (Quora −.003095, NQ −.003950, DBPedia −.003925, Climate −.000517): the sign reverses against the three primary datasets' +.005120. The candidate-pool coverage differs sharply: on FiQA/NFCorpus/SciFact an E5 top-100 list contains on average BM25 rank 19.48/21.28/28.42 and E5 rank 36.77/45.17/53.35, whereas in the restricted probes auxiliary rankings are only within the pool. This is a rank-missingness/protocol diagnostic, not an open-corpus result.

**M1 visible first-stage depth.** With the cutoff set to the visible BM25 depth (10/20/25/30/50/75/100), direct standard/boundary macro at BM25 depth 10 is .557695/.556254, at 25 .553753/.557446, at 50 .554269/.557864, and at 100 .552860/.558151. The corresponding E5 axis and combined axis are in `results/analysis/mechanism_experiments_20261216.json.gz`. Boundary correction helps most when BM25 support is truncated shallowly and can reverse the sign of deeper reranking; the standard-vs-boundary gap is not a constant data effect.

**M3 number of replacements.** Starting from two-way RRF K15 and replacing m documents at once (from the original K15 set and original outsiders), BM25 top is best at m=1: m=1 .560117, m=2 .559378, m=3 .556920, m=5 .552613, m=8 .539846, m=10 .521553, m=15 .061981. At m=1 other rules are .556232 (mxbai), .556982 (E5), .558225 (three-way), .556683 (random), .558242 (boundary-corrected RRF). At m=15 all rules collapse; larger swaps are not a robust strategy.

**M2 candidate-protocol controls (A/B/C/D).** A uses mxbai top-100 candidates with full-corpus top-100 ranks for mxbai/E5/BM25; B uses the same candidates but ranks E5/BM25 only inside the 100; C uses BM25 top-100 candidates with full-corpus ranks mapped to the pool; D uses BM25 top-100 candidates and ranks all three inside the pool. Macro nDCG@10 (reranker average; two-way / three-way K15 / three-way K25 / two-stage / full K100):

| protocol | two-way | three-way K15 | three-way K25 | two-stage | full K100 |
|---|---:|---:|---:|---:|---:|
| A mxbai pool, full ranks | .555600 | .552860 | .559158 | .557980 | .557333 |
| B mxbai pool, restricted aux | .556153 | .551554 | .555580 | .554114 | .556503 |
| C BM25 pool, full ranks mapped | .503399 | .503959 | .505996 | .503962 | .506630 |
| D BM25 pool, all restricted | .504418 | .504353 | .505868 | .503292 | .506947 |

A reproduces the original E1 numbers exactly. Two-stage minus two-way is +.00238 in A, −.003866 [−.006956,−.000873] in B, −.054018 [−.064363,−.044067] in C, and −.054688 [−.065092,−.044580] in D; D−C is unresolved. Three-way B−A and D−C are unresolved. Crucially, two-stage exceeds direct three-way by +.005120 in A, by +.002560 in B, is tied in C, and is -.001061 in D: changing candidate protocol reverses the selection-rule advantage. Artifact: `results/analysis/m2_protocol_controls_20261216.json.gz`; independent check: `test_m2_protocol_controls.py`, 81 checks, 0 failures.

**P1 stage-1 width controls.** Repeating the two-stage policy across K=10/15/20/25/40 with width current=max(25,K), fixed 50, and double K gives reranker-average macro:

| K | current | fixed 50 | double K | direct three-way K |
|---:|---:|---:|---:|---:|
| 10 | .555073 | .552425 | .554652 | .539247 |
| 15 | .557980 | .555672 | .557268 | .552860 |
| 20 | .557974 | .555911 | .556858 | .558011 |
| 25 | .559158 | .556504 | .556504 | .559158 |
| 40 | .558096 | .557382 | .556604 | .558096 |

At K25/K40 current width reranks the whole stage-1 set, so two-stage is exactly three-way RRF (width 25/40 cannot expand further); at K10/K15 current width beats fixed-50 and double-K in point estimate and the current−direct advantage is resolved at K10 and K15. Fixed width 50 is not a general improvement. Artifact: `results/analysis/stage1_width_controls_20261216.json.gz`; check `test_stage1_width_controls.py`: 278 checks, 0 failures.

**CQADupStack.** Official BEIR data were prepared rather than the superseded large zip: 12 domains, 457,199 documents, 13,145 queries, 23,703 qrel rows, with source URLs and SHA-256 in `results/analysis/cqadupstack_prepare_manifest_20261216.json`. All 12 per-domain zips and the manifest were uploaded to the server; the pipeline and frozen evaluation wrapper are ready. No CQADupStack final scores were computed or viewed in this phase, so there is no final CQADupStack nDCG claim.

**F7 path cleanup and checks.** The E5 raw caches are in-repository under `results/analysis/e5_raw/` and `selection_calibration.py` reads `RETECO_E5_DIR` or that repository path; utility caches default to `RETECO_CACHE_DIR` or `.cache/utility`; budget/analyze outputs no longer require a hard-coded offload path. Independent checks in this phase: `test_mechanism_experiments.py` (106 checks, 0 failures), `test_truncation_mechanism.py` (19, 0), `test_stage1_width_controls.py` (278, 0), `test_m2_protocol_controls.py` (81, 0), `test_cqadupstack_prepare.py` (37, 0). These are offline/structural checks; they do not replace an independent collection's frozen evaluation or human review.

## 5. Normalization decomposition

For RETECO, the fixed-reference intervention at K30 keeps the 30 candidates and changes only the reference used to standardize BGE and dense scores. Equal-z K30 is .262416; fixed-reference K30 is .266941. The gain is +.004525, or **48.8%** of the +.009278 depth gain.

For BRIGHT, the 2×2 decomposition is:

| Rank set | BGE/dense statistics | nDCG@10 |
|---|---|---:|
| top-30 | top-30 | .158945 |
| top-30 | top-100 | .162090 |
| top-100 | top-30 | .162256 |
| top-100 | top-100 | .167307 |

Candidate-order component: +.004264. Scale component: +.004098. Total: +.008362. Scale share: **49.0%**.

For BEIR, the same 2×2 decomposition under the official linear-gain metric is:

| Dataset | A: 30/30 | B: 30/100 stats | C: 100/30 stats | D: 100/100 | Scale | Candidate | Total |
|---|---:|---:|---:|---:|---:|---:|---:|
| SciFact | .772548 | .772683 | .773464 | .773250 | −.000040 [−.003514,+.003693] | +.000741 [−.001542,+.004029] | +.000701 [−.004040,+.006168] |
| NFCorpus | .397469 | .394183 | .399867 | .397591 | −.002781 [−.005330,−.000348] | +.002903 [−.000368,+.006257] | +.000122 [−.004189,+.004549] |
| FiQA | .484358 | .485320 | .485618 | .486642 | +.000993 [−.001437,+.003593] | +.001291 [−.000216,+.003085] | +.002284 [−.000682,+.005374] |

The intervals are paired query bootstrap over the per-query 2×2 contrasts. On NFCorpus the scale effect is **significantly negative**, and the candidate effect is positive but uncertain. On FiQA both components are positive but neither interval excludes zero. There is no stable “about half” rule. A paper should report the decomposition per dataset and explicitly reject a universal share.

The practical implication is narrower than the earlier draft: if one is already paying for K=100 on RETECO/BRIGHT, fixed-reference scaling is a cheap way to recover part of the gain at K=30. It is not a reason to expect the same on a new corpus. On NFCorpus it is actively harmful.

## 6. Calibration: in-domain versus transfer

### 6.1 Global CV on RETECO

A single global λ per K, selected on the other folds, gives:

| K | Equal-z | Global CV | Δ | Oracle λ | Oracle |
|---:|---:|---:|---:|---:|---:|
| 30 | .262416 | .261063 | −.001353 | 1.45 | .266945 |
| 40 | .265235 | .267551 | +.002316 | 1.50 | .271693 |
| 50 | .266455 | .271975 | +.005520 | 1.70 | .272956 |
| 60 | .267352 | .271775 | +.004423 | 1.65 | .272450 |
| 75 | .269873 | .272510 | +.002637 | 1.65 | .273215 |
| 100 | .271695 | .270574 | −.001121 | 1.80 | .272929 |

At K50 the global CV weight reaches .271975, slightly above K100 equal-z .271695, with 51.4% fewer BGE tokens. That is a real in-domain cost-accuracy observation. It is not a method claim: the weight is selected on RETECO, the interval is not paired against K100, and the same rule fails externally.

### 6.2 External transfer

The external transfer test fixes the RETECO cross-fitted global weight for each K and applies it without refitting on the target dataset. Under the official linear-gain metric:

| Dataset | K | Equal-z | RETECO-λ | Δ with 95% CI |
|---|---:|---:|---:|---:|
| SciFact | 30 | .772548 | .773548 | +.001000 [−.001521, +.004347] |
| SciFact | 50 | .773547 | .769041 | −.004505 [−.010850, +.001030] |
| SciFact | 100 | .773250 | .770313 | −.002936 [−.008777, +.002383] |
| NFCorpus | 30 | .397469 | .391992 | −.005477 [−.008925, −.002211] |
| NFCorpus | 50 | .396320 | .391817 | −.004503 [−.010202, +.000897] |
| NFCorpus | 100 | .397591 | .387100 | −.010491 [−.016710, −.004419] |
| FiQA | 30 | .484358 | .484427 | +.000069 [−.004239, +.004309] |
| FiQA | 100 | .486642 | .486521 | −.000121 [−.005983, +.005919] |

Only SciFact K30 has a positive point estimate of non-trivial size; its interval crosses zero. FiQA is effectively zero at both ends. Every negative interval that excludes zero is on NFCorpus, where the RETECO weight is too large for short documents. This is the central negative result for the calibration branch: **a global fusion weight is an in-domain tuning knob, not a depth substitute**. It cannot be sold as “cheap calibration replaces expensive reranking” without dataset-specific fitting, and dataset-specific fitting is itself a cost and a leakage risk.

The earlier draft also listed “global CV” external numbers. Those were computed under a different metric path and are removed here rather than mixed with the official-metric table.

### 6.3 What would be needed for a calibration claim

A defensible calibration method would need, at minimum:

- nested selection: the weight must be chosen without the evaluation query's labels or its fold's evaluation rows;
- a dataset-level transfer test, not only a within-dataset CV;
- a paired comparison against equal-z and against K=100 equal-z;
- a positive interval on at least two datasets;
- a cost accounting that includes the selection pass.

None of the current global-weight results meet that bar. Per-query weights were already tested in P0 and lost to equal-z out-of-fold; they are not revisited here.

## 7. RTX 3090 cost

Benchmark: 100 RETECO TRAIN queries, dense top-100 fixed, BGE-M3 fp16, one window, max length 512, batch 8, five interleaved repeats on one RTX 3090. These numbers were collected on a **shared** GPU while other users were running; the spread is therefore part of the measurement, not noise to hide. Medians are reported with the full range in parentheses.

| K | Pairs | Tokens | Median seconds (range) | s/query | Tokens/query | Peak MiB | Time vs K100 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 30 | 3,000 | 1,219,755 | 28.09 (24.24–37.32) | 0.281 | 12,198 | 1,181 | 0.316× |
| 50 | 5,000 | 2,036,713 | 54.77 (41.42–62.17) | 0.548 | 20,367 | 1,181 | 0.616× |
| 60 | 6,000 | 2,445,770 | 73.31 (47.24–76.00) | 0.733 | 24,458 | 1,181 | 0.825× |
| 75 | 7,500 | 3,058,394 | 72.21 (63.12–93.15) | 0.722 | 30,584 | 1,181 | 0.813× |
| 100 | 10,000 | 4,096,778 | 88.87 (82.16–122.36) | 0.889 | 40,968 | 1,181 | 1.000× |

K50 uses **49.7%** of K100’s tokens and 61.6% of its median wall time; K60 uses **59.7%** of the tokens and 82.5% of the median wall time. The K75 median is below K60 because of scheduling noise; the runs are not independent enough to treat that inversion as a real cost curve. Peak memory is flat at about 1.18 GiB because the batch shape, not K, controls it.

The review asked whether K75 can be treated as equivalent to K100. A paired query bootstrap says no: K75−K100 equal-z is +.001877 [−.000410, +.005079] on SciFact, +.001111 [+.000226, +.002192] on NFCorpus, and −.000221 [−.001705, +.000877] on FiQA. SciFact and FiQA intervals cross zero; NFCorpus is significantly *higher* at K75. None of the three establishes equivalence. K75 is a cost option, not a quality-equivalent replacement.

The earlier 30-query/three-repeat benchmark gave K50 56.18 s, K60 64.48 s, K100 107.35 s at batch 16; that run had a different workload and less contention. It is superseded for the paper by this 100-query, five-repeat run, but the qualitative ratio is the same.

On full BEIR runs (300/323/648 queries, 30,000/32,300/64,800 pairs, one window), SciFact K100 took 559.3 s for 11,713,075 tokens and NFCorpus took 616.6 s for 12,784,267 tokens, both at 1,271 MiB peak. FiQA K100 took 746.3 s for 15,466,380 tokens; its peak memory was not recorded, so do not quote a FiQA peak. These are the reranker timings reported by each run; dense retrieval and corpus embedding are separate, so they are not directly comparable to the RETECO per-pair benchmark. Do not quote one number as “the system cost” without the workload.

What this supports: a **40–50% reranker-token reduction at K50** and a **40% token reduction at K60** are real on a 3090. What it does not support: that the reduced budget preserves quality on a new dataset. The quality side failed on SciFact, NFCorpus, and FiQA (all depth-gain intervals cross zero), so the cost frontier is conditional, not deployable.

Stage-level timing was also recorded during the corrected self-excluding ArguAna run (1,406 queries, 8,674 documents, one shared RTX 3090): BM25 top-100 took 257.6 s, mxbai embedding plus ranking took 131.0 s, E5 embedding plus ranking took 98.0 s, and BGE scored 1,298 newly exposed pairs in 24.3 s (old BGE scores were reused for unchanged pairs); this is not comparable to the earlier 140,600-pair 2,208.7 s run. It is a real-data stage measurement rather than a synthetic selection estimate, but it is a single run on a shared GPU and is not a controlled benchmark.

A fuller component benchmark on SciFact (5,183 documents, 20 queries, one shared RTX 3090) is reported in §4.17. It measures BM25 indexing and query, both dense encoders and retrievals, the selector, BGE/Qwen reranking at K25/K100, memory, and storage; the composed query path at K25 is 563.9 ms (BGE) / 1434.8 ms (Qwen) versus 1694.3 / 5124.4 ms at K100. The measurement still differs from a deployment trial: it uses 20 queries, a short corpus, shared-GPU scheduling, and sequential rather than served model processes.

## 8. SemEval freeze and stability

### 8.1 Frozen artifact

The official DEV result is **0.40674178097** (reported as 0.40674) on 519 queries and 13 domains, from 13 archived TREC files with 5,190 rows. The freeze manifest records the aggregate SHA-256 `b00e8c26b8b356a10be079caf9f2253931d39dfe5d54ef2a963f05a636c5f290`, source commit `9f0dc75fb96fc70f2331834c3313deac47ffd241`, and tag `semeval2027-dev-freeze-0.40674`.

Verified levels:

- **L0:** official DEV evidence and manifest hashes verify.
- **L1:** archive replay reproduces all 5,190 rows byte-identically, with 256 accepted and 263 fallback decisions, 15,570 reference-30 positions, 31,140 wide-60 positions, and 7,266 reasoner-14 positions. No qrels reads and no model calls are needed for this replay.
- **L2:** one 26-topic live run differs from the archived run. Top-10 set overlap is 20/26 (76.9%, Wilson [.579, .890]); exact final order is 14/26 (53.8%, [.355, .712]); exact reference order is 17/26; exact evidence order is 17/26; exact evidence set is 24/26. The main drift source is generated explanations feeding the scoring stage; replacing archived explanation scores recovers four of six changed orders.
- **L3:** a public from-scratch rebuild is blocked by unpublished checkpoints, even though local copies of the six 1,082 MB cross-encoders exist.

### 8.2 100-question deterministic check

`scripts/semeval_stability_audit.py` reads the frozen archive three times for a 100-question subset. The three reads are byte-identical, with sample SHA-256 `701604848f1ce92cc0bb6756e8b2387b85fdfa3a911e9c1b0409c616c8b58008`.

This is a replay determinism check. It is not a neural stability check: no model is invoked, and the archive is read-only. It cannot tell us whether a second live run would reproduce the first, so it is reported as an artifact-level result only.

### 8.3 Blocker

`live_repeats = 1`. The frozen CE checkpoints are present locally with pinned MD5s:

| Checkpoint | MD5 prefix |
|---|---|
| v2m3_pool8_e2 | ff2b4ab8… |
| lx_possum | 64da2308… |
| cx_qv | 2b9df379… |
| cx_bf | 1afa779c… |
| sx_l03 | 64396bd2… |
| sx_l10 | a7801545… |

The full live chain also needs the original Qwen3-8B/4B and the 4B/8B reranker weights. Rechecked on 2026-12-13:

| Requirement | Status |
|---|---|
| Qwen3-8B anchor | not at `models/Qwen3-8B`; a 16 GB base checkpoint exists at `/homeB/wujiaheng/scratch/ntl-qwen3-8b-base-49e3418` |
| Qwen3-4B-Instruct-2507 | empty directory under `/homeC/wujiaheng/RETECO/models` (`du` = 0) |
| Qwen3-Reranker-4B | empty directory under the same models root (`du` = 0) |
| Qwen3-Reranker-8B | missing locally and on server |
| Yuanbao-Reranker-0.6B | present locally, not on server |
| six RETECO CE checkpoints | present locally with pinned MD5s; not public |
| server disk | `/homeC` 26 GB free (100% used), `/homeB` 3.3 GB free |
| server GPU | 4×RTX 3090; free memory blocks 1.9–14.7 GB during the check |
| network | `huggingface.co` and `hf-mirror.com` both time out; no download proxy is running |

An 8B reranker in FP16 needs roughly 16 GB before activations. It would not fit in the free blocks observed even if downloaded; the 8B base checkpoint is a generator/anchor model, not the missing reranker. The 4B components would fit, but their weights are absent. Using a smaller substitute would change the system and would not test the frozen 0.40674 pipeline. The live-repeat task is therefore recorded as **not executable with the available artifacts**, not as a failed stability result.

The user subsequently directed that this step be skipped so the remaining work could proceed. The SemEval submission remains frozen at 0.40674; no new predictions were generated.

## 9. Verdicts

| Hypothesis | Verdict | Evidence |
|---|---|---|
| H1: reranking depth gives a universal gain | **Rejected** | RETECO +.00928 and BRIGHT +.00836; SciFact +.00070 [−.004040,+.006168], NFCorpus +.00012 [−.004189,+.004549], FiQA +.00228 [−.00068,+.00537] |
| H2: normalization contributes about half of the depth gain | **Rejected as universal** | RETECO 56.4% scale share (fixed-reference path 48.8%), BRIGHT 49.0%; SciFact −.00004, NFCorpus −.00278 (significant negative), FiQA +.00099 (CI crosses zero) |
| H3: a global fusion weight transfers across datasets | **Rejected** | RETECO CV helps at K40–K75; SciFact K≥50 negative; NFCorpus RETECO-λ negative at every K, K100 −.01049; FiQA transfer is zero |
| H4: cheap calibration can replace deeper reranking | **Not supported** | no external transfer cell with a positive interval; per-query weights already lost in P0 |
| H5: BGE alone is sensitive to deeper non-gold candidates | **Supported** | RETECO −.01330; SciFact −.01284; NFCorpus −.01818; FiQA −.01496 |
| H6: fusion protects against that sensitivity | **Supported** | fusion flat-to-small-positive on SciFact/NFCorpus/FiQA, positive on RETECO/BRIGHT, while BGE alone falls on all four |
| H7: K50/K60 is a deployable cost frontier | **Conditional, not established** | 40–50% token saving is real; quality retention holds on RETECO/BRIGHT but not on SciFact/NFCorpus/FiQA |
| H8: the frozen SemEval artifact is deterministic | **Supported at artifact level** | 5,190/5,190 replay; 100-question three-read byte identity |
| H9: the live SemEval chain is stable | **Not established** | one live run; 20/26 final-set, 14/26 final-order; live repeats blocked by missing weights |
| H10: deep positives systematically outrank shallow non-gold documents | **Rejected as a universal statement** | domain-macro P(win)=.5526, pair-weighted .5009, query CI [.4970,.5486]; only 4.9% of deep positives enter top-10 |
| H11: depth headroom is sufficient for a depth gain | **Rejected** | NFCorpus oracle +.1120, fusion +.00012; FiQA oracle +.1140, fusion +.00228; SciFact oracle +.0167, fusion +.00070 |
| H12: the depth effect is invariant to first-stage choice | **Rejected** | BM25 vs mxbai: SciFact total +.00064 vs +.00070; NFCorpus +.00768 vs +.00012 (BM25−dense +.00756 [+.00113,+.01384]); FiQA +.01672 vs +.00228 (BM25−dense +.01443 [+.00851,+.02070]) |
| H13: the depth effect is invariant to reranker choice | **Rejected** | On mxbai pools, Qwen totals +.00364 [−.00188,+.00978] (SciFact), +.00135 [−.00319,+.00590] (NFCorpus), +.00430 [+.00112,+.00783] (FiQA); on BM25 pools, +.00940 (ns), +.01016 [+.00403,+.01694], and +.02022 [+.01461,+.02626]. Qwen−BGE scale +.00402 [+.00002,+.00792] on NFCorpus (mxbai), while BGE scale is −.00278 there |
| H14: candidate source and first-stage score can be exchanged by z-normalization | **Rejected** | Final-nDCG 2×2: SciFact D−A −.075192 [−.102649,−.047914], score −.044412, candidate −.030781; NFCorpus −.066473 [−.084175,−.049259], score −.033032, candidate −.033441; FiQA −.170440 [−.193161,−.148726], score −.082411, candidate −.088028. Depth-gain decomposition: candidate +.0087 (ns), +.0122 [+.0047,+.0195], +.0451 [+.0353,+.0554]; score −.0088, −.0046 (ns), −.0307. |
| H15: depth gain is explained by drift in the effective raw fusion weight | **Not supported** | z-fusion keeps standardized λ=1; raw λ_eff changes only 6–16% in top-10 churn; raw fixed-λ depth gains are SciFact +.00057 (CI crosses), NFCorpus +.00420 [+.00120,+.00780], FiQA +.00200 (CI crosses), but λ is in-sample and K30 baselines differ |
| H16: depth gain is explained by first-stage order and candidate separability | **Supported** | fixed FiQA BM25 top-100 set and BGE scores; BGE depth gain falls monotonically +.0353→−.0095 as initial order moves from BM25 to mxbai; recall@30 .381→.482 over all 648 queries (.548→.693 over the 450 evaluable queries) |
| H17: the depth effect is invariant to a second dense retriever | **Rejected; the E5 sign depends on the reranker** | Corrected E5+BGE: SciFact +.0011 [−.0125,+.0166], NFCorpus **−.0158 [−.0244,−.0076]**, FiQA +.0048 [−.0062,+.0155], SciDocs **−.0069 [−.0107,−.0030]**; equal-z E5+BGE is positive only on FiQA (+.0116 [+.0070,+.0162]). On the same E5 pools Qwen gives NFCorpus **+.0054 [+.0007,+.0104]** (Qwen−BGE +.0065 [+.0025,+.0107]), SciDocs **+.0023 [+.0004,+.0044]** (Qwen−BGE +.0014 [−.0007,+.0035], unresolved), SciFact +.0013 (ns), and FiQA +.0100 [+.0049,+.0151] (smaller than BGE +.0116; Qwen−BGE −.0017, ns); the E5 pool therefore has no reranker-independent sign. Absolute E5 level is lower (NFCorpus .3427 vs .3976; SciDocs .1794; FiQA .4499 vs .4866). The earlier positive E5 values were a K30 evaluation bug and are withdrawn. |
| H18: the common-query subset explains the overall BM25−dense difference | **Rejected as a general statement** | FiQA common 68 queries carry 20.6%, BM25-only 84 carry 67.8%; NFCorpus common 122 carry 86.0% |
| H19: the SciDocs contrast follows absolute retrieval quality | **Rejected** | mxbai+BGE .2299 is flat (−.00010 [−.00173,+.00151]) while BM25+BGE .1646 gains +.00153 [+.00005,+.00302]; pure BGE is −.01398 on mxbai candidates but +.00397 on BM25 candidates. The higher-absolute pool has no depth gain. |
| H20: fixed-budget selection can match or exceed K100 | **Partially supported; not established** | Six K40 cells exceed K100, but only FiQA BGE (+.0054 [+.0002,+.0104]) and FiQA Qwen (+.0108 [+.0051,+.0164]) have resolved intervals. Selection alone vs sequential is unresolved (+.0034 [−.0003,+.0071] BGE, +.0026 [−.0001,+.0053] Qwen); K40+E5 remains .0004/.0014 below K100+E5 on FiQA. |
| H21: at fixed head and fixed count, competitor source changes the depth result | **Supported** | Replacing ten mxbai tail competitors with ten BM25 tail competitors hurts in all six cells; five intervals exclude zero (FiQA BGE −.0209, Qwen −.0162; NFCorpus −.0257, −.0103; SciFact Qwen −.0065). |
| H22: the frozen K25 selector transfers to an unseen collection | **Rejected on SciDocs** | K25 .227742 vs K100+E5 .230458, −.002716 [−.004922,−.000525]; also unresolved vs K100 (−.002089 [−.004657,+.000460]) and sequential K25 (−.001886 [−.004635,+.000869]). The FiQA advantage is not universal. |
| H23: adding BM25 support terms to K100 beats K100+E5 | **Not supported** | support20−E5: FiQA +.001182 [−.004202,+.006601], Qwen +.003259 [−.002306,+.009058]; NFCorpus +.000235 [−.003641,+.004302], +.000963 [−.002031,+.003991]; SciFact −.001796 [−.004512,+.000360], −.005534 [−.013073,+.002043]; SciDocs **−.003577 [−.005813,−.001352]**. No positive resolved cell; K25 vs support20 is unresolved in every cell. |

### 9.1 Deep-positive competition

The aggregate curve says that added candidates change nDCG; it does not say whether deep positives are strong. `scripts/deep_positive_competition.py` compares each deep relevant document (dense rank 31–100) with the shallow top-30 pool on the tuned BGE score.

- 1,211 queries; 499 have at least one deep relevant document; 821 deep relevant documents.
- Domain-macro P(deep positive beats a shallow non-gold document) = **.5526**; query mean .5222; pair-weighted .5009; query bootstrap CI [.4970, .5486].
- P(deep positive beats a shallow relevant document) = .3021; P(deep positive beats the shallow 10th BGE score) = .3967.
- Deep positives enter the final top-10 at rate **.0485** (query mean .0518, CI [.0347, .0701]).
- Totals: **37** deep positives enter the top-10 over 35 queries; **329** deep non-gold documents enter at least one top-10; in those full sets **25** shallow positives are displaced over 24 queries. The 499-query deep-positive subset contains **120** entrants and **15** displaced shallow positives, so the two scopes are not interchangeable.
- Per-domain P(win) ranges from .358 (travel) to .660 (hsm); bitcoin .443, monero .455, history .497. Entry rate is zero in bitcoin, cardano, iota, monero, and workplace; highest in hsm (.181).

Deep positives are therefore **not** systematically stronger than shallow non-gold documents. They win about half the pairwise comparisons, clear the shallow boundary about 40% of the time, and enter the top-10 about 5% of the time. The aggregate effect is a competition between a small number of strong deep positives, many high-scoring deep non-gold documents, and the score-scale shift. This is descriptive, not causal: “non-gold” is not “non-relevant,” and the 37/329/25 counts use TRAIN qrels; the 120/15 figures are the 499-query subset.

The extreme-tail audit (`docs/DEEP_HIGH_SCORE_AUDIT_20261213.md`) samples 20 deep non-gold documents that actually entered a full-100 fusion top-10, at most two per domain. Labels are 4 relevant, 8 partial, 8 off-topic. This is a **tail** sample chosen to find failures, not a prevalence estimate; it is also a single AI annotator, not human adjudication.

The follow-up random audit samples 100 of the 329 entering non-gold documents (the parent pool spans 263 queries; the 100 sampled cases cover 96 distinct queries; seed 20261213). Two independent AI annotators saw only query plus a 2,500-character document excerpt; a third pass adjudicated the 10 disagreements. Observed agreement is 90% (Cohen's κ = .824). Final labels are 17 relevant, 58 partial, 25 off-topic: **17% strict relevant** (Wilson 95% 10.9–25.5%) and **75% relevant-or-partial** (65.7–82.5%). Thus the extreme-tail 4/8/8 result is not the population rate: the random entrant pool is mostly topically related, but a quarter is genuinely off-topic. The estimate is model-assisted and truncation-biased toward `partial`; it is conditional on entering the full-100 top-10, not a random sample of all deep candidates. A human two-annotator replication is still required for a benchmark claim.

## 10. What this means for the paper

A paper claiming “more candidates improve reranking” would be contradicted by the flat SciFact/NFCorpus/FiQA results. A paper claiming “calibration replaces depth” would be contradicted by the external transfer table. The defensible paper is an analysis paper:

**Depth gains are dataset-dependent and model-pair-dependent. The stable effect is not depth itself but the interaction between candidate order, score scale, the reranker's treatment of deep non-gold documents, and the first-stage pool. Fusion protects against the reranker's deep-candidate failure; whether depth adds anything depends on the candidate headroom, score distribution, and which documents the first stage already surfaced.**

That is a narrower contribution than the original plan, but it is supported by five main collections, three first-stage retrievers (mxbai, BM25, E5 on SciFact/NFCorpus/FiQA/SciDocs), two rerankers, and a real GPU cost measurement. It also explains why the earlier RETECO-only claims looked stronger than they were.

For SIGIR Short, the contribution would need a sharper predictive diagnostic: given a corpus and a K=30 ranking, can we tell whether K=100 will help before paying for it? The fixed-budget analysis in §4.15 is the first version of that idea: it uses a second retriever to choose which tail documents to rerank, then fuses three signals. Standard truncated three-way RRF at K25 exceeds K100+E5 only on FiQA. The fixed-head exact oracle adds only +.0006–.0043 nDCG, far below the earlier Greedy Oracle's +.0042–.0082. A learned relevance selector did not beat RRF, so the report does not claim a deployable selector; an end-to-end cost measurement that includes the second retriever is still needed.

The honest paper at this stage is still an analysis plus a prototype: the stable finding is that first-stage candidate composition, not depth alone, determines whether extra reranking helps, and that a fixed budget can be spent more selectively. A method paper needs the selector to beat the same-information K100 baseline with a resolved interval, ideally on held-out datasets.

## 11. Limitations

- RETECO and BRIGHT are reused, not blind. SciFact, NFCorpus, and FiQA are external analysis checks; SciFact/NFCorpus are small (300/323 queries), FiQA is larger but binary and public. SciDocs and ArguAna are later directional checks, not replications of the original protocol.
- BEIR relevance is binary for SciFact/FiQA and graded for NFCorpus; RETECO/BRIGHT use graded qrels. nDCG@10 is not directly comparable in absolute value across datasets.
- The external runs use the public BGE-M3 checkpoint, while RETECO/BRIGHT use the frozen tuned checkpoint. The transfer test is therefore a checkpoint-and-dataset transfer, not a clean dataset-only transfer.
- The λ grid is 0–3 step .05. The oracle λ is an in-sample upper bound and is not deployable.
- The external intervals are paired query bootstrap, not domain-cluster bootstrap. Domain-level uncertainty is not estimated for SciFact/NFCorpus/FiQA.
- SciFact/NFCorpus/FiQA primary retrieval uses mxbai dense top-100; SciDocs adds the same mxbai/BM25 contrast but only with BGE, and its low absolute nDCG makes it a directional check. The model-pair checks use a single BM25 configuration (k1=0.9, b=0.4, no tuning), a single Qwen3-Reranker-0.6B model on two candidate-pool families (official yes/no logits, 1,024-token truncation, batch 2), and one second dense retriever (E5-large-v2, SciFact/NFCorpus/FiQA/SciDocs). The controlled-order sweep is FiQA-only; ArguAna has only mxbai+BGE, with no Qwen, BM25-pool contrast, or 2×2. These are stress tests, not an exhaustive retriever/reranker sweep; another BM25 configuration, hybrid retrieval, other dense retrievers, and other reranker sizes remain untested.
- No qrels enter representation, BGE scoring, or the per-query ranking; qrels are used only for out-of-fold λ selection and evaluation. SciFact/NFCorpus/FiQA are public benchmarks and may be in the pretraining data of mxbai/BGE. This is a contamination caveat, not a measured effect.
- The GPU timing uses 100 RETECO queries, five interleaved repeats, one window, batch 8; long-document multi-window scoring and full-system latency are not measured. The shared GPU adds scheduling variance, so medians are reported with ranges.
- The 100-case random audit uses two AI annotators, not humans, and 2,500-character excerpts; truncation biases toward `partial`. It is conditional on entering the full-100 top-10 and does not estimate the prevalence of off-topic documents among all deep candidates. A human two-annotator replication is still required for a benchmark claim.
- The SemEval live chain cannot be repeated without the missing Qwen weights. The 26-topic L2 numbers are one run, not a distribution.
- The frozen SemEval result is a DEV result. Test predictions must wait until the 2027-01-10 window.

- Third-phase M1/M3/M4/M2 experiments are offline diagnostics on three datasets and two rerankers, not an independent-collection validation; M2's candidate protocols are not open-corpus dense top-100 runs. The four restricted BM25-pool probes (Quora, NQ, DBPedia-Entity, Climate-FEVER) remain restricted BM25-pool probes. CQADupStack's official per-domain data (12 domains, 457,199 documents, 13,145 queries) and full-corpus pipeline were prepared and uploaded, but no CQADupStack scores were computed or evaluated in this phase.

## 12. Reproduce

All commands assume the repository root and a CUDA machine. On the server, the venv is `/homeC/wujiaheng/RETECO/.venv` and the model root is `/homeC/wujiaheng/RETECO/models`. Relative output paths below are the canonical artifacts.

```bash
# Public-BGE depth runs on BEIR (frozen dense pool inside the script)
PYTHONUTF8=1 python scripts/external_depth_calibration.py   --zip incoming/scifact.zip --work experiments/_official_scifact_work   --out results/analysis/scifact_official_depth_20261213.json.gz   --dense-model models/mxbai-embed-large-v1 --ce-model models/bge-reranker-v2-m3   --max-queries 300 --dense-topk 100 --lambdas 0,0.05,3 --fp16

PYTHONUTF8=1 python scripts/external_depth_calibration.py   --zip incoming/nfcorpus.zip --work experiments/_official_nfcorpus_work   --out results/analysis/nfcorpus_official_depth_20261213.json.gz   --dense-model models/mxbai-embed-large-v1 --ce-model models/bge-reranker-v2-m3   --max-queries 323 --dense-topk 100 --lambdas 0,0.05,3 --fp16

# Tuned-BGE scores on the same frozen pool (fold-0 trainable snapshot)
PYTHONUTF8=1 python scripts/external_tuned_bge_depth.py   --zip incoming/scifact.zip --work experiments/_official_scifact_tuned_work   --dense-report results/analysis/scifact_official_depth_20261213.json.gz   --model models/bge-reranker-v2-m3   --trainable-snapshot experiments/native-crossfit-20261203/fold0/results/ce_ft/crossfit/epoch1-trainable.safetensors   --out results/analysis/scifact_tuned_bge_official_20261213.json.gz   --single-window --max-length 512

PYTHONUTF8=1 python scripts/external_tuned_bge_depth.py   --zip incoming/nfcorpus.zip --work experiments/_official_nfcorpus_tuned_work   --dense-report results/analysis/nfcorpus_official_depth_20261213.json.gz   --model models/bge-reranker-v2-m3   --trainable-snapshot experiments/native-crossfit-20261203/fold0/results/ce_ft/crossfit/epoch1-trainable.safetensors   --out results/analysis/nfcorpus_tuned_bge_official_20261213.json.gz   --single-window --max-length 512

# Third-phase mechanism, width, M2, and CQADupStack preparation commands
PYTHONUTF8=1 python scripts/truncation_mechanism.py --out results/analysis/truncation_mechanism_20261216.json.gz
PYTHONUTF8=1 python scripts/mechanism_experiments.py --out results/analysis/mechanism_experiments_20261216.json.gz
PYTHONUTF8=1 python scripts/stage1_width_controls.py --out results/analysis/stage1_width_controls_20261216.json.gz
PYTHONUTF8=1 python scripts/m2_protocol_controls.py --evaluate --datasets scifact,nfcorpus,fiqa --scores-dir results/analysis/m2_scores --out results/analysis/m2_protocol_controls_20261216.json.gz
PYTHONUTF8=1 python scripts/cqadupstack_prepare.py --root experiments/cqadupstack --keep-raw
PYTHONUTF8=1 python scripts/cqadupstack_pipeline.py --prepared experiments/cqadupstack --work experiments/cqadupstack_work --out results/analysis/cqadupstack_pipeline
# Canonical official-gain summary and Markdown tables
PYTHONUTF8=1 python scripts/render_external_tables.py

# Official-gain headroom diagnostic
PYTHONUTF8=1 python scripts/headroom_diagnostic.py   --out results/analysis/headroom_diagnostic_20261213.json

# Deep-positive competition
PYTHONUTF8=1 python scripts/deep_positive_competition.py   --out results/analysis/deep_positive_competition_20261213.json.gz

# Cross-retriever provenance and query strata
PYTHONUTF8=1 python scripts/cross_retriever_provenance.py --dataset fiqa --out results/analysis/cross_retriever_provenance_fiqa_20261214.json --csv results/analysis/cross_retriever_provenance_fiqa_20261214.csv
PYTHONUTF8=1 python scripts/depth_query_strata.py --dataset fiqa --out results/analysis/depth_query_strata_fiqa_20261214.json
PYTHONUTF8=1 python scripts/cross_depth_interaction.py --cross results/analysis/cross_depth_scifact_20261214.json --cross results/analysis/cross_depth_nfcorpus_20261214.json --cross results/analysis/cross_depth_fiqa_20261214.json --out results/analysis/cross_depth_interaction_20261214.json
PYTHONUTF8=1 python scripts/cross_retriever_provenance_multi.py --dataset scifact --out results/analysis/cross_retriever_provenance_multi_scifact_20261214.json
PYTHONUTF8=1 python scripts/cross_retriever_provenance_multi.py --dataset nfcorpus --out results/analysis/cross_retriever_provenance_multi_nfcorpus_20261214.json
PYTHONUTF8=1 python scripts/cross_retriever_provenance_multi.py --dataset fiqa --out results/analysis/cross_retriever_provenance_multi_fiqa_20261214.json
PYTHONUTF8=1 python scripts/e5_provenance_stats.py
PYTHONUTF8=1 python scripts/separability_multiplicity.py
PYTHONUTF8=1 python scripts/test_depth_consistency.py --out results/analysis/test_depth_consistency_20261214.json
PYTHONUTF8=1 python scripts/test_full_pipeline.py
PYTHONUTF8=1 python scripts/constructed_competition.py --dataset fiqa --dense-report results/analysis/fiqa_untouched_20261213.json.gz --bm25-report results/analysis/bm25_fiqa_v2_20261213.json.gz --out results/analysis/constructed_competition_fiqa_20261214.json
PYTHONUTF8=1 python scripts/constructed_competition.py --dataset nfcorpus --dense-report results/analysis/nfcorpus_official_depth_20261213.json.gz --bm25-report results/analysis/bm25_nfcorpus_v2_20261213.json.gz --out results/analysis/constructed_competition_nfcorpus_20261214.json
PYTHONUTF8=1 python scripts/constructed_competition.py --dataset scifact --dense-report results/analysis/scifact_official_depth_20261213.json.gz --bm25-report results/analysis/bm25_scifact_v2_20261213.json.gz --out results/analysis/constructed_competition_scifact_20261214.json
PYTHONUTF8=1 python scripts/cross_dataset_multiplicity.py

# Fixed-candidate first-stage ordering (FiQA; same BM25 top-100, pure BGE/Qwen reranker)
PYTHONUTF8=1 python scripts/controlled_candidate_order.py --dataset fiqa --data /homeC/wujiaheng/RETECO/work/fiqa/fiqa --dense-model /homeC/wujiaheng/RETECO/models/mxbai-embed-large-v1 --report-dir results/analysis --out results/analysis/controlled_fiqa_mxbai_all_20261214.json --device cuda:0

# Second dense retriever: E5-large-v2 top-100 + BGE-M3.
# Each retrieval run writes an immutable raw cache; reanalyze_e5.py then applies
# the corrected prefix-restricted K30 evaluation (rerank only docs[0:30]).
PYTHONUTF8=1 python scripts/e5_depth_transfer.py --dataset scifact --zip /homeC/wujiaheng/RETECO/incoming/scifact.zip --e5 /homeC/wujiaheng/RETECO/models/e5-large-v2 --bge /homeC/wujiaheng/RETECO/models/bge-reranker-v2-m3 --out results/analysis/e5_scifact_20261214.json.gz --batch 16 --device cuda:0
PYTHONUTF8=1 python scripts/reanalyze_e5.py --dataset scifact --input results/analysis/e5_scifact_20261214.json.gz --out results/analysis/e5_scifact_fixed_20261214.json.gz --summary-out results/analysis/e5_scifact_fixed_summary_20261214.json
PYTHONUTF8=1 python scripts/e5_depth_transfer.py --dataset nfcorpus --zip /homeC/wujiaheng/RETECO/incoming/nfcorpus.zip --e5 /homeC/wujiaheng/RETECO/models/e5-large-v2 --bge /homeC/wujiaheng/RETECO/models/bge-reranker-v2-m3 --out results/analysis/e5_nfcorpus_20261214.json.gz --batch 16 --device cuda:1
PYTHONUTF8=1 python scripts/reanalyze_e5.py --dataset nfcorpus --input results/analysis/e5_nfcorpus_20261214.json.gz --out results/analysis/e5_nfcorpus_fixed_20261214.json.gz --summary-out results/analysis/e5_nfcorpus_fixed_summary_20261214.json
PYTHONUTF8=1 python scripts/e5_depth_transfer.py --dataset scidocs --zip /homeC/wujiaheng/RETECO/incoming/scidocs.zip --e5 /homeC/wujiaheng/RETECO/models/e5-large-v2 --bge /homeC/wujiaheng/RETECO/models/bge-reranker-v2-m3 --out results/analysis/e5_scidocs_20261214.json.gz --batch 16 --device cuda:3
PYTHONUTF8=1 python scripts/reanalyze_e5.py --dataset scidocs --input results/analysis/e5_scidocs_20261214.json.gz --out results/analysis/e5_scidocs_fixed_20261214.json.gz --summary-out results/analysis/e5_scidocs_fixed_summary_20261214.json
PYTHONUTF8=1 python scripts/e5_depth_transfer.py --dataset fiqa --data /homeC/wujiaheng/RETECO/work/fiqa/fiqa --e5 /homeC/wujiaheng/RETECO/models/e5-large-v2 --bge /homeC/wujiaheng/RETECO/models/bge-reranker-v2-m3 --out results/analysis/e5_fiqa_20261214.json.gz --batch 16 --device cuda:2
PYTHONUTF8=1 python scripts/reanalyze_e5.py --dataset fiqa --input results/analysis/e5_fiqa_20261214.json.gz --out results/analysis/e5_fiqa_fixed_20261214.json.gz --summary-out results/analysis/e5_fiqa_fixed_summary_20261214.json

# SciDocs mxbai vs BM25, same public BGE-M3 (1,000 queries, 25,657 docs).
# The full per-query rows are retained on the analysis server; the summary is committed.
PYTHONUTF8=1 CUDA_VISIBLE_DEVICES=1 python scripts/scidocs_bm25_mxbai.py --zip /homeC/wujiaheng/RETECO/incoming/scidocs.zip --work /homeC/wujiaheng/RETECO/work/scidocs_compare_work --out /homeC/wujiaheng/RETECO/work/timing_20261213/scidocs_bm25_mxbai_20261214.json --summary-out results/analysis/scidocs_bm25_mxbai_20261214.json --dense-model /homeC/wujiaheng/RETECO/models/mxbai-embed-large-v1 --bge /homeC/wujiaheng/RETECO/models/bge-reranker-v2-m3 --device cuda:1 --batch 64 --max-length 512

# Qwen3-Reranker-0.6B on the corrected E5 pools
PYTHONUTF8=1 python scripts/qwen_reranker_depth.py --report results/analysis/e5_scifact_fixed_20261214.json.gz --zip /homeC/wujiaheng/RETECO/incoming/scifact.zip --work qwen_scifact_full_work --model /homeC/wujiaheng/RETECO/models/qwen3-reranker-0.6b --out results/analysis/qwen_e5_scifact_20261214.json.gz --device cuda:3 --batch 2 --max-length 1024
PYTHONUTF8=1 python scripts/qwen_reranker_depth.py --report results/analysis/e5_nfcorpus_fixed_20261214.json.gz --zip /homeC/wujiaheng/RETECO/incoming/nfcorpus.zip --work qwen_nfcorpus_full_work --model /homeC/wujiaheng/RETECO/models/qwen3-reranker-0.6b --out results/analysis/qwen_e5_nfcorpus_20261214.json.gz --device cuda:2 --batch 2 --max-length 1024
PYTHONUTF8=1 python scripts/qwen_reranker_depth.py --report results/analysis/e5_scidocs_fixed_20261214.json.gz --zip /homeC/wujiaheng/RETECO/incoming/scidocs.zip --work qwen_scidocs_full_work --model /homeC/wujiaheng/RETECO/models/qwen3-reranker-0.6b --out results/analysis/qwen_e5_scidocs_20261214.json.gz --device cuda:3 --batch 2 --max-length 1024
PYTHONUTF8=1 python scripts/qwen_reranker_depth.py --report results/analysis/e5_fiqa_fixed_20261214.json.gz --data /homeC/wujiaheng/RETECO/work/fiqa/fiqa --work qwen_fiqa_full_work --model /homeC/wujiaheng/RETECO/models/qwen3-reranker-0.6b --out results/analysis/qwen_e5_fiqa_20261214.json.gz --device cuda:0 --batch 2 --max-length 1024

# Qwen-on-E5 paired analyses (dataset override is needed for raw caches made
# before the Qwen script read summary.dataset)
PYTHONUTF8=1 python scripts/analyze_qwen_transfer.py --qwen results/analysis/qwen_e5_scifact_20261214.json.gz --baseline results/analysis/e5_scifact_fixed_20261214.json.gz --dataset scifact --out results/analysis/qwen_e5_scifact_analysis_20261214.json
PYTHONUTF8=1 python scripts/analyze_qwen_transfer.py --qwen results/analysis/qwen_e5_nfcorpus_20261214.json.gz --baseline results/analysis/e5_nfcorpus_fixed_20261214.json.gz --dataset nfcorpus --out results/analysis/qwen_e5_nfcorpus_analysis_20261214.json
PYTHONUTF8=1 python scripts/analyze_qwen_transfer.py --qwen results/analysis/qwen_e5_scidocs_20261214.json.gz --baseline results/analysis/e5_scidocs_fixed_20261214.json.gz --dataset scidocs --out results/analysis/qwen_e5_scidocs_analysis_20261214.json
PYTHONUTF8=1 python scripts/analyze_qwen_transfer.py --qwen results/analysis/qwen_e5_fiqa_20261214.json.gz --baseline results/analysis/e5_fiqa_fixed_20261214.json.gz --dataset fiqa --out results/analysis/qwen_e5_fiqa_analysis_20261214.json

# GPU timing (server; 100 queries, five interleaved repeats)
PYTHONUTF8=1 python scripts/ce_depth_timing.py   --rows results/analysis/deep_cutoff_bge_base_20261213.json.gz   --data /homeC/wujiaheng/RETECO/data/track1_tempo   --model /homeC/wujiaheng/RETECO/models/bge-reranker-v2-m3   --out results/analysis/ce_depth_timing_3090_20261213.json   --queries 100 --ks 30,50,60,75,100 --batch 8 --repeats 5 --max-length 512 --fp16

# FiQA untouched evaluation (server; repo script)
PYTHONUTF8=1 python scripts/fiqa_untouched_eval.py   --data /homeC/wujiaheng/RETECO/work/fiqa/fiqa   --dense-model /homeC/wujiaheng/RETECO/models/mxbai-embed-large-v1   --reranker /homeC/wujiaheng/RETECO/models/bge-reranker-v2-m3   --out results/analysis/fiqa_untouched_20261213.json.gz   --batch 64 --score-batch 8

# FiQA official-gain analysis (full qrels, 2x2, oracle/recall)
PYTHONUTF8=1 python scripts/analyze_fiqa_official.py   --report results/analysis/fiqa_untouched_20261213.json.gz   --qrels D:/RETECO/data/fiqa/qrels/test.tsv   --out results/analysis/fiqa_official_analysis_20261213.json

# BM25 first-stage rerun on the BEIR collections (same public BGE-M3)
PYTHONUTF8=1 python scripts/bm25_depth_transfer.py   --dataset scifact --zip ../experiments/second-retriever-scifact-20261203/scifact.zip --work /tmp/bm25_scifact_work   --model ../models/bge-reranker-v2-m3   --out results/analysis/bm25_scifact_v2_20261213.json.gz --batch 16
PYTHONUTF8=1 python scripts/bm25_depth_transfer.py   --dataset nfcorpus --zip ../experiments/source-corroboration-nfcorpus-20261203/nfcorpus.zip --work /tmp/bm25_nfcorpus_work   --model ../models/bge-reranker-v2-m3   --out results/analysis/bm25_nfcorpus_v2_20261213.json.gz --batch 16
PYTHONUTF8=1 python scripts/bm25_depth_transfer.py   --dataset fiqa --data /homeC/wujiaheng/RETECO/work/fiqa/fiqa   --model ../models/bge-reranker-v2-m3   --out results/analysis/bm25_fiqa_v2_20261213.json.gz --batch 16

# BM25 vs dense paired analysis
PYTHONUTF8=1 python scripts/analyze_bm25_transfer.py   --out results/analysis/bm25_depth_analysis_v5_20261213.json   --pair results/analysis/bm25_scifact_v2_20261213.json.gz results/analysis/scifact_official_depth_20261213.json.gz   --pair results/analysis/bm25_nfcorpus_v2_20261213.json.gz results/analysis/nfcorpus_official_depth_20261213.json.gz   --pair results/analysis/bm25_fiqa_v2_20261213.json.gz results/analysis/fiqa_untouched_20261213.json.gz

# Qwen3-Reranker-0.6B on frozen mxbai pools (server; 1024-token truncation)
PYTHONUTF8=1 python scripts/qwen_reranker_depth.py   --report results/analysis/scifact_official_depth_20261213.json.gz --zip ../experiments/second-retriever-scifact-20261203/scifact.zip   --work experiments/_qwen_scifact_work --model ../models/qwen3-reranker-0.6b   --out results/analysis/qwen_scifact_20261213.json.gz --batch 2 --max-length 1024
PYTHONUTF8=1 python scripts/qwen_reranker_depth.py   --report results/analysis/nfcorpus_official_depth_20261213.json.gz --zip ../experiments/source-corroboration-nfcorpus-20261203/nfcorpus.zip   --work experiments/_qwen_nfcorpus_work --model ../models/qwen3-reranker-0.6b   --out results/analysis/qwen_nfcorpus_20261213.json.gz --batch 2 --max-length 1024
PYTHONUTF8=1 python scripts/qwen_reranker_depth.py   --report results/analysis/fiqa_untouched_20261213.json.gz --data /homeC/wujiaheng/RETECO/work/fiqa/fiqa   --model ../models/qwen3-reranker-0.6b   --out results/analysis/qwen_fiqa_20261213.json.gz --batch 2 --max-length 1024

# Qwen3-Reranker-0.6B on BM25 top-100 pools
PYTHONUTF8=1 python scripts/qwen_reranker_depth.py   --report results/analysis/bm25_scifact_v2_20261213.json.gz --zip ../experiments/second-retriever-scifact-20261203/scifact.zip   --work experiments/_qwen_bm25_scifact_work --model ../models/qwen3-reranker-0.6b   --out results/analysis/qwen_bm25_scifact_20261213.json.gz --batch 2 --max-length 1024
PYTHONUTF8=1 python scripts/qwen_reranker_depth.py   --report results/analysis/bm25_nfcorpus_v2_20261213.json.gz --zip ../experiments/source-corroboration-nfcorpus-20261203/nfcorpus.zip   --work experiments/_qwen_bm25_nfcorpus_work --model ../models/qwen3-reranker-0.6b   --out results/analysis/qwen_bm25_nfcorpus_20261213.json.gz --batch 2 --max-length 1024
PYTHONUTF8=1 python scripts/qwen_reranker_depth.py   --report results/analysis/bm25_fiqa_v2_20261213.json.gz --data /homeC/wujiaheng/RETECO/work/fiqa/fiqa   --model ../models/qwen3-reranker-0.6b   --out results/analysis/qwen_bm25_fiqa_20261213.json.gz --batch 2 --max-length 1024

# Qwen vs BGE paired analysis
PYTHONUTF8=1 python scripts/analyze_qwen_transfer.py   --qwen results/analysis/qwen_scifact_20261213.json.gz   --baseline results/analysis/scifact_official_depth_20261213.json.gz   --out results/analysis/qwen_scifact_analysis_20261213.json
PYTHONUTF8=1 python scripts/analyze_qwen_transfer.py   --qwen results/analysis/qwen_nfcorpus_20261213.json.gz   --baseline results/analysis/nfcorpus_official_depth_20261213.json.gz   --out results/analysis/qwen_nfcorpus_analysis_20261213.json
PYTHONUTF8=1 python scripts/analyze_qwen_transfer.py   --qwen results/analysis/qwen_fiqa_20261213.json.gz   --baseline results/analysis/fiqa_untouched_20261213.json.gz   --out results/analysis/qwen_fiqa_analysis_20261213.json
PYTHONUTF8=1 python scripts/analyze_qwen_transfer.py   --qwen results/analysis/qwen_bm25_scifact_20261213.json.gz   --baseline results/analysis/bm25_scifact_v2_20261213.json.gz   --out results/analysis/qwen_bm25_scifact_analysis_20261213.json
PYTHONUTF8=1 python scripts/analyze_qwen_transfer.py   --qwen results/analysis/qwen_bm25_nfcorpus_20261213.json.gz   --baseline results/analysis/bm25_nfcorpus_v2_20261213.json.gz   --out results/analysis/qwen_bm25_nfcorpus_analysis_20261213.json
PYTHONUTF8=1 python scripts/analyze_qwen_transfer.py   --qwen results/analysis/qwen_bm25_fiqa_20261213.json.gz   --baseline results/analysis/bm25_fiqa_v2_20261213.json.gz   --out results/analysis/qwen_bm25_fiqa_analysis_20261213.json

# Candidate-source x first-stage-score 2x2 (BGE fixed; BGE read from each source report, missing=0)
PYTHONUTF8=1 python scripts/cross_candidate_score.py   --dataset scifact --dense-report results/analysis/scifact_official_depth_20261213.json.gz   --bm25-report results/analysis/bm25_scifact_v2_20261213.json.gz   --zip ../experiments/second-retriever-scifact-20261203/scifact.zip   --dense-model ../models/mxbai-embed-large-v1   --out results/analysis/cross_scifact_fixed_20261213.json.gz
PYTHONUTF8=1 python scripts/cross_candidate_score.py   --dataset nfcorpus --dense-report results/analysis/nfcorpus_official_depth_20261213.json.gz   --bm25-report results/analysis/bm25_nfcorpus_v2_20261213.json.gz   --zip ../experiments/source-corroboration-nfcorpus-20261203/nfcorpus.zip   --dense-model ../models/mxbai-embed-large-v1   --out results/analysis/cross_nfcorpus_fixed_20261213.json.gz
PYTHONUTF8=1 python scripts/cross_candidate_score.py   --dataset fiqa --dense-report results/analysis/fiqa_untouched_20261213.json.gz   --bm25-report results/analysis/bm25_fiqa_v2_20261213.json.gz   --data /homeC/wujiaheng/RETECO/work/fiqa/fiqa   --dense-model ../models/mxbai-embed-large-v1   --out results/analysis/cross_fiqa_fixed_20261214.json.gz

# Depth-gain decomposition of the same 2x2 (diagonal checks must all be zero)
PYTHONUTF8=1 python scripts/cross_depth_effects.py   --cross results/analysis/cross_scifact_fixed_20261213.json.gz   --standard-dense results/analysis/scifact_official_depth_20261213.json.gz   --standard-bm25 results/analysis/bm25_scifact_v2_20261213.json.gz   --out results/analysis/cross_depth_scifact_20261214.json
PYTHONUTF8=1 python scripts/cross_depth_effects.py   --cross results/analysis/cross_nfcorpus_fixed_20261213.json.gz   --standard-dense results/analysis/nfcorpus_official_depth_20261213.json.gz   --standard-bm25 results/analysis/bm25_nfcorpus_v2_20261213.json.gz   --out results/analysis/cross_depth_nfcorpus_20261214.json
PYTHONUTF8=1 python scripts/cross_depth_effects.py   --cross results/analysis/cross_fiqa_fixed_20261214.json.gz   --standard-dense results/analysis/fiqa_official_analysis_20261213.json   --standard-bm25 results/analysis/bm25_fiqa_v2_20261213.json.gz   --out results/analysis/cross_depth_fiqa_20261214.json

# Effective raw-weight diagnostic (in-sample)
PYTHONUTF8=1 python scripts/lambda_eff_analysis.py   --out results/analysis/lambda_eff_dense_v4_20261214.json   --reports scifact=results/analysis/scifact_official_depth_20261213.json.gz:results/analysis/bm25_scifact_v2_20261213.json.gz:../experiments/second-retriever-scifact-20261203/scifact.zip nfcorpus=results/analysis/nfcorpus_official_depth_20261213.json.gz:results/analysis/bm25_nfcorpus_v2_20261213.json.gz:../experiments/source-corroboration-nfcorpus-20261203/nfcorpus.zip fiqa=results/analysis/fiqa_untouched_20261213.json.gz:results/analysis/bm25_fiqa_v2_20261213.json.gz:/homeC/wujiaheng/RETECO/work/fiqa/fiqa
PYTHONUTF8=1 python scripts/fiqa_separability.py

# Full-qrels audit (FiQA is expected to fail on the two dense caches)
PYTHONUTF8=1 python scripts/audit_full_qrels.py --dataset fiqa --cache-dir results/analysis --qrels D:/RETECO/data/fiqa/qrels/test.tsv --out results/analysis/qrels_audit_fiqa_20261214.json
PYTHONUTF8=1 python scripts/audit_full_qrels.py --dataset scifact --cache-dir results/analysis --qrels ../experiments/second-retriever-scifact-20261203/scifact.zip::scifact/qrels/test.tsv --out results/analysis/qrels_audit_scifact_20261214.json
PYTHONUTF8=1 python scripts/audit_full_qrels.py --dataset nfcorpus --cache-dir results/analysis --qrels ../experiments/source-corroboration-nfcorpus-20261203/nfcorpus.zip::nfcorpus/qrels/test.tsv --out results/analysis/qrels_audit_nfcorpus_20261214.json

# Metric identity checks
PYTHONUTF8=1 python scripts/test_metric_identities.py --dir results/analysis --out results/analysis/metric_identities_20261214.json

# Controlled tail competition (fixed mxbai head, fixed count, labels only for exclusion)
PYTHONUTF8=1 python scripts/controlled_tail_competition.py --dataset fiqa --dense-report results/analysis/fiqa_untouched_20261213.json.gz --bm25-report results/analysis/bm25_fiqa_v2_20261213.json.gz --qwen-dense-report results/analysis/qwen_fiqa_20261213.json.gz --qwen-bm25-report results/analysis/qwen_bm25_fiqa_20261213.json.gz --out results/analysis/controlled_tail_fiqa_20261214.json
PYTHONUTF8=1 python scripts/controlled_tail_competition.py --dataset nfcorpus --dense-report results/analysis/nfcorpus_official_depth_20261213.json.gz --bm25-report results/analysis/bm25_nfcorpus_v2_20261213.json.gz --qwen-dense-report results/analysis/qwen_nfcorpus_20261213.json.gz --qwen-bm25-report results/analysis/qwen_bm25_nfcorpus_20261213.json.gz --out results/analysis/controlled_tail_nfcorpus_20261214.json
PYTHONUTF8=1 python scripts/controlled_tail_competition.py --dataset scifact --dense-report results/analysis/scifact_official_depth_20261213.json.gz --bm25-report results/analysis/bm25_scifact_v2_20261213.json.gz --qwen-dense-report results/analysis/qwen_scifact_20261213.json.gz --qwen-bm25-report results/analysis/qwen_bm25_scifact_20261213.json.gz --out results/analysis/controlled_tail_scifact_20261214.json

# Selective K40 expansion and its ablation
PYTHONUTF8=1 python scripts/selective_expansion.py --dataset fiqa --dense-report results/analysis/fiqa_untouched_20261213.json.gz --e5-report results/analysis/e5_fiqa_fixed_20261214.json.gz --qwen-report results/analysis/qwen_fiqa_20261213.json.gz --out results/analysis/selective_expansion_fiqa_20261214.json
PYTHONUTF8=1 python scripts/selective_expansion.py --dataset nfcorpus --dense-report results/analysis/nfcorpus_official_depth_20261213.json.gz --e5-report results/analysis/e5_nfcorpus_fixed_20261214.json.gz --qwen-report results/analysis/qwen_nfcorpus_20261213.json.gz --out results/analysis/selective_expansion_nfcorpus_20261214.json
PYTHONUTF8=1 python scripts/selective_expansion.py --dataset scifact --dense-report results/analysis/scifact_official_depth_20261213.json.gz --e5-report results/analysis/e5_scifact_fixed_20261214.json.gz --qwen-report results/analysis/qwen_scifact_20261213.json.gz --out results/analysis/selective_expansion_scifact_20261214.json
PYTHONUTF8=1 python scripts/support_fusion_ablation.py --inputs results/analysis/selective_expansion_fiqa_20261214.json results/analysis/selective_expansion_nfcorpus_20261214.json results/analysis/selective_expansion_scifact_20261214.json --out results/analysis/support_fusion_ablation_20261214.json

# SciDocs frozen global K25 (server run with --skip-bootstrap; local bootstrap analysis)
PYTHONUTF8=1 python scripts/scidocs_global_selection.py --mxbai-report /homeC/wujiaheng/RETECO/work/timing_20261213/scidocs_bm25_mxbai_20261214.json --e5-report /homeC/wujiaheng/RETECO/work/timing_20261213/e5_scidocs_fixed_20261214.json.gz --qrels /homeC/wujiaheng/RETECO/incoming/scidocs.zip::scidocs/qrels/test.tsv --skip-bootstrap --out /homeC/wujiaheng/RETECO/work/timing_20261213/scidocs_global_selection_20261214.json
PYTHONUTF8=1 python scripts/analyze_scidocs_global_selection.py --input results/analysis/scidocs_global_selection_raw_20261214.json --out results/analysis/scidocs_global_selection_20261214.json --out-rows results/analysis/scidocs_global_selection_rows_20261214.json.gz

# ArguAna candidates (server: BM25/mxbai/E5 top-100, BGE on mxbai top-100), then local K25 replay
PYTHONUTF8=1 python scripts/arguana_candidates.py --zip /homeC/wujiaheng/RETECO/incoming/arguana.zip --mxbai /homeC/wujiaheng/RETECO/models/mxbai-embed-large-v1 --e5 /homeC/wujiaheng/RETECO/models/e5-large-v2 --bge /homeC/wujiaheng/RETECO/models/bge-reranker-v2-m3 --device cuda:0 --dense-batch 24 --ce-batch 24 --out-dir /homeC/wujiaheng/RETECO/work/timing_20261213
PYTHONUTF8=1 python scripts/scidocs_global_selection.py --mxbai-report /c/RETECO_offload_tmp/arguana/arguana_mxbai_report_20261214.json --e5-report /c/RETECO_offload_tmp/arguana/arguana_e5_report_20261214.json --qrels /c/RETECO_offload_tmp/arguana/test.tsv --dataset arguana --out /c/RETECO_offload_tmp/arguana/arguana_selection.json
PYTHONUTF8=1 python scripts/analyze_scidocs_global_selection.py --input /c/RETECO_offload_tmp/arguana/arguana_selection.json --out results/analysis/arguana_global_selection_20261214.json --out-rows results/analysis/arguana_global_selection_rows_20261214.json.gz

# K100 three-way support baselines on the three primary collections
PYTHONUTF8=1 python scripts/three_way_k100_baseline.py --dataset fiqa --dense-report results/analysis/fiqa_untouched_20261213.json.gz --e5-report results/analysis/e5_fiqa_fixed_20261214.json.gz --bm25-report results/analysis/bm25_fiqa_v2_20261213.json.gz --qwen-report results/analysis/qwen_fiqa_20261213.json.gz --k25-report results/analysis/global_candidate_selection_fiqa_20261214.json --out results/analysis/three_way_k100_fiqa_20261214.json
PYTHONUTF8=1 python scripts/three_way_k100_baseline.py --dataset nfcorpus --dense-report results/analysis/nfcorpus_official_depth_20261213.json.gz --e5-report results/analysis/e5_nfcorpus_fixed_20261214.json.gz --bm25-report results/analysis/bm25_nfcorpus_v2_20261213.json.gz --qwen-report results/analysis/qwen_nfcorpus_20261213.json.gz --k25-report results/analysis/global_candidate_selection_nfcorpus_20261214.json --out results/analysis/three_way_k100_nfcorpus_20261214.json
PYTHONUTF8=1 python scripts/three_way_k100_baseline.py --dataset scifact --dense-report results/analysis/scifact_official_depth_20261213.json.gz --e5-report results/analysis/e5_scifact_fixed_20261214.json.gz --bm25-report results/analysis/bm25_scifact_v2_20261213.json.gz --qwen-report results/analysis/qwen_scifact_20261213.json.gz --k25-report results/analysis/global_candidate_selection_scifact_20261214.json --out results/analysis/three_way_k100_scifact_20261214.json

# Label-oracle upper bound (qrels used only in the oracle arm)
PYTHONUTF8=1 python scripts/expansion_oracle.py --dataset fiqa --dense-report results/analysis/fiqa_untouched_20261213.json.gz --e5-report results/analysis/e5_fiqa_fixed_20261214.json.gz --bm25-report results/analysis/bm25_fiqa_v2_20261213.json.gz --qwen-report results/analysis/qwen_fiqa_20261213.json.gz --out results/analysis/expansion_oracle_fiqa_20261214.json
PYTHONUTF8=1 python scripts/expansion_oracle.py --dataset nfcorpus --dense-report results/analysis/nfcorpus_official_depth_20261213.json.gz --e5-report results/analysis/e5_nfcorpus_fixed_20261214.json.gz --bm25-report results/analysis/bm25_nfcorpus_v2_20261213.json.gz --qwen-report results/analysis/qwen_nfcorpus_20261213.json.gz --out results/analysis/expansion_oracle_nfcorpus_20261214.json
PYTHONUTF8=1 python scripts/expansion_oracle.py --dataset scifact --dense-report results/analysis/scifact_official_depth_20261213.json.gz --e5-report results/analysis/e5_scifact_fixed_20261214.json.gz --bm25-report results/analysis/bm25_scifact_v2_20261213.json.gz --qwen-report results/analysis/qwen_scifact_20261213.json.gz --out results/analysis/expansion_oracle_scifact_20261214.json

# Random two-annotator audit (sample and agreement)
PYTHONUTF8=1 python scripts/sample_deep_audit.py
PYTHONUTF8=1 python scripts/summarize_deep_audit.py   --out results/analysis/deep_audit_agreement_20261213.json

# Paired K75-vs-K100 quality check
PYTHONUTF8=1 python scripts/k75_equivalence.py   --out results/analysis/k75_equivalence_20261213.json

# SemEval frozen-artifact audit (no model calls)
PYTHONUTF8=1 python scripts/semeval_stability_audit.py   --root . --out results/analysis/semeval_stability_audit_20261213.json

# 2026-12-14 follow-up: restricted BM25-pool probes on the server.
# $ZIP is incoming/trec-covid.zip or incoming/webis-touche2020.zip; $WORK is a
# server scratch directory. BM25 top-100 lists define a union, and dense and
# reranker models score only that union (batch 2, one window). Qrels are not
# used by selection. The 18 MB SciDocs full score report remains on the server.
PYTHONUTF8=1 python scripts/new_dataset_pipeline.py --zip $ZIP --work $WORK --out-dir $WORK --dataset trec_covid --stages bm25
PYTHONUTF8=1 python scripts/bm25_pool_probe.py --zip $ZIP --bm25 $WORK/trec_covid_bm25_top100.json.gz --work $WORK/probe_work --out-dir $WORK/pool_probe --dataset trec_covid --mxbai $MODELS/mxbai-embed-large-v1 --e5 $MODELS/e5-large-v2 --bge $MODELS/bge-reranker-v2-m3 --qwen $MODELS/qwen3-reranker-0.6b --device cuda:0 --dense-batch 2 --max-length 512
PYTHONUTF8=1 python scripts/new_dataset_selection_analysis.py --rows $WORK/pool_probe/trec_covid_mxbai_report.json.gz --e5 $WORK/pool_probe/trec_covid_e5_report.json.gz --qwen $WORK/pool_probe/trec_covid_qwen_report.json.gz --qrels $QRELS --dataset trec_covid --protocol restricted_bm25_pool_probe --out results/analysis/trec_covid_pool_probe_20261214.json
# Use --dataset touche2020 and the matching zip/BM25 cache for Touché-2020.

# 2026-12-14 follow-up: calibration, set-level learner, dynamic budget, direct
# triage and query-budget strata (frozen K25; LODO on the primary collections).
PYTHONUTF8=1 python scripts/selection_calibration.py --out results/analysis/selection_calibration_20261215.json
PYTHONUTF8=1 python scripts/learned_set_selector.py --out results/analysis/learned_set_selector_20261215.json
PYTHONUTF8=1 python scripts/dynamic_budget.py --out results/analysis/dynamic_budget_20261214.json
PYTHONUTF8=1 python scripts/direct_triage.py --out results/analysis/direct_triage_20261215.json
PYTHONUTF8=1 python scripts/budget_query_strata.py

# 2026-12-15 follow-up: corrected labels, identity audit, protected heads,
# global K25 decomposition, adaptive head, local exchange and permutation tests.
PYTHONUTF8=1 python scripts/audit_reranker_identity.py
PYTHONUTF8=1 python scripts/protected_head_selection.py
PYTHONUTF8=1 python scripts/global_k25_decomposition.py
PYTHONUTF8=1 python scripts/selection_regret_analysis.py
PYTHONUTF8=1 python scripts/local_exchange_selector.py
PYTHONUTF8=1 python scripts/marginal_utility_pilot.py
PYTHONUTF8=1 python scripts/test_unscored_invariance.py
PYTHONUTF8=1 python scripts/test_selection_consistency.py

# 2026-12-14 follow-up: real component timing on SciFact (5,183 docs, 20 queries).
PYTHONUTF8=1 python scripts/end_to_end_benchmark.py --zip $ZIP --work $WORK/benchmark --out results/analysis/end_to_end_scifact_20261214.json --dataset scifact --mxbai $MODELS/mxbai-embed-large-v1 --e5 $MODELS/e5-large-v2 --bge $MODELS/bge-reranker-v2-m3 --qwen $MODELS/qwen3-reranker-0.6b --device cuda:1 --num-queries 20 --dense-batch 64 --ce-batch 2 --max-length 512 --qwen-max-length 1024
```

The `--lambdas` parser is `start,step,stop`. A previous run used `start,stop,step` and silently collapsed the grid to λ=0; that output is invalid and has been overwritten. The earlier commands in this report used stale flags (`--queries`, `--folds`, `--bootstrap`) that are not in the current parser; the commands above are the ones that reproduce the canonical artifacts.

## 13. Artifacts

| Artifact | Path |
|---|---|
| SciFact public-BGE depth | `results/analysis/scifact_official_depth_20261213.json.gz` |
| NFCorpus public-BGE depth | `results/analysis/nfcorpus_official_depth_20261213.json.gz` |
| SciFact tuned-BGE depth | `results/analysis/scifact_tuned_bge_official_20261213.json.gz` |
| NFCorpus tuned-BGE depth | `results/analysis/nfcorpus_tuned_bge_official_20261213.json.gz` |
| FiQA full per-query cache | `results/analysis/fiqa_untouched_20261213.json.gz` |
| FiQA official-gain analysis | `results/analysis/fiqa_official_analysis_20261213.json` |
| Paired K75-vs-K100 check | `results/analysis/k75_equivalence_20261213.json` |
| Canonical external summary | `results/analysis/external_official_summary_20261213.json` |
| GPU timing | `results/analysis/ce_depth_timing_3090_20261213.json` |
| SemEval stability audit | `results/analysis/semeval_stability_audit_20261213.json` |
| Headroom diagnostic | `results/analysis/headroom_diagnostic_20261213.json` |
| Deep-positive competition | `results/analysis/deep_positive_competition_v2_20261213.json.gz` |
| BM25 depth reports | `results/analysis/bm25_scifact_v2_20261213.json.gz`, `bm25_nfcorpus_v2_20261213.json.gz`, `bm25_fiqa_v2_20261213.json.gz` (FiQA v2 keeps the same numeric result as v1 because FiQA documents have no title field; the rerun verifies text-path consistency) |
| BM25 vs dense paired analysis | `results/analysis/bm25_depth_analysis_v5_20261213.json` |
| Qwen3-Reranker-0.6B depth reports | mxbai pools: `results/analysis/qwen_scifact_20261213.json.gz`, `qwen_nfcorpus_20261213.json.gz`, `qwen_fiqa_20261213.json.gz`; BM25 pools: `qwen_bm25_scifact_20261213.json.gz`, `qwen_bm25_nfcorpus_20261213.json.gz`, `qwen_bm25_fiqa_20261213.json.gz` |
| Qwen vs BGE analyses | mxbai pools: `qwen_scifact_analysis_20261213.json`, `qwen_nfcorpus_analysis_20261213.json`, `qwen_fiqa_analysis_20261213.json`; BM25 pools: `qwen_bm25_scifact_analysis_20261213.json`, `qwen_bm25_nfcorpus_analysis_20261213.json`, `qwen_bm25_fiqa_analysis_20261213.json` |
| Candidate×score 2×2 (corrected) | `results/analysis/cross_scifact_fixed_20261213.json.gz`, `cross_nfcorpus_fixed_20261213.json.gz`, `cross_fiqa_fixed_20261214.json.gz` |
| Depth-gain decomposition | `results/analysis/cross_depth_scifact_20261214.json`, `cross_depth_nfcorpus_20261214.json`, `cross_depth_fiqa_20261214.json` |
| Common-query separability | `results/analysis/separability_common_20261214.json`; `scripts/separability_common.py` |
| Multiplicity-corrected separability | `results/analysis/separability_multiplicity_20261214.json`; Holm/BH within families |
| Cross-retriever provenance | `results/analysis/cross_retriever_provenance_scifact_20261214.json` (+`.csv`), `..._nfcorpus...`, `..._fiqa...` |
| Query-stratum decomposition | `results/analysis/depth_query_strata_scifact_20261214.json`, `..._nfcorpus...`, `..._fiqa...` |
| Depth interaction | `results/analysis/cross_depth_interaction_20261214.json` |
| Consistency audit | `results/analysis/test_depth_consistency_20261214.json` |
| Controlled candidate order (FiQA/SciFact/NFCorpus) | `results/analysis/controlled_fiqa_mxbai_all_20261214.json`, `controlled_scifact_20261214.json.gz`, `controlled_nfcorpus_20261214.json.gz` |
| Full pipeline audit | `results/analysis/test_full_pipeline_20261214.json` (23 structural checks + 69,184 numeric checks) |
| Selection consistency audit | `results/analysis/test_selection_consistency_20261214.json` (554 checks, all passing at the 2026-12-16 revision; includes corrected ArguAna, probes, timing, the new audit/protected/decomposition/exchange/third-phase tests, and SHA-256 signature checks) |
| SciDocs mxbai/BM25 check | `results/analysis/scidocs_bm25_mxbai_20261214.json` (summary); the 18 MB full per-query row file is retained on the analysis server; `scripts/scidocs_bm25_mxbai.py` |
| E5-large-v2 depth | Fixed summaries `e5_{scifact,nfcorpus,scidocs,fiqa}_fixed_summary_20261214.json`; Qwen-on-E5 analyses `qwen_e5_{scifact,nfcorpus,scidocs,fiqa}_analysis_20261214.json`; SciDocs per-query arrays `qwen_e5_scidocs_per_query.json`; the fixed raw caches and the SciDocs Qwen raw cache are retained on the analysis server and omitted from git because of size; provenance `e5_provenance_stats_20261214.json` |
| Constructed-rank competition | `results/analysis/constructed_competition_{scifact,nfcorpus,fiqa}_20261214.json`; `scripts/constructed_competition.py` |
| Cross-dataset multiplicity | `results/analysis/cross_dataset_multiplicity_fullqrels_20261214.json`; `scripts/cross_dataset_multiplicity.py` |
| Full-qrels cache audit | `results/analysis/qrels_audit_fiqa_20261214.json`, `qrels_audit_scifact_20261214.json`, `qrels_audit_nfcorpus_20261214.json`, `scidocs_qrels_audit_20261214.json`; `scripts/audit_full_qrels.py` |
| Metric identities | `results/analysis/metric_identities_20261214.json`; `scripts/test_metric_identities.py` |
| Controlled tail competition | `results/analysis/controlled_tail_{fiqa,nfcorpus,scifact}_20261214.json`; `scripts/controlled_tail_competition.py` |
| Selective expansion | `results/analysis/selective_expansion_{fiqa,nfcorpus,scifact}_20261214.json`; `scripts/selective_expansion.py` |
| Selection/fusion ablation | `results/analysis/support_fusion_ablation_20261214.json`; `scripts/support_fusion_ablation.py` |
| Selection oracle | `results/analysis/expansion_oracle_{fiqa,nfcorpus,scifact}_20261214.json`; `scripts/expansion_oracle.py`; the label-based arm is reported as **Greedy Oracle**, not an upper bound |
| Fixed-budget global RRF K25/K40 | `results/analysis/global_candidate_selection_{fiqa,nfcorpus,scifact}_20261214.json`; `scripts/global_candidate_selection.py`; `scripts/selection_common.py` |
| SciDocs frozen global RRF K25 (negative transfer) | `results/analysis/scidocs_global_selection_20261214.json`, `scidocs_global_selection_rows_20261214.json.gz`; `scripts/scidocs_global_selection.py`; `scripts/analyze_scidocs_global_selection.py` |
| K100 three-way support baseline | `results/analysis/three_way_k100_{fiqa,nfcorpus,scifact}_20261214.json`; `scripts/three_way_k100_baseline.py` |
| Selection/scale decomposition | `results/analysis/selection_scale_decomposition_{fiqa,nfcorpus,scifact}_20261214.json`; `scripts/selection_scale_decomposition.py` |
| Fixed-head exact DP oracle | `results/analysis/fixed_scale_exact_oracle_{fiqa,nfcorpus,scifact}_20261214.json`; `scripts/fixed_scale_exact_oracle.py` |
| Query-set permutation tests (true permutations) | `results/analysis/selection_permutation_{fiqa,nfcorpus,scifact}_20261215.json`; `scripts/selection_permutation_test.py` |
| Symmetric tail competition | `results/analysis/symmetric_tail_competition_{fiqa,nfcorpus,scifact}_20261214.json`; `scripts/symmetric_tail_competition.py` |
| Learned relevance selector (negative baseline) | `results/analysis/learned_tail_selector_20261214.json`; `scripts/learned_tail_selector.py` |
| Marginal-utility binary pilot (corrected negative) | `results/analysis/marginal_utility_pilot_20261215.json`; `scripts/marginal_utility_pilot.py` |
| K25/K40 cost estimate | `results/analysis/k25_cost_estimate_20261214.json`; `scripts/k25_cost_estimate.py` |
| Selection calibration (fixed K25, costs/audit) | `results/analysis/selection_calibration_20261215.json`; `scripts/selection_calibration.py` |
| Learned set selector (corrected full-grid negative) | `results/analysis/learned_set_selector_20261215.json`; `scripts/learned_set_selector.py` |
| Query-adaptive budget (negative) | `results/analysis/dynamic_budget_20261214.json`; `scripts/dynamic_budget.py` |
| Direct retain/filter triage (leak-free negative) | `results/analysis/direct_triage_20261215.json`; `scripts/direct_triage.py`; `scripts/test_unscored_invariance.py` |
| Query-budget strata | `results/analysis/budget_query_strata_20261214.json`; `scripts/budget_query_strata.py` |
| Multi-direction provenance | `results/analysis/cross_retriever_provenance_multi_{scifact,nfcorpus,fiqa}_20261214.json`; `scripts/cross_retriever_provenance_multi.py` |
| FiQA deep separability | `results/analysis/fiqa_separability_20261213.json`; `scripts/fiqa_separability.py` |
| Effective-weight diagnostic | `results/analysis/lambda_eff_dense_v4_20261214.json` |
| Random-100 audit sample/pool/key | `results/analysis/deep_audit_random100_20261213.json`, `deep_audit_pool_20261213.json`, `deep_audit_key_20261213.json` |
| Random-100 audit labels | `results/analysis/deep_audit_A_labels.jsonl`, `deep_audit_B_labels.jsonl`, `deep_audit_adjudicated_20261213.jsonl`, `deep_audit_agreement_20261213.json` |
| ArguAna mxbai+BGE frozen K25 check (self-matches excluded) | `results/analysis/arguana_global_selection_20261215.json`, `arguana_global_selection_rows_20261215.json.gz`; `scripts/arguana_candidates.py` |
| Generated tables | `docs/EXTERNAL_TABLES_GENERATED_20261213.md` |
| TREC-COVID restricted BM25-pool probe | `results/analysis/trec_covid_pool_probe_20261214.json`, `trec_covid_pool_probe_summary_20261214.json`; `scripts/new_dataset_pipeline.py`, `bm25_pool_probe.py`, `new_dataset_selection_analysis.py` |
| Touché-2020 restricted BM25-pool probe | `results/analysis/touche2020_pool_probe_20261214.json`, `touche2020_pool_probe_summary_20261214.json`; `scripts/new_dataset_pipeline.py`, `bm25_pool_probe.py`, `new_dataset_selection_analysis.py` |
| SciFact component timing | `results/analysis/end_to_end_scifact_20261214.json`; `scripts/end_to_end_benchmark.py` |
| Reranker identity audit | `results/analysis/reranker_identity_audit_20261215.json`; `scripts/audit_reranker_identity.py` |
| Protected-head K/H grid | `results/analysis/protected_head_selection_20261215.json`; `scripts/protected_head_selection.py` |
| Global K25 candidate/scale decomposition | `results/analysis/global_k25_decomposition_20261215.json`; `scripts/global_k25_decomposition.py` |
| Adaptive head/regret | `results/analysis/selection_regret_analysis_20261215.json`; `scripts/selection_regret_analysis.py` |
| Local exchange selector | `results/analysis/local_exchange_selector_20261215.json`; `scripts/local_exchange_selector.py` |
| Two-stage K15 protocol, axes, and shared-rank causes | `results/analysis/two_stage_selection_20261215.json.gz`, `two_stage_decomposition_20261215.json.gz`, `two_stage_axes_20261215.json.gz`, `shared_ranking_causes_20261215.json.gz`; scripts `two_stage_selector.py`, `two_stage_decomposition.py`, `two_stage_axes.py`, `shared_ranking_causes.py`, `test_two_stage_selection.py`, `test_two_stage_analysis.py` |
| Unjudged competitor audit and oracle reference | `results/analysis/unjudged_doc_audit_20261215.json.gz`, `oracle_reference_20261215.json.gz`; scripts `unjudged_doc_audit.py`, `oracle_reference.py`, `test_oracle_and_audit.py` |
| Utility-aware hypotheses and V1-V4 methods | `results/analysis/utility_hypotheses_20261215.json.gz`, `two_round_budget_20261215.json.gz`, `utility_aware_methods_20261215.json.gz`; scripts `utility_hypotheses.py`, `two_round_budget.py`, `utility_aware_methods.py`, `test_utility_analysis.py` |
| Multi-budget utility sweep | `results/analysis/budget_sweep_20261215.json.gz`; scripts `budget_sweep.py`, `test_budget_sweep.py` |
| Quora restricted BM25-pool probe | `results/analysis/quora_pool_probe_summary_20261215.json`, `quora_restricted_selection_20261215.json.gz`; scripts `new_dataset_pipeline.py`, `bm25_pool_probe.py`, `new_dataset_selection_analysis.py`, `test_external_and_system.py` |
| NQ restricted BM25-pool probe | `results/analysis/nq_pool_probe_summary_20261215.json`, `nq_restricted_selection_20261215.json.gz`; scripts `new_dataset_pipeline.py`, `bm25_pool_probe.py`, `new_dataset_selection_analysis.py`, `test_external_and_system.py` |
| DBPedia-Entity restricted BM25-pool probe | `results/analysis/dbpedia_pool_probe_summary_20261215.json`, `dbpedia_restricted_selection_20261215.json.gz`; scripts `new_dataset_pipeline.py`, `bm25_pool_probe.py`, `new_dataset_selection_analysis.py`, `test_external_and_system.py` |
| Climate-FEVER restricted BM25-pool probe | `results/analysis/climate_pool_probe_summary_20261215.json`, `climate_restricted_selection_20261215.json.gz`; scripts `new_dataset_pipeline.py`, `bm25_pool_probe.py`, `new_dataset_selection_analysis.py`, `test_external_and_system.py` |
| Budgeted SciFact system benchmark | `results/analysis/budgeted_system_benchmark_scifact_20261215.json`; script `budgeted_system_benchmark.py`, `test_external_and_system.py` |
| Blinded disputed-document audit package (prepared) | `results/analysis/blind_audit_package_20261215.json.gz`, `results/analysis/blind_audit_sheets_20261215.zip`, `docs/BLIND_AUDIT_README_20261215.md`; scripts `blind_audit_package.py`, `test_blind_audit_package.py` |
| Third-phase truncation mechanism (F4/F5/F6) | `results/analysis/truncation_mechanism_20261216.json.gz`; scripts `truncation_mechanism.py`, `test_truncation_mechanism.py` |
| Third-phase visible depth, replacement counts, BM25-swap diagnostics | `results/analysis/mechanism_experiments_20261216.json.gz`; scripts `mechanism_experiments.py`, `test_mechanism_experiments.py` |
| Third-phase stage-1 width controls (P1) | `results/analysis/stage1_width_controls_20261216.json.gz`; scripts `stage1_width_controls.py`, `test_stage1_width_controls.py` |
| M2 candidate-protocol controls (A/B/C/D) | `results/analysis/m2_protocol_controls_20261216.json.gz`; scripts `m2_restricted_scores.py`, `m2_protocol_controls.py`, `test_m2_protocol_controls.py` |
| CQADupStack official data preparation (not scored) | `results/analysis/cqadupstack_prepare_manifest_20261216.json`; scripts `cqadupstack_prepare.py`, `cqadupstack_pipeline.py`, `cqadupstack_evaluate.py`, `test_cqadupstack_prepare.py` |
| Third-phase artifact/cache signatures | `results/analysis/third_phase_signatures_20261216.json`; scripts `third_phase_signatures.py`, `test_third_phase_signatures.py` |
| E5 raw score caches (in-repo) | `results/analysis/e5_raw/e5_{fiqa,nfcorpus,scifact}_20261214.json.gz`; `selection_calibration.py` reads `RETECO_E5_DIR` or this directory |
| This report | `docs/DEPTH_CALIBRATION_EXTERNAL_20261213.md` |
| Paper draft | `docs/PAPER_DRAFT_DEPTH_20261213.md` |

Scripts: `scripts/external_depth_calibration.py`, `scripts/external_depth_analysis.py`, `scripts/beir_metrics.py`, `scripts/render_external_tables.py`, `scripts/ce_depth_timing.py`, `scripts/semeval_stability_audit.py`, `scripts/headroom_diagnostic.py`, `scripts/deep_positive_competition.py`, `scripts/fiqa_untouched_eval.py`, `scripts/analyze_fiqa_official.py`, `scripts/k75_equivalence.py`, `scripts/bm25_depth_transfer.py`, `scripts/analyze_bm25_transfer.py`, `scripts/qwen_reranker_depth.py`, `scripts/analyze_qwen_transfer.py`, `scripts/cross_candidate_score.py`, `scripts/cross_depth_effects.py`, `scripts/separability_common.py`, `scripts/cross_retriever_provenance.py`, `scripts/depth_query_strata.py`, `scripts/cross_depth_interaction.py`, `scripts/test_depth_consistency.py`, `scripts/controlled_candidate_order.py`, `scripts/analyze_controlled_order.py`, `scripts/separability_multiplicity.py`, `scripts/cross_dataset_multiplicity.py`, `scripts/constructed_competition.py`, `scripts/depth_analysis_common.py`, `scripts/lambda_eff_analysis.py`, `scripts/e5_depth_transfer.py`, `scripts/reanalyze_e5.py`, `scripts/e5_provenance_stats.py`, `scripts/scidocs_bm25_mxbai.py`, `scripts/cross_retriever_provenance_multi.py`, `scripts/fixed_relevant_docs.py`, `scripts/test_e5_consistency.py`, `scripts/test_full_pipeline.py`, `scripts/sample_deep_audit.py`, `scripts/summarize_deep_audit.py`, `scripts/audit_full_qrels.py`, `scripts/test_metric_identities.py`, `scripts/controlled_tail_competition.py`, `scripts/selective_expansion.py`, `scripts/support_fusion_ablation.py`, `scripts/expansion_oracle.py`, `scripts/selection_common.py`, `scripts/global_candidate_selection.py`, `scripts/selection_scale_decomposition.py`, `scripts/fixed_scale_exact_oracle.py`, `scripts/selection_permutation_test.py`, `scripts/symmetric_tail_competition.py`, `scripts/learned_tail_selector.py`, `scripts/marginal_utility_pilot.py`, `scripts/k25_cost_estimate.py`, `scripts/scidocs_global_selection.py`, `scripts/analyze_scidocs_global_selection.py`, `scripts/three_way_k100_baseline.py`, `scripts/test_selection_consistency.py`, `scripts/arguana_candidates.py`, `scripts/selection_calibration.py`, `scripts/learned_set_selector.py`, `scripts/dynamic_budget.py`, `scripts/direct_triage.py`, `scripts/budget_query_strata.py`, `scripts/new_dataset_pipeline.py`, `scripts/bm25_pool_probe.py`, `scripts/new_dataset_selection_analysis.py`, `scripts/end_to_end_benchmark.py`, `scripts/budgeted_system_benchmark.py`, `scripts/audit_reranker_identity.py`, `scripts/protected_head_selection.py`, `scripts/global_k25_decomposition.py`, `scripts/selection_regret_analysis.py`, `scripts/local_exchange_selector.py`, `scripts/test_unscored_invariance.py`, `scripts/test_external_and_system.py`, `scripts/blind_audit_package.py`, `scripts/test_blind_audit_package.py`, `scripts/budget_sweep.py`, `scripts/test_budget_sweep.py`, `scripts/two_stage_selector.py`, `scripts/two_stage_decomposition.py`, `scripts/two_stage_axes.py`, `scripts/shared_ranking_causes.py`, `scripts/unjudged_doc_audit.py`, `scripts/oracle_reference.py`, `scripts/utility_hypotheses.py`, `scripts/two_round_budget.py`, `scripts/utility_aware_methods.py`, `scripts/test_two_stage_selection.py`, `scripts/test_two_stage_analysis.py`, `scripts/test_oracle_and_audit.py`, `scripts/test_utility_analysis.py`, `scripts/truncation_mechanism.py`, `scripts/test_truncation_mechanism.py`, `scripts/mechanism_experiments.py`, `scripts/test_mechanism_experiments.py`, `scripts/stage1_width_controls.py`, `scripts/test_stage1_width_controls.py`, `scripts/m2_restricted_scores.py`, `scripts/m2_protocol_controls.py`, `scripts/test_m2_protocol_controls.py`, `scripts/cqadupstack_prepare.py`, `scripts/cqadupstack_pipeline.py`, `scripts/cqadupstack_evaluate.py`, `scripts/test_cqadupstack_prepare.py`.

## 14. Decision and next steps

**Decision:** do not advance a universal depth or global-calibration claim. Keep the RETECO/BRIGHT depth decomposition and the 3090 cost numbers as conditional evidence. Keep the SemEval system frozen at 0.40674 and do not describe it as live-stable.

**Next, in order:**

1. **Headroom diagnostic (completed).** Candidate availability separates SciFact (ceiling) from RETECO, but not NFCorpus or FiQA: NFCorpus has +.112 oracle headroom and captures only 0.1%; FiQA has +.114 and captures 2.0%. A simple pre-depth headroom statistic is therefore not a deployable selector; the next test should be a measure of whether deep candidates receive *separated* BGE scores, not merely whether they exist.
2. **Model-pair transfer (completed).** BM25 reverses NFCorpus (+.00768 vs +.00012) and produces a larger FiQA gain (+.01672 vs +.00228), while SciFact stays flat. On mxbai pools, Qwen3-Reranker-0.6B produces positive but non-significant SciFact/NFCorpus totals and a resolved +.00430 FiQA gain; on BM25 pools it produces +.00940 (ns) on SciFact, +.01016 on NFCorpus, and +.02022 on FiQA. Qwen's FiQA absolute level is below BGE, and Qwen−BGE total differences are unresolved; the same reranker therefore gives different depth decompositions on different candidate pools. The flat external result is not a single-BGE artifact; it is a model-pair interaction.
3. **Candidate source versus first-stage score (completed).** Crossing mxbai/BM25 candidates with mxbai/BM25 scores shows that the average candidate effect dominates the average score effect, but the two interact: NFCorpus `I=+.01303 [+.00259,+.02340]`, while SciFact and FiQA interactions are unresolved. The depth gain is jointly determined, not a pure candidate-pool effect. FiQA candidate effect +.04509 [+.03532,+.05539], score −.03066 [−.03863,−.02328]; FiQA C (BM25 candidates + mxbai scores) gains +.04841 [.03507,.06316], more than D's +.01672 [.01173,.02214]. NFCorpus candidate +.01217 [+.00472,+.01955], score −.00461 (ns). SciFact candidate +.0087 (ns), score −.0088, total null. Absolute nDCG drops sharply in the mixed cells, and z-scores are not interchangeable across score families.
4. **Random two-annotator audit (completed).** 100 of 329 deep non-gold entrants: 17 relevant, 58 partial, 25 off-topic; observed agreement 90%, κ=.824. The estimate is AI-assisted and truncation-biased; a human replication is still required before a prevalence claim.
5. **Provenance, query strata, interaction, controlled order (completed).** Cross-retriever matching gives FiQA BGE 41/43 and Qwen 34/38 entrants already in the mxbai top 30; NFCorpus 19/27 and 33/40. FiQA's 68 common queries carry 20.6% of the +.01443 gap, its 84 BM25-only queries 67.8%; NFCorpus's 122 common queries carry 86.0%. The NFCorpus interaction is +.01303 [+.00259,+.02340] (Holm .0397); SciFact/FiQA are unresolved. The fixed-candidate FiQA sweep moves BGE's gain monotonically from +.0353 to −.0095 as the initial order becomes mxbai-like; the SciFact/NFCorpus versions are not monotone and are not used as evidence. The 30,573-check cross audit and 38,611-check E5 audit pass (69,184 numeric checks); `scripts/test_full_pipeline.py` runs both and adds 23 structural checks over the reported artifact families (23/23 pass).
6. **Second dense retriever (corrected; mixed/reranker-dependent).** After fixing K30 to rerank only the first 30 candidates, E5-large-v2 gives SciFact +.00109 [−.01247,+.01661], NFCorpus −.01584 [−.02439,−.00761], FiQA +.00481 [−.00619,+.01550], and SciDocs −.00686 [−.01072,−.00296]; equal-z E5+BGE is positive only on FiQA (+.01164 [+.00698,+.01620]). Qwen on the same E5 pools gives NFCorpus +.00535 [+.00075,+.01045], SciDocs +.00234 [+.00042,+.00437], FiQA +.00995 [+.00489,+.01513], and SciFact +.00131 (ns); Qwen−BGE is resolved positive on NFCorpus but not on SciDocs (+.00136 [−.00072,+.00349]). The earlier “E5 confirms positive depth” claim is withdrawn; the E5 sign also depends on the reranker, so it is not a retriever-only property. SciDocs was also run with the same mxbai/BM25+BGE contrast: mxbai+BGE is flat (.22993→.22983, −.00010 [−.00173,+.00151]) while BM25+BGE gains +.00153 [+.00005,+.00302], and mxbai remains higher in absolute nDCG (.2299 vs .1646); this confirms the candidate-pool pattern on a fourth collection but is a directional check, not a new high-quality benchmark. After removing each query's same-ID document from every candidate list, ArguAna is a separate mxbai+BGE check with no Qwen run: frozen RRF K25 scores .680489, below sequential K25 .695157 (−.014668 [−.020896,−.008675]); the K100+E5 comparison (.685199, −.004709 [−.010186,+.000429]) is unresolved, while support20 .689721 and support10 .690822 are higher. ArguAna therefore adds another negative-transfer check, not a fourth replication of the depth effect. A second BM25 configuration remains.
7. **SemEval live repeats.** Once the missing 4B-Instruct, Qwen3-Reranker-4B/8B and Yuanbao weights are available, run the 26-topic chain three times and extend to 100 topics. Record exact set/order counts and every changed decision. The current push skips this step at the user’s request.
8. **Do not retrain** until a mechanism test produces a positive, interval-supported signal. The deep-negative pilot already failed its gate.
9. **Fixed-budget selection (completed offline; narrower conclusion).** Standard truncated three-way RRF selecting globally from the mxbai top-100 reaches FiQA K25 nDCG@10 .4974/.4951 (BGE/Qwen), above K100+E5 (difference +.00496 for both; BGE 95% CI [−.00002,+.00989], Qwen [+.00051,+.00936]), but does not beat it on NFCorpus or SciFact; on SciDocs the frozen selector is significantly **below** K100+E5 (.227742 vs .230458, −.002716 [−.004922,−.000525]). Adding BM25 support terms to the K100 fusion baseline does not resolve any positive gain over K100+E5; the only resolved comparison is negative on SciDocs. The standard 2×2 candidate component is resolved only for FiQA Qwen; the scale component is unresolved in both FiQA cells. The fixed-head exact DP oracle adds only +.0006–.0043 (2–18 queries per cell), far below the earlier greedy oracle's +.0042–.0082. The old label oracle is retained and relabelled **Greedy Oracle**, not a bound. On the frozen K25 candidate set we also compared six calibration rules (`pool_z`, `head_z`, `dense100`, `robust_z`, `rank_fusion`, `learned`): Pool Z is the conservative default and no variant consistently improves it; resolved differences are negative (FiQA BGE Head Z −.004604 [−.009190,−.000153]; SciFact Qwen Head Z −.003198, Dense100 −.003425, Learned −.008913). Query-budget strata show K25 is at least tied with K100+E5 on 92.4%/93.8% of FiQA queries (BGE/Qwen) but strictly better on only 16.5%/16.4%; the gain is concentrated in queries with 4+ relevant documents. A learned dynamic-budget policy at λ=.005 still chooses 49–56 documents and loses to fixed K25 in four of six cells; a leak-free direct retain/filter triage loses quality at r=20 in every cell (`selection_calibration_20261215.json`, `dynamic_budget_20261214.json`, `direct_triage_20261215.json`, `budget_query_strata_20261214.json`, with 18 unscored-invariance checks).
10. **Learned selectors (completed; both negative).** A LightGBM relevance predictor trained on the other two collections and using reranker-head features does not beat standard RRF on the same E5-fused K40 budget: FiQA Qwen is −.00524 [−.00917,−.00140], NFCorpus Qwen −.00294 [−.00630,−.00020], and the other four cells are unresolved. A second LightGBM classifier trained on whether adding one tail candidate increases E5-fused nDCG@10 also fails to beat RRF: FiQA −.002614 [−.005613,+.000446], NFCorpus −.005687 [−.010193,−.001830], SciFact +.001059 [−.004729,+.006835]. The only resolved marginal-utility comparison is negative. A third, corrected set-level LightGBM selector over the frozen RRF K25 set uses full 25×75 exchange labels, the corrected inside-minus label sign, and separate BGE/Qwen models; binary relevance labels lose significantly on FiQA (BGE −.007408, Qwen −.005778) and are unresolved on NFCorpus/SciFact, while corrected utility labels remain below RRF on all six cells (absolute utility nDCG .496195/.484401 FiQA, .398523/.405974 NFCorpus, .764209/.776281 SciFact). The earlier 25×12 utility numbers (−.149579/−.576138) are withdrawn. No learned selector is claimed as a method. A real component timing measurement that includes the second retriever is reported in §4.17.
11. **Full-qrels audit (completed).** FiQA dense caches omit 420 positives over 244 queries; the two affected scripts now use official qrels. SciFact/NFCorpus/SciDocs and ArguAna pass (ArguAna: 1,406 rows, 0 missing positives); the SciDocs Qwen−BGE difference is corrected to +.001358 and is unresolved.

12. **Additional collections and system timing (completed, with explicit protocol limits).** TREC-COVID and Touché-2020 were evaluated with a restricted BM25-pool probe rather than an open-corpus dense pool; the frozen K25 selector is unresolved against K100+E5 on TREC-COVID for BGE and Qwen, while on Touché-2020 Qwen K25 beats K100+E5 but is far below support20 and RRF-only. SciFact component timing (§4.17) measures real BM25, mxbai/E5 encoding and retrieval, selection, and BGE/Qwen reranking at K25/K100; composed query latency falls substantially at K25, but the run is 20-query, short-corpus, shared-GPU, and not a served end-to-end SLA. These are new data points with strict scope, not a claim that the selector generalizes. The served online pipeline and the requested timing-baseline table (raw mxbai+BGE, mxbai+BGE+E5, sequential K15/K25+E5, global RRF K25, protected-10+15, and local exchange) were not executed: the shared GPUs were occupied by other users and the current benchmark is a component harness, not a concurrent model-server pipeline. No latency numbers are fabricated for those methods. Likewise, full-corpus dense runs on TREC-COVID and Touché were attempted but not completed under the same GPU contention; only the restricted BM25-pool probes above are reported.

13. **Corrected audit and next-step experiments (completed; mostly negative).** Full 25×75 exchange labels with the corrected sign, separated BGE/Qwen utility labels, and true permutation tests are implemented; the reranker-pair audit finds zero identical rows and distinct score hashes. A fixed protected-head grid, global K25 candidate/scale decomposition, adaptive H selector, and local exchange selector are evaluated. Protected H10/K25 and local exchange do not consistently beat RRF K25 or K100+E5; adaptive head selection is unresolved and stays below the label-aware oracle. These are exploratory negative results with explicit scope, not a deployable method. Artifacts are listed in §13 and §4.18.


14. **Second-phase utility-aware study (2026-12-15; completed offline through V1-V4).** The exact two-stage K15 protocol (RRF top-25 stage 1, S2 with Z25 + E5/BM25 support top-15, final Z15 fusion without BM25) reproduces the supplied per-reranker-average targets: FiQA .48785→.49297, NFCorpus .40626→.40576, SciFact .77269→.77521, macro .55560→.55798. All 2,542 per-query decompositions close to 2.08e-16: new relevant +.010170, removed relevant −.003965, shared-rank change −.003826. Candidate-set and normalization effects are separated (macro candidate +.003557; normalization-at-baseline +.000535; normalization-at-two-stage −.000643; interaction −.001177), shared-relevant exits are 82 and mostly attributed to new unjudged entrants (46) rather than new relevant entrants (32), and the 23-pair provisional audit is mixed (11 relevant, 7 partial, 5 not). The exact label-aware oracle shows large hindsight ceiling gaps (+.3169/+.2785/+.1844 over two-stage at K15), not deployable headroom. Exchange-utility diagnostics confirm weak predictability of incoming contribution and weak component-level linear signal, and no simple learner reaches the prespecified +.003 same-budget target: V1 macro .549994, V2 .558499 (V2-two-stage +.000519 [−.002009,+.003026], dataset-equal stratified bootstrap), V3 with CE .557225 (V3-two-stage −.000755 [−.002054,+.000364]); V4 was not trained because the protocol requires a positive prior signal. These are honest negative/exploratory findings, not a method claim. CQADupStack data/pipeline preparation is complete but its scores remain unopened, and human double-blind adjudication and full online GPU timing remain open; see the limitations and the next-phase notes.

15. **Second-phase external probes and expanded system benchmark (2026-12-15; partial, scope-limited).** Four 200-query restricted BM25-pool probes were completed: Quora (19,047-document union), NQ (19,593), DBPedia-Entity (18,469), and Climate-FEVER (11,498). Two-stage K15 vs two-way K15 is unresolved on both rerankers in all four probes (Quora BGE −.002322 [−.007050,+.000889], Qwen −.000590 [−.003526,+.002091]; NQ BGE −.000911 [−.005772,+.003535], Qwen +.000650 [−.000575,+.002355]; DBPedia-Entity BGE +.000023 [−.002670,+.002632], Qwen −.001685 [−.005020,+.001464]); Climate-FEVER BGE −.002100 [−.006550,+.002263], Qwen −.002695 [−.006665,+.001133]). NQ two-stage is significantly below K100+E5 on both rerankers, and DBPedia-Entity BGE two-stage is below K100+E5; these are scope-limited, not open-corpus results. CQADupStack was subsequently prepared from the official per-domain BEIR release (12 domains; 457,199 docs; 13,145 queries) and uploaded with a frozen full-corpus pipeline, but it was intentionally not scored or evaluated in this phase. The expanded SciFact budgeted benchmark records two-way K15, two-stage K15, three-way K25, full K100, and a two-round split in one harness: with BGE/Qwen two-stage K15 uses 121,388/137,773 reranker tokens versus 777,949/855,495 at K100, selection mean is .246 ms, and the sequential query path is 260.2/521.5 ms versus 1,219.0/3,332.6 ms at K100; the run is 20 queries, 5,183 documents, on a heavily shared server (corpus encode 348.5/179.7 s vs 68.5/68.6 s in the quieter run), so it is a component record, not a served SLA. Independent check `test_external_and_system.py`: 300 checks, 0 failures (Quora/NQ/DBPedia-Entity/Climate-FEVER probe rows, summaries, CIs, system-benchmark structure/tokens/latency/nDCG, and report/paper statements). Human double-blind adjudication (150–200 pairs) and a full served multi-method latency table remain open and are not fabricated.
16. **Blinded human audit package (prepared; adjudication pending).** A 189-pair blinded package was generated for the dispute set (FiQA 75, NFCorpus 105, SciFact 9; 71 leaver-role and 118 entrant-role pairs), with two independently shuffled annotator sheets and a separate key. No human labels are present; no double-blind completion or human agreement statistic is claimed. The annotator ZIP, rubric, package metadata, and independent structural check are listed in §13; this resolves the packaging step but not the human adjudication step. Independent check `test_blind_audit_package.py`: 36 checks, 0 failures.

17. **Multi-budget utility robustness (2026-12-15; completed offline).** The E7-E12/V1-V4 harness was repeated at K=10/20/25/40 with stage-1 width max(25,K). Two-stage beat two-way at every budget and both rerankers, but the reranker-average gap shrank from +.00660 at K10 to +.00238 (K15), +.00155 (K20), +.00170 (K25), and +.00024 (K40); at K25/K40 the two-stage policy reranks all stage-1 documents and is exactly three-way RRF. V1 stayed below two-stage at all budgets; V2 stayed above two-way but did not consistently beat two-stage; the K=15/K=20 whole-set ceilings (.565535/.563777) remained far above learned methods. Independent check `test_budget_sweep.py`: 1,038 checks, 0 failures. This is an offline robustness sweep, not a new deployment result.


18. **Third-phase truncated-rank and small-replacement study (2026-12-16; completed offline, with CQADupStack prepared but unopened).** V2's budget violation was fixed and the affected utility/budget/oracle statistics were recomputed with dataset-stratified paired bootstrap; V2 macro .558499, V2−two-stage +.000519 [−.002009,+.003026], V3−two-stage −.000755 [−.002054,+.000364]. F4 reproduces BM25 single-swap .560117 (vs two-way +.004517 [+.002301,+.006941]) with G/L/C = new +.004887, removed −.001225, shared +.000856; F5 reproduces boundary direct .558151 vs standard .552860 and the second-stage interaction −.006255 [−.010264,−.002538], with boundary vs weight control unresolved; F6 same-information three-way K15 on the four external probes (.507033) beats two-stage (.504161) by .002872 [.000880,.004883], reversing the primary-set sign. M1 visible-depth, M3 swap-count, M4 diagnostics, and M2 A/B/C/D candidate-protocol controls are recorded in §4.24; two-stage defeats direct three-way in A (+.005120) but trails it in D (−.001061), and B−A two-stage is −.003866 [−.006956,−.000873]. P1 width controls show K15 current (.557980) > fixed-50 (.555672) and double-K (.557268), while K25/K40 current width coincides with three-way RRF. Independent checks: `test_mechanism_experiments.py` 106/0, `test_truncation_mechanism.py` 19/0, `test_stage1_width_controls.py` 278/0, `test_m2_protocol_controls.py` 81/0, `test_cqadupstack_prepare.py` 37/0. CQADupStack's official manifest and full-corpus pipeline are ready and uploaded, but its scores and final evaluation are deliberately untouched; human double-blind adjudication and full served timing remain open. SHA-256 signatures for all third-phase scripts, result artifacts, docs, local caches and CQADupStack zips are in `results/analysis/third_phase_signatures_20261216.json` and verified by `test_third_phase_signatures.py` (249 checks/0 failures).

The project should not present the current K50/K60 frontier as a deployable method; it remains an in-domain cost-accuracy observation. The TREC-COVID/Touché restricted probes and the 20-query SciFact component benchmark are evidence about component behavior and protocol transfer only; neither is a full-corpus validation of K25 or an end-to-end SLA. The selective-expansion prototype is a separate exploratory result and is reported with its unresolved selection effect. On corrected ArguAna the frozen K25 selector is significantly below sequential K25 and both support baselines, while the comparison with K100+E5 is unresolved, so it has no universal transfer claim.

---

*Report generated 2026-12-15. All numbers above were recomputed from the artifacts in §13; the earlier invalid SciFact pass, invalid candidate×score pass, and earlier “unpublished CE checkpoints” blocker are superseded by this note.*
