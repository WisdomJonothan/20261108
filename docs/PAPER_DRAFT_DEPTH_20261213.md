# What Remains to Rerank? How First-Stage Retrieval Shapes the Benefits of Deeper Neural Reranking

**Draft v0.1 — internal review, 2026-12-14. Not submission-ready.**

**Target:** SIGIR 2027 Short (abstract 2027-01-30; body 2027-02-04). Fallback: ECIR short / workshop.

**One-sentence claim:** The 30→100 gain is not a property of the corpus alone: it depends on which first-stage retriever supplies the extra candidates and whether the reranker can separate them, and a score-scale correction can cancel or reverse the candidate-order gain.

---

## Abstract

Multi-stage retrieval systems commonly rerank a fixed top-*K* candidates with a cross-encoder. Increasing *K* is often assumed to improve nDCG@10, but the evidence is usually reported on one dataset and one retriever. We decompose the 30→100 depth change into a candidate-order effect and a score-normalization effect, and evaluate the decomposition on five primary collections: RETECO TRAIN (1,211 queries, 13 domains), BRIGHT (1,384), and the external BEIR test sets SciFact (300), NFCorpus (323), and FiQA (648), plus SciDocs (1,000) as an additional collection and second-encoder check, ArguAna (1,406) as a distribution-shift check, and restricted BM25-pool probes on TREC-COVID (50) and Touché-2020 (49). On RETECO and BRIGHT, depth improves nDCG@10 by +.0093 and +.0084. On SciFact, NFCorpus, and FiQA the changes are +.0007, +.0001, and +.0023, all with intervals crossing zero. A fixed-reference normalization recovers about half of the in-domain gain, but is negligible or negative externally. A RETECO-fitted global fusion weight is worse than equal weighting on NFCorpus at every depth (K100: −.0105, 95% CI [−.0167, −.0044]). Depth is therefore conditional, not a free accuracy knob, and it is model-pair dependent: a BM25 first stage reverses NFCorpus (+.0077) and produces a larger FiQA gain (+.0167), while a Qwen3-Reranker-0.6B leaves the SciFact and NFCorpus totals null on mxbai pools but gives FiQA +.0043 [+.0011,+.0078], driven by its normalization component; on BM25 pools the same reranker gives NFCorpus +.0102 and FiQA +.0202. Qwen's absolute level is lower than BGE's on FiQA, and the Qwen−BGE total difference is not resolved. Relative to BGE, Qwen changes the normalization component by +.0040 [+.00002,+.0079] on NFCorpus. The same contrast on SciDocs leaves mxbai+BGE flat (−.0001 [−.0017,+.0015]) while BM25+BGE gains +.0015 [+.00005,+.0030], although mxbai's absolute nDCG is much higher (.2299 vs .1646). On ArguAna (1,406 queries), after removing each query's same-ID document from the candidate lists (1,298/1,406 queries affected), the frozen K25 selector scores .6805, below sequential K25 .6952 (−.0147 [−.0209,−.0087]) and below support20 .6897/support10 .6908, while its comparison with K100+E5 .6852 is unresolved; only BGE on the mxbai pool was run. A 2×2 that crosses candidate source with first-stage score shows that the two jointly determine the depth gain: on FiQA the candidate effect is +.0451 [+.0353,+.0554] and the score effect is −.0307 [−.0386,−.0233], and BM25 candidates with mxbai scores gain +.0484, more than BM25 candidates with BM25 scores (+.0167); on NFCorpus the interaction is +.0130 [+.0026,+.0234], while SciFact and FiQA interactions are unresolved. A z-score does not make score families interchangeable. We further show that candidate headroom alone does not predict the gain: NFCorpus has +.112 oracle headroom yet the fusion gain is +.0001, because deep relevant documents receive BGE scores that are not separated from shallow non-gold documents. Cross-retriever matching makes the mechanism concrete: on FiQA, 41 of the 43 BM25-deep documents that BGE moves into the top 10 were already in the mxbai top 30 (34/38 for Qwen); on NFCorpus the corresponding counts are 19/27 and 33/40. A controlled sweep that keeps the BM25 top-100 set and reranker scores fixed, and varies only how strongly the initial order follows mxbai, drives the BGE depth gain monotonically from +.0353 to −.0095. The depth difference is also concentrated: the 68 FiQA queries where both retrievers have new relevant documents carry only 20.6% of the BM25−mxbai gap, while 84 BM25-only queries carry 67.8%. A 100-query, five-repeat RTX 3090 measurement shows that K50 uses 49.7% of K100 tokens and 61.6% of its median wall time, but the quality side of that frontier does not transfer. A random 100-case audit of deep non-gold entrants finds 17% strictly relevant and 25% off-topic, so the extreme-tail failure rate is not the population rate. On a second dense encoder (E5-large-v2), the BGE depth gain is negative on NFCorpus and SciDocs and unresolved on SciFact and FiQA, while Qwen on the same E5 pools restores a positive NFCorpus gain (+.0054 [+.0007,+.0104]) and a smaller positive SciDocs gain (+.0023 [+.0004,+.0044]); the E5 sign therefore also depends on the reranker. Under a fixed budget, standard truncated three-way RRF selecting globally from the mxbai top-100 reaches K25 nDCG@10 of .4974/.4951 on FiQA (BGE/Qwen), exceeding K100+E5 (+.0050 both; BGE interval is borderline), but not NFCorpus or SciFact; on SciDocs the same frozen selector is significantly below K100+E5 (.2277 vs .2305, −.0027 [−.0049,−.0005]). Adding BM25 support terms to K100 does not produce a resolved positive gain on any primary collection and is significantly worse on SciDocs. Neither a learned relevance selector nor a binary marginal-utility classifier trained on other datasets beats RRF under a 40-document budget. On the frozen K25 set, no alternative calibration rule consistently beats Pool Z; a corrected full-grid set-level learner and a leak-free direct retain/filter triage still lose to RRF, a protected-head rule gains over sequential selection on FiQA but remains below RRF, the global K25 candidate/scale decomposition is resolved candidate-side on FiQA but not consistently elsewhere, adaptive-head rules show no resolved gain, and local exchange is negative except for one non-resolved SciFact/Qwen point estimate. A learned dynamic-budget policy still selects 49–56 documents and loses to fixed K25 in four cells. A fixed-head exact selection oracle gives only +.0006–.0043 nDCG@10 of headroom (2–18 queries per cell), far below the older greedy oracle’s +.004–.008. Two additional BEIR collections, TREC-COVID and Touché-2020, were run on a restricted BM25-pool probe: the frozen RRF K25 is unresolved against K100+E5 on TREC-COVID for both rerankers, while on Touché-2020 Qwen K25 beats K100+E5 (+.0172 [+.0030,+.0322]) but is far below RRF-only (.3961 vs .3182), so the probe does not establish universal transfer. A real 20-query SciFact component benchmark lowers composed query time from 1,694 to 564 ms for BGE and from 5,124 to 1,435 ms for Qwen at K25 vs K100 (−66.7%/−72.0%), with 73–74% fewer reranker tokens, but excludes corpus encoding and serving and is not an SLA. In a second-phase fixed-budget K=15 study, the exact two-stage selector raises the reranker-averaged macro nDCG@10 from .5556 to .5580, but its gains split into candidate-set and normalization effects and are heterogeneous across the three collections; three learned utility/interaction variants (V1-V3) fail to clear the prespecified +.003 same-budget margin and V4 is not trained because the required prior signal is absent. We release the decomposition, the negative transfer results, the fixed-budget selection results, the second-phase negative utility results, and the cost protocol; we do not claim a deployable selector.

**Keywords:** multi-stage retrieval, cross-encoder reranking, candidate depth, score normalization, negative results, reproducibility

---

## 1. Introduction

A standard passage-ranking pipeline retrieves *N* candidates with a bi-encoder, reranks the top *K* with a cross-encoder, fuses the two scores, and returns the top 10. The depth *K* is usually chosen by budget or habit: 30, 50, or 100. The implicit assumption is monotonicity — if the first stage put a relevant document in the top 100, a stronger reranker should be able to use it.

This paper tests that assumption without changing the retriever, the reranker family, or the fusion form. We ask four questions:

1. Does 30→100 improve nDCG@10 outside the dataset used to design the pipeline?
2. How much of the change is new candidates, and how much is the change in score scale?
3. Can a cheap global calibration weight replace the extra depth?
4. What does the extra depth cost in tokens, wall time, and GPU memory?

The answers are deliberately separated from method development. A depth intervention changes three things at once: which documents are available, the mean/std used to z-score the reranker, and the set of documents that can displace a current top-10 item. Reporting one aggregate number cannot distinguish them.

Our contributions are:

- **A cross-dataset decomposition.** We report the 2×2 design (rank30/rank100 × statistics-from-30/statistics-from-100) on five primary collections, with paired uncertainty, instead of a single depth delta, and add SciDocs as an additional collection and second-encoder check, ArguAna as a distribution-shift check, and TREC-COVID/Touché-2020 as restricted BM25-pool probes.
- **A negative calibration-transfer result.** A global fusion weight selected out-of-fold on RETECO helps at K40–K75 in-domain, but fails on SciFact and NFCorpus; on NFCorpus the loss is significant at K100. “Cheap calibration replaces depth” is not supported.
- **A mechanism check.** Candidate headroom and deep-positive strength are measured directly, and a candidate-source × first-stage-score 2×2 separates candidate availability from score normalization. Headroom is necessary but not sufficient; NFCorpus is the clearest counterexample. Candidate source and first-stage score jointly determine the depth gain, and their interaction is resolved on NFCorpus.
- **Fixed-budget selection and its limit.** Standard truncated three-way RRF selecting globally at K25 beats K100+E5 on FiQA (both rerankers, BGE interval borderline) but not NFCorpus or SciFact, and on SciDocs the frozen selector is significantly below K100+E5. The 2×2 candidate/scale decomposition attributes the earlier fixed-head gain mainly to standardization, with candidate selection unresolved in five of six standard cells. A fixed-head exact DP oracle leaves only +.0006–.0043 headroom, concentrated in 2–18 queries per cell. Neither a learned relevance selector, a binary marginal-utility classifier, nor a corrected full-grid set-level relevance/exchange learner beats RRF; Pool Z remains the best calibration default, and leak-free direct-triage and adaptive-head policies are negative or unresolved. A protected-head rule improves over sequential selection on FiQA but remains below RRF, and a local exchange selector is negative except for one unresolved SciFact/Qwen point estimate. On restricted TREC-COVID/Touché-2020 probes, K25 is unresolved on TREC-COVID and beaten by RRF-only on Touché-2020, so no universal transfer is claimed. We therefore present selection as a FiQA-specific prototype, not a validated method.
- **A measured cost frontier.** On a shared RTX 3090, K50/K60 reduce tokens by 50.3%/40.3% and median time by 38.4%/17.5% relative to K100, with flat peak memory. A real component run on SciFact further measures dense encoding, BM25, selection, and BGE/Qwen reranking: composed query time falls from 1,694 to 564 ms (BGE) and from 5,124 to 1,435 ms (Qwen) at K25 vs K100, with 73–74% fewer reranker tokens, at the cost of 20 queries, a short corpus, a shared GPU, and no served-system concurrency. The frontier is a budget statement, not an accuracy claim.

The paper is intentionally an analysis/audit paper. We argue that the field needs this measurement before another “depth helps” or “calibration fixes depth” claim is added.

---

## 2. Related Work

Multi-stage retrieval with dense first-stage recall and cross-encoder reranking is standard in passage ranking and question answering (Karpukhin et al., 2020; Nogueira and Cho, 2019). Prior work has studied hard-negative mining, listwise losses, and reranker distillation, usually at a fixed candidate depth; BEIR established that retrieval behavior varies sharply across heterogeneous collections (Thakur et al., 2021). Score fusion and normalization are also well studied (Cormack et al., 2009), but usually evaluated with the same depth at development and test time. The closest scaling study reports that expanding reranker inference can hurt because additional documents introduce competition and noise (“Drowning in Documents”, arXiv:2411.11767); our contribution is to separate that candidate effect from the score-scale effect and to trace which documents survive the deeper pool.

Our setting differs in two ways. First, we hold the candidate *source* fixed (the same dense top-100) and vary only how many of those candidates receive cross-encoder scores. Second, we separate the normalization reference from the candidate pool, so that a “fixed reference” can be applied to a smaller pool. This makes the scale and candidate effects identifiable.

The closest work is on adaptive reranking and budgeted retrieval, which decides how many candidates to rerank per query. Those methods typically learn a query-level policy. Our results explain why a global policy is fragile: the sign of the depth effect changes across collections, and the available headroom is not observable from qrels at inference time. We therefore treat adaptive depth as an open problem, not a solved component.



---

## 3. Protocol

### 3.1 Data

| Dataset | Split | Queries | Corpus | Relevance | Role |
|---|---|---:|---:|---|---|
| RETECO | TRAIN, 3-fold OOF | 1,211 | 13 domains | graded qrels, domain macro | in-domain development |
| BRIGHT | full released set | 1,384 | 12 collections | binary/graded per collection | reused external replication |
| BEIR SciFact | test | 300 | 5,183 | qrels/test.tsv, 0/1 | external analysis |
| BEIR NFCorpus | test | 323 | 3,633 | graded qrels/test.tsv | external analysis |
| BEIR FiQA | test | 648 | 57,638 | binary qrels/test.tsv | external analysis |
| SciDocs | test | 1,000 | 25,657 | qrels/test.tsv | external second collection; directional |
| BEIR ArguAna | test | 1,406 | 8,674 | qrels/test.tsv, one relevant per query | external distribution-shift check; mxbai+BGE only; self-matches removed (1,298/1,406 queries) |
| BEIR TREC-COVID | test | 50 | 171,332 | graded qrels/test.tsv | restricted BM25-pool probe; 4,370-document union |
| BEIR Touché-2020 | test | 49 | 382,545 | graded qrels/test.tsv | restricted BM25-pool probe; 4,845-document union |
| BEIR Quora (restricted probe) | test, 200 queries | 200 | 522,931 full; 19,047 BM25-union scored | qrels/test.tsv, 0/1 | restricted BM25-pool external check; not an open-corpus run |
| BEIR NQ (restricted probe) | test, 200 queries | 200 | 2,681,468 full; 19,593 BM25-union scored | qrels/test.tsv, 0/1 | restricted BM25-pool external check; not an open-corpus run |
| BEIR DBPedia-Entity (restricted probe) | test, 200 queries | 200 | 4,635,922 full; 18,469 BM25-union scored | qrels/test.tsv, 0/1 | restricted BM25-pool external check; not an open-corpus run |

RETECO and BRIGHT were used in the earlier candidate-scale analysis. SciFact, NFCorpus, and FiQA were not used to choose the depth, λ, or normalization rule in this paper. They are external checks, not blind test sets: all are public and may be in the pretraining data of the encoders.

### 3.2 Ranking pipeline

1. **Dense retrieval.** `mxbai-embed-large-v1`, cosine similarity, top-100. Query prefix: `Represent this sentence for searching relevant passages: `; documents are mean-pooled without a prefix.
2. **Reranking.** `BAAI/bge-reranker-v2-m3`, fp16, max length 512, one window. RETECO/BRIGHT use the frozen RETECO-tuned checkpoint; BEIR uses the public base checkpoint. This is a checkpoint-and-dataset transfer, not a clean dataset-only transfer.
3. **Fusion.** Per query, z-score dense and BGE scores over the scored pool, then `score = z(dense) + λ·z(bge)`. Equal-z means λ=1.
4. **Fixed reference.** Standardize BGE with the top-30 mean/std and dense with the top-100 mean/std, then sum. This keeps the statistics fixed when the candidate pool changes.
5. **Global CV.** One λ per K, selected on the other two RETECO folds (or by 3-fold CV over queries on BEIR), then applied out-of-fold. It is one global number, not a per-query or per-domain weight.
6. **RETECO-λ transfer.** The λ selected on RETECO at the same K, applied unchanged to the external collection. No external labels are used.
7. **Oracle.** λ selected on the same evaluation queries. Upper bound only; never presented as deployable.

### 3.3 Metrics and uncertainty

The metric is `trec_eval`-style nDCG@10 with linear qrels gains and all judged relevant documents in the ideal DCG. RETECO is macro-averaged over 13 domains; the external collections are macro over queries (single-collection datasets). Intervals are paired query bootstrap, 4,000 draws, seed 17, unless stated otherwise. RETECO/BRIGHT also have domain-cluster intervals from the earlier analysis.

A depth effect is called replicated only if the point estimate is positive and its paired 95% interval excludes zero on the new dataset. A calibration method is called useful only if it beats equal-z out-of-fold with a positive interval on at least two datasets. A cost frontier is called deployable only if quality is statistically indistinguishable from K100 on at least two datasets while tokens or time fall materially.

---

## 4. Results

### 4.1 Depth is dataset-dependent

| Dataset | N | Equal-z K30 | Equal-z K100 | Δ (K30→K100) | 95% CI |
|---|---:|---:|---:|---:|---|
| RETECO TRAIN | 1,211 | .262416 | .271695 | **+.009278** | [+.004498, +.015005] |
| BRIGHT | 1,384 | .158945 | .167307 | **+.008362** | not computed |
| BEIR SciFact | 300 | .772548 | .773250 | +.000701 | [−.004040, +.006168] |
| BEIR NFCorpus | 323 | .397469 | .397591 | +.000122 | [−.004189, +.004549] |
| BEIR FiQA | 648 | .484358 | .486642 | +.002284 | [−.000682, +.005374] |

The two in-domain/reused collections show a clear positive effect. None of the three external BEIR collections establishes one. This is not a power problem in the trivial sense: SciFact has 300 queries and a very high absolute nDCG, so its ceiling is genuinely low; NFCorpus has 323 queries and a larger headroom (see §4.5), yet still no gain. FiQA has the largest external point estimate, but its interval still includes zero.

The BGE-only arm is worse than fusion everywhere and degrades with depth on RETECO (−.0133), SciFact (−.0128), NFCorpus (−.0182), and FiQA (−.0150). The aggregate depth result is therefore not “the reranker gets better with more candidates”; it is “fusion sometimes converts a subset of the additional candidates into a small net gain.”

### 4.2 The gain is candidate order minus score scale

The 2×2 design holds the candidate pool and the normalization reference separately:

| Dataset | A: rank30/stats30 | B: rank30/stats100 | C: rank100/stats30 | D: rank100/stats100 | Scale (avg of B−A, D−C) | Candidate (avg of C−A, D−B) | Total (D−A) |
|---|---:|---:|---:|---:|---:|---:|---:|
| RETECO | .262416 | .266941 | .265747 | .271695 | +.005236 | +.004043 | +.009278 |
| BRIGHT | .158945 | .162090 | .162256 | .167307 | +.004098 | +.004264 | +.008362 |
| SciFact | .772548 | .772683 | .773464 | .773250 | −.000040 | +.000741 | +.000701 |
| NFCorpus | .397469 | .394183 | .399867 | .397591 | −.002781 | +.002903 | +.000122 |
| FiQA | .484358 | .485320 | .485618 | .486642 | +.000993 | +.001291 | +.002284 |

The two components are averages over the two orderings of the 2×2, so they sum exactly to the total; there is no separate interaction term. On RETECO the scale component is 56.4% of the total, on BRIGHT 49.0%. The fixed-reference intervention at K30 (B−A) recovers +.004525, or 48.8%, because it is one path rather than the average. On SciFact the two components have opposite signs and nearly cancel. On NFCorpus the scale component is significantly negative (−.00278, CI [−.00533, −.00035]) while the candidate component is positive but not significant (+.00290, CI [−.00037, +.00626]). The aggregate “no gain” hides a real candidate-order gain that is cancelled by normalization. On FiQA both components are positive (+.00099 and +.00129) but neither interval excludes zero, and the total is +.00228 [−.00068, +.00537].

This is the paper’s central measurement. A system that increases depth and keeps the old normalization reference is not measuring the same intervention as one that re-standardizes the larger pool. Both are legitimate; they answer different questions.

**The effect also depends on the first stage.** Replacing mxbai with Okapi BM25 (k1=0.9, b=0.4), keeping the public BGE-M3 reranker and the same metric, leaves SciFact flat (+.00064 [−.00406,+.00571]) but reverses NFCorpus (+.00768 [+.00334,+.01257]) and produces a much larger FiQA gain (+.01672 [+.01183,+.02233]). The paired BM25−dense total-effect differences are +.00756 [+.00113,+.01384] on NFCorpus and +.01443 [+.00851,+.02070] on FiQA; both intervals exclude zero. The BM25 system is weaker in absolute nDCG (e.g. FiQA .316 vs dense .486), so the result is not “BM25 is better.” It means a weaker first stage leaves a deeper set in which BGE can recover additional positives, while the stronger dense first stage already places most recoverable material in the top 30 or makes the deep set redundant. This is a model-pair interaction; it is not explained by corpus headroom alone. Both the BM25 index and the reranker receive the same `(title + " " + text).strip()` document string; FiQA has no title field, so its v2 rerun is numerically identical to v1, while SciFact and NFCorpus were rerun on the unified text path.

**It also depends on the reranker.** On the same frozen mxbai pools, Qwen3-Reranker-0.6B (official yes/no logits, 1,024-token truncation) gives SciFact A `.770299` → D `.773937` (total +.003638 [−.001884,+.009778]) and NFCorpus `.404596` → `.405942` (+.001346 [−.003194,+.005899]); neither total is established. FiQA is the exception: `.473608` → `.477909`, total +.004301 [+.001121,+.007833], driven by scale +.002545 [+.000083,+.005199]. Qwen's absolute FiQA level is nevertheless below BGE (.4736 vs .4844), and the Qwen−BGE total difference is not resolved (+.002017 [−.002202,+.006379]). The informative difference is the normalization component: Qwen's scale effect is +.002295 on SciFact, +.001240 on NFCorpus, and +.002545 on FiQA, versus BGE's −.000040, −.002781, and +.000993; the Qwen−BGE scale difference on NFCorpus is **+.004021 [+.000022,+.007920]**. The scale sign is reranker-dependent, not a corpus constant. On mxbai pools, Qwen itself also degrades with depth (SciFact .772451→.767880, NFCorpus .394885→.391558, FiQA .454801→.443148), so positive fusion totals are competition effects, not a better reranker. The FiQA Qwen reports' internal `cross` blocks used candidate-local `rel`; the values here come from the full-qrels recomputation.

**The reranker effect itself depends on the candidate pool.** On BM25 top-100 pools, Qwen gives SciFact `.700992` → `.710396` (total +.009404 [−.002046,+.022668], not resolved), NFCorpus `.336730` → `.346886` (+.010156 [+.004029,+.016942]), and FiQA `.284353` → `.304571` (+.020217 [+.014609,+.026263]). The FiQA gain has both a resolved scale component (+.007012 [+.004680,+.009725]) and a resolved candidate component (+.013206 [+.008380,+.018571]). This is not evidence that Qwen is the better reranker: on FiQA its absolute level is *lower* than BGE (A .2844 vs .2995; Qwen−BGE A difference −.0151 [−.0222,−.0080]), and the Qwen−BGE total difference is not resolved (+.0035 [−.0020,+.0093]). On SciFact and NFCorpus Qwen's absolute level is higher, yet the total differences still cross zero. The same reranker therefore gives different depth decompositions on different candidate pools; a resolved gain can coexist with a lower absolute nDCG, and neither “use Qwen” nor “use BM25” is a general prescription. Qwen-alone curves on BM25 pools rise with depth (SciFact .7287→.7448, NFCorpus .3470→.3532, FiQA .3313→.3748), whereas on mxbai pools they fall, which is consistent with candidate separability rather than a universal reranker property.

| Dataset | First stage | Reranker | A: 30/30 | D: 100/100 | Total (95% CI) | Total vs mxbai+BGE |
|---|---|---|---:|---:|---|---|
| SciFact | BM25 | BGE-M3 | .697421 | .698057 | +.000636 [−.004059,+.005715] | −.000066 |
| NFCorpus | BM25 | BGE-M3 | .323439 | .331118 | +.007679 [+.003343,+.012571] | +.007557 [+.001129,+.013839] |
| FiQA | BM25 | BGE-M3 | .299486 | .316202 | +.016716 [+.011832,+.022334] | +.014432 [+.008506,+.020704] |
| SciFact | BM25 | Qwen3-Reranker-0.6B | .700992 | .710396 | +.009404 [−.002046,+.022668] | +.008703 |
| NFCorpus | BM25 | Qwen3-Reranker-0.6B | .336730 | .346886 | +.010156 [+.004029,+.016942] | +.010034 |
| FiQA | BM25 | Qwen3-Reranker-0.6B | .284353 | .304571 | +.020217 [+.014609,+.026263] | +.017933 |
| SciFact | mxbai | Qwen3-Reranker-0.6B | .770299 | .773937 | +.003638 [−.001884,+.009778] | +.002936 [−.003225,+.009446] |
| NFCorpus | mxbai | Qwen3-Reranker-0.6B | .404596 | .405942 | +.001346 [−.003194,+.005899] | +.001224 [−.003094,+.005491] |
| FiQA | mxbai | Qwen3-Reranker-0.6B | .473608 | .477909 | +.004301 [+.001121,+.007833] | +.002017 [−.002202,+.006379] |

**The depth gain is jointly determined by candidate source and first-stage score.** On SciFact, NFCorpus, and FiQA we held BGE fixed and crossed mxbai/BM25 candidates with mxbai/BM25 first-stage scores, z-scoring each score family over its own scored pool and reading every BGE score from the corresponding report (`missing_bge=0`). On SciFact the cells were A (mxbai/mxbai) .772548→.773250, B (mxbai/BM25) .736027→.728974, C (BM25/mxbai) .732172→.742605, and D (BM25/BM25) .697421→.698057. NFCorpus gives A .397469→.397591, B .364392→.353387, C .347208→.352978, D .323439→.331118; FiQA gives A .484358→.486642, B .438650→.411312, C .357286→.405695, D .299486→.316202. Decomposing the depth gain `G_X = nDCG_X(K100) − nDCG_X(K30)` into candidate `((G_C−G_A)+(G_D−G_B))/2` and score `((G_B−G_A)+(G_D−G_C))/2` gives SciFact candidate +.008710 [−.001656,+.018975], score −.008776 [−.015747,−.001966], total −.000066 [−.007019,+.006923]; NFCorpus +.012166 [+.004721,+.019548], −.004609 [−.010254,+.000950], +.007557 [+.001129,+.013839]; FiQA +.045089 [+.035321,+.055388], −.030657 [−.038633,−.023278], +.014432 [+.008490,+.020702]. Candidate source is the larger average effect, but the two are not independent: NFCorpus has a resolved interaction of +.01303 [+.00259,+.02340] (Holm .0397), so the candidate-pool-only reading is too strong. The score swap is harmful at fixed candidates, significantly so on SciFact and FiQA. In particular, FiQA C (BM25 candidates + mxbai scores) gains +.048409 [.035066,.063163], **larger than D's +.016716 [.011726,.022142]**; the earlier claim that only D has a resolved positive gain was wrong. Absolute nDCG still drops sharply in the mixed cells (FiQA A .4844 vs D .2995), so a depth gain is not evidence for a better retriever. A z-score is not a common calibration across score families: borrowing candidates can change the depth trade-off, borrowing scores does not transfer.

**A fourth collection shows the same candidate-pool contrast.** On SciDocs (1,000 queries, 25,657 documents), with BGE-M3 fixed, mxbai+BGE is flat from K30 to K100 (.22993→.22983, −.00010 [−.00173,+.00151]) while BM25+BGE gains +.00153 [+.00005,+.00302] (.16456→.16609). The pure-reranker arms sharpen the sign difference: BGE alone loses −.01398 [−.01801,−.00996] with depth on mxbai candidates but gains +.00397 [+.00041,+.00758] on BM25 candidates. mxbai remains far higher in absolute nDCG (.2299 vs .1646), so this is not evidence that BM25 is the better retriever. Provenance matches the other collections: 97 of 500 BM25-deep relevant documents are promoted, and 82 (84.5%) were already in the mxbai top 30; in the reverse direction 62 of 777 mxbai-deep documents are promoted, and 26 (41.9%) were already in the BM25 top 30. SciDocs has low absolute nDCG and sparse qrels, so it is a directional check, not a replacement for the BEIR test sets; only BGE was run on this mxbai/BM25 pool.

**The documents that depth recovers are often not new to the dense retriever.** We matched each BM25 deep relevant document (BM25 rank 31–100) to its mxbai rank and asked whether it entered the fused top-10 at K100. On FiQA, 132 of the 183 BM25 deep relevant documents are already in the mxbai top 30; those 132 supply 41 of the 43 BGE entrants and 34 of the 38 Qwen entrants. On NFCorpus, the mxbai top-30 bucket is 204/692 of the deep relevant documents but supplies 19/27 BGE entrants (33/40 for Qwen). SciFact is small but consistent: all 3 BGE and all 7 Qwen entrants were already in the mxbai top 30. The reverse direction is much weaker: FiQA has 238 dense deep relevant documents, but only 7 enter the BGE top-10 (4 from the BM25 top 30); NFCorpus has 1,265, with 23 entrants. The asymmetry is what the “BM25 has more headroom” account misses: BM25 depth is often recovering documents that the dense retriever had already placed in its shallow pool, so the apparent first-stage disagreement is partly a disagreement about ordering, not about whether the document is findable.

**The common-query subset is not the whole effect.** Partitioning FiQA into four mutually exclusive strata by whether each retriever gains a new relevant document gives 68 both, 84 BM25-only, 119 mxbai-only, and 377 neither. Their contributions to the +.01443 BM25−mxbai depth difference are +.00297 (20.6%), +.00978 (67.8%), −.00156 (−10.8%), and +.00324 (22.5%). The 68 common queries therefore carry only about one fifth of the net; the BM25-only queries carry two thirds. On NFCorpus the common stratum is 122 queries and carries 86.0% of the +.00756 difference. These are descriptive net allocations, not causal shares; the negative stratum is why they do not add to 100% in a simple reading. The lesson is that “where both retrievers have headroom” and “where only one does” are different populations, and a paper that evaluates only the intersection can miss most of the effect on FiQA.

**Candidate and score effects interact on NFCorpus.** The average decomposition hides `I = G_D − G_C − G_B + G_A`. SciFact gives −.00204 [−.01749,+.01270] (p=.790) and FiQA −.00207 [−.01767,+.01321] (p=.788), both unresolved. NFCorpus gives **+.01303 [+.00259,+.02340]**, bootstrap p=.0133, Holm p=.0397. The interventions are therefore not separable there: changing the score source hurts less when the candidate source also changes. We report candidate and score as joint determinants, and label the additive numbers average effects rather than a structural decomposition.

**Controlling the first-stage order isolates separability.** The candidate×score 2×2 changes both the document set and the order. We therefore fixed the FiQA BM25 top-100 set per query and the pure-reranker scores, and reordered the same 100 documents by `w·z(BM25)+(1−w)·z(mxbai)`. K100 is identical across arms; only the K30 subset changes. For BGE the depth gain falls monotonically from +.0353 [.0239,.0478] at pure BM25 order to +.0107 at w=.75, −.0046 at w=.5, −.0054 at w=.25, and −.0095 [−.0132,−.0061] at pure mxbai order. Qwen shows the same direction but is flatter (+.0432 to −.0043). First-stage recall@30 rises from .381 to .482 over all 648 queries (198 have no positive qrels; .548 to .693 over the 450 evaluable queries) and the first-stage/BGE Spearman correlation from .386 to .655; the deep-vs-shallow BGE win rate falls from .782 to .519 on deep-positive queries. The monotone sweep is the cleanest evidence that a K30 subset already easy for the dense retriever removes most of the value of K100, with the document set and reranker held fixed. A random-order arm gives a much larger gain (+.209), but its K30 candidates are nearly random, so it is a manipulation check, not a quality-matched baseline.

**The reranker-only family has a consistent sign pattern.** Across three datasets and three settings (mxbai+BGE, BM25+BGE, BM25+Qwen), the pure reranker's K30→K100 gain is negative for mxbai+BGE on all three (SciFact −.0128, NFCorpus −.0182, FiQA −.0157) and positive for BM25+BGE (+.0088, +.0018, +.0353) and BM25+Qwen (+.0161, +.0062, +.0435). The nine tests reuse query sets, so a Holm adjustment is a sensitivity check, not nine independent replications; after it, SciFact's mxbai+BGE cell is unresolved (Holm .090), while the FiQA BM25 cells and the NFCorpus mxbai cell remain resolved. The pattern is the reranker-only counterpart of the fused 2×2, and it shows that the depth sign follows the candidate pool and reranker rather than the dataset name.

**Constructing the shallow prefix reverses the gain.** We also held K100 fixed as a round-robin union of the BM25 and mxbai top-100 lists and built K30 from `n` BM25 documents plus `30-n` mxbai documents. On FiQA the depth gain falls from +.109 at 30+0 to +.037, +.000, −.020, −.025, and −.032 at 0+30; NFCorpus falls from +.023 to −.015 (non-monotone only at the last point), and SciFact from +.027 to −.009. Mean K30 nDCG rises from .354 to .495 on FiQA while K100 is fixed at .463, so the sign of the gain is a property of the shallow prefix, not of the total pool. The BGE relevant-vs-nonrelevant win rate inside K30 falls from .944 to .843 on FiQA and .815 to .718 on NFCorpus. This construction is a manipulation, not a retriever; its K100 is a mixed union rather than either standard pool.

**A second dense retriever does not reproduce a positive depth gain under BGE.** Our first E5-large-v2 analysis contained a K30 bug: it sorted all 100 BGE scores and then discarded documents whose *initial* rank exceeded 30, so K30 could contain fewer than ten documents. Re-evaluating only the first 30 candidates fixes the comparison: SciFact K30→K100 .7322→.7333 (+.0011 [−.0125,+.0166]), NFCorpus .3585→.3427 (**−.0158 [−.0244,−.0076]**), SciDocs .1863→.1794 (**−.0069 [−.0107,−.0030]**), and FiQA .4451→.4499 (+.0048 [−.0062,+.0155]). Equal-z E5+BGE fusion is positive only on FiQA (+.0116 [+.0070,+.0162]); NFCorpus is −.0011, SciDocs +.0010 (ns), and SciFact −.0019. Absolute E5 levels are lower than mxbai+BGE (.3427 vs .3976 on NFCorpus; .1794 on SciDocs; .4499 vs .4866 on FiQA), so this is not “E5 is better.” The earlier claim that E5 confirms a positive depth effect on NFCorpus, SciDocs, and FiQA was produced by the K30 bug and is withdrawn. E5's corrected K30/K100 recall is .254/.338 on NFCorpus, .318/.449 on SciDocs, and .597/.745 on FiQA. SciDocs is a new scientific-document task but its low absolute nDCG makes it a directional check rather than a second high-quality benchmark; ArguAna is a separate mxbai+BGE distribution-shift check reported in §4.6, with no Qwen or BM25-pool run. The E5 exercise therefore shows that a second encoder can remove the apparent gain, not that the effect is universal in either direction. On the same E5 pools, Qwen3-Reranker-0.6B reverses the NFCorpus sign: Qwen K30→K100 .3923→.3976 (**+.0054 [+.0007,+.0104]**) versus BGE −.0011, and Qwen−BGE total is +.0065 [+.0025,+.0107]. SciFact remains unresolved under Qwen (+.0013 [−.0052,+.0080]). On FiQA, Qwen also deepens positively (.4484→.4583, +.00995 [+.00490,+.01513]) but less than BGE on the same pool (+.01164), and Qwen−BGE is unresolved (−.00169 [−.00728,+.00402]). On SciDocs, Qwen resolves a positive gain (.2176→.2199, +.00234 [+.00042,+.00437]) while BGE is unresolved (+.00098 [−.00044,+.00244]); Qwen−BGE is +.00136 [−.00072,+.00349] and is unresolved. The E5 pool therefore has no reranker-independent sign either.

**The pipeline is internally consistent.** A combined 69,184-check audit verifies query counts, unique qids, K30 prefix/K100 score identity, per-query diagonal equality, the four-strata sum, the interaction identity, and the provenance bucket sum (30,573 cross checks and 38,611 E5 checks). All pass; the maximum cross diagonal deviation is 2.22×10⁻¹⁶. A wrapper, `scripts/test_full_pipeline.py`, runs both audits and adds 23 structural checks over the artifact families; all 23 pass. The audit compares A30 with dense A30 and D100 with BM25 D100; A100 and D30 are different operating points and are not forced equal. Missing BGE scores now raise instead of silently becoming zero (all current datasets have zero missing).

**Effective weight drifts, but freezing it does not recover the gain.** Equal-z fixes the standardized weight at λ=1; because ranking is equivalent to `d + (σ_d/σ_BGE)·b`, the raw-space relative weight can still drift. The median per-query K30→K100 change is +7.2% (SciFact), +13.0% (NFCorpus), and +8.6% (FiQA). We therefore froze each query’s K30 effective weight, expanded to 100 candidates, and recomputed the raw-score ranking: the gains are +.000915 [−.000312,+.003155], +.002398 [−.000642,+.005498], and +.001260 [−.000136,+.002980], none resolved. This matches the C−A direction of the normalization 2×2. The drift contributes to ranking changes but is not sufficient to explain the depth gain. Top-10 replacement from K30 to K100 is 4.5%, 8.1%, and 4.9% under equal-z; the earlier 8.9/16.2/9.9 figures double-counted replacements. A raw-score fusion at the median K100 λ_eff changes the operating point rather than recovering a deployable gain, so we treat λ_eff as a diagnostic, not a method.

### 4.3 Calibration does not transfer

A single global λ per K, selected on the other RETECO folds, helps in-domain at K40–K75:

| K | Equal-z | Global CV | Δ | Oracle λ | Oracle |
|---:|---:|---:|---:|---:|---:|
| 30 | .262416 | .261063 | −.001353 | 1.45 | .266945 |
| 40 | .265235 | .267551 | +.002316 | 1.50 | .271693 |
| 50 | .266455 | .271975 | +.005520 | 1.70 | .272956 |
| 60 | .267352 | .271775 | +.004423 | 1.65 | .272450 |
| 75 | .269873 | .272510 | +.002637 | 1.65 | .273215 |
| 100 | .271695 | .270574 | −.001121 | 1.80 | .272929 |

At K50 the cross-fitted global weight reaches .271975, slightly above K100 equal-z .271695, with 51.4% fewer BGE tokens. That is the strongest in-domain efficiency result in the study. It is also where the external test matters:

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

Only SciFact K30 has a positive point estimate of non-trivial size, and its interval crosses zero. FiQA is effectively zero at both ends. The intervals that exclude zero are negative, on NFCorpus. A global weight is an in-domain tuning knob, not a depth substitute.

### 4.4 Cost

Benchmark: 100 RETECO queries, dense top-100 fixed, BGE-M3 fp16, one window, max length 512, batch 8, five interleaved repeats on one shared RTX 3090.

| K | Tokens | Median seconds (range) | Tokens vs K100 | Time vs K100 | Peak MiB |
|---:|---:|---:|---:|---:|---:|
| 30 | 1,219,755 | 28.09 (24.24–37.32) | 29.8% | 31.6% | 1,181 |
| 50 | 2,036,713 | 54.77 (41.42–62.17) | 49.7% | 61.6% | 1,181 |
| 60 | 2,445,770 | 73.31 (47.24–76.00) | 59.7% | 82.5% | 1,181 |
| 75 | 3,058,394 | 72.21 (63.12–93.15) | 74.7% | 81.3% | 1,181 |
| 100 | 4,096,778 | 88.87 (82.16–122.36) | 100% | 100% | 1,181 |

K50 uses 49.7% of K100’s tokens and 61.6% of its median time. K60 uses 59.7% of tokens and 82.5% of time. Peak memory is flat because batch shape, not K, controls it. The K75 median is below K60 due to scheduling noise on the shared GPU; we do not interpret that inversion as a real cost curve.

A paired query bootstrap does not support treating K75 as quality-equivalent to K100: K75−K100 equal-z is +.001877 [−.000410, +.005079] on SciFact, +.001111 [+.000226, +.002192] on NFCorpus, and −.000221 [−.001705, +.000877] on FiQA. SciFact and FiQA intervals cross zero; NFCorpus is significantly higher at K75. None of the three establishes equivalence, so K75 remains a cost option, not a validated replacement.

Full BEIR K100 runs (300/323 queries, 30,000/32,300 pairs, batch 8) took 559.3 s / 11.71M tokens (SciFact) and 616.6 s / 12.78M tokens (NFCorpus), at 1,271 MiB peak. FiQA (648 queries, 64,800 pairs) took 746.3 s / 15.47M tokens; its peak was not recorded. These are reranker timings; dense retrieval and corpus embedding are separate, so they are not directly comparable to the RETECO per-pair benchmark.

### 4.5 Headroom and deep positives

Candidate headroom is the oracle nDCG gain available from extending the retrieved pool to 100, computed with qrels. It is a diagnostic, not an inference-time feature.

| Dataset | Queries | Oracle30 | Oracle100 | Recall30 | Recall100 | Relevant only beyond rank30 | Fusion gain | Capture |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| RETECO | 1,211 | .554684 | .711659 | .4963 | .6611 | 499 queries | +.009278 | 5.9% |
| SciFact | 300 | .945377 | .962044 | .9450 | .9617 | 5 queries | +.000701 | 4.2% |
| NFCorpus | 323 | .584934 | .696897 | .2746 | .3761 | 200 queries | +.000122 | 0.1% |
| FiQA | 648 | .698433 | .812468 | .6546 | .7811 | 187 queries | +.002284 | 2.0% |

SciFact is a ceiling case: 94.5% of relevant documents are already in the top 30. NFCorpus is an instructive case: its oracle headroom is +.112 and 200 of 323 queries have at least one relevant document beyond rank 30, but the fusion gain is +.0001. FiQA is the strongest external counterexample to a pure availability story: 13.95% of its judged relevant documents are deep (238/1,706), 187 of 648 queries have one, and the oracle rises +.114, yet fusion captures only 2.0%. The deep relevant documents exist; their BGE scores are not separated enough from the shallow non-gold documents to change the top-10. A direct check makes this concrete: only 7 of FiQA's 238 mxbai deep positives (2.94%) enter the full-100 top-10, and the query-macro BGE win rate against shallow non-gold documents is 48.1%. With BM25 as the first stage there are fewer deep positives (183 over 152 queries), but 43 (23.50%) enter and the win rate is 78.2%. The deep set is not merely smaller or larger; it is differently separable under BGE.

To control query difficulty, we repeated the comparison only on queries where both first stages contain a deep positive (rank 31–100, gold) and a shallow non-gold competitor (rank 1–30): 68 FiQA and 120 NFCorpus queries (SciFact has one). Crossing positive source with competitor source and fixing the reranker gives a four-cell decomposition of the pairwise win rate; ties count 0 initially.

| Dataset | Reranker | Q | A | B | C | D | Positive | Competitor |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| FiQA | BGE | 68 | .506 | .543 | .701 | .715 | **+.1834** | +.0253 |
| FiQA | Qwen | 68 | .552 | .667 | .695 | .790 | **+.1332** | **+.1053** |
| NFCorpus | BGE | 120 | .334 | .397 | .423 | .477 | **+.0846** | **+.0584** |
| NFCorpus | Qwen | 120 | .319 | .475 | .385 | .516 | **+.0539** | **+.1430** |

BM25’s deep positives are easier for both rerankers to separate even on the same queries. The mechanism differs by reranker: BGE’s FiQA gain is mostly a positive-source effect (+.1834) with a small competitor term, whereas Qwen also benefits from a harder competitor set (+.1053). On NFCorpus the pattern reverses in magnitude, with Qwen far more competitor-sensitive (+.1430 vs +.0584). The Qwen−BGE difference in the competitor effect is +.0800 [+.0541,+.1064] on FiQA and +.0846 [+.0619,+.1089] on NFCorpus; the positive-effect difference is −.0502 and −.0307. With ties counted 0.5 the pattern is unchanged. This is exploratory (common-query selection, no multiplicity correction, one SciFact query), but it supports the candidate-separability account rather than a corpus-level constant.

The deep-positive competition confirms this at document level. On RETECO, a deep relevant document beats a shallow non-gold document in 55.3% of domain-macro comparisons, but the pair-weighted rate is 50.1% (query CI [.497, .549]); it clears the shallow 10th score 39.7% of the time, and enters the top 10 only 4.9% of the time. In the full 100-pool fusion, 37 deep relevant documents enter, but 329 distinct deep non-gold documents enter at least one top-10 and 25 shallow relevant documents are displaced over 24 queries. The 499-query subset with a deep positive contains 120 entrants and 15 displaced shallow positives. The net nDCG effect is the difference between those flows, not the number of “new relevant candidates.”

An extreme-tail audit of 20 deep non-gold documents that actually entered a full-100 top-10 found 4 relevant, 8 partial, and 8 off-topic. This is a failure-finding sample, not a prevalence estimate, and it is a single AI annotator, not human adjudication.

A follow-up random audit sampled 100 of the 329 entering non-gold documents (the parent pool spans 263 queries; the sample covers 96 distinct queries; seed 20261213). Two independent AI annotators saw only the query and a 2,500-character excerpt; a third pass adjudicated the 10 disagreements. Observed agreement is 90% (Cohen's κ=.824), and the final labels are 17 relevant, 58 partial, 25 off-topic: 17% strict relevant (Wilson 95% 10.9–25.5%) and 75% relevant-or-partial (65.7–82.5%). The random entrant pool is therefore mostly topically related, but a quarter is genuinely off-topic; the extreme-tail 4/8/8 rate is not the population rate. The estimate is model-assisted, truncation-biased toward `partial`, and conditional on entering the full-100 top-10. A human two-annotator replication is still required for a benchmark claim.

### 4.6 Fixed-budget selection, decomposition, and exact oracle

A budgeted system chooses *which* documents receive the expensive score. Let \(L_r\) be the mxbai, E5, and BM25 ranked lists truncated at 100. We use **standard truncated three-way RRF**,
\[
S_{\mathrm{RRF}}(d)=\sum_{r\in\{\mathrm{mxbai},E5,\mathrm{BM25}\}}\frac{1[d\in L_r]}{60+\operatorname{rank}_r(d)},
\]
with missing ranks contributing zero. The candidate pool is open: all 100 mxbai candidates are eligible, not only the top 30. The selected budget (25 or 40) is reranked with BGE or Qwen and fused with the same equal-z-plus-support score used above. The earlier fixed-head protocol (mxbai top-30 plus ten E5-ranked tail documents) and the legacy E5+BM25 RRF with rank-1000 fallback are kept only as labelled comparisons.

| Dataset | Reranker | Sequential K25 | RRF K25 | K100 equal-z | K100+E5 | RRF K25−K100−E5 (95% CI) |
|---|---|---:|---:|---:|---:|---:|
| FiQA | BGE | .487961 | **.497397** | .486642 | .492442 | +.004955 [−.000022,+.009890] |
| FiQA | Qwen | .483777 | **.495120** | .477909 | .490160 | +.004961 [+.000505,+.009361] |
| NFCorpus | BGE | .399424 | **.401021** | .397591 | .401257 | −.000235 [−.005420,+.005365] |
| NFCorpus | Qwen | .404356 | **.409225** | .405942 | .406578 | +.002647 [−.001702,+.007826] |
| SciFact | BGE | .774764 | **.775105** | .773250 | .776663 | −.001558 [−.004983,+.000944] |
| SciFact | Qwen | .775823 | **.777077** | .773937 | .776900 | +.000177 [−.008960,+.007687] |

RRF K25 also improves over sequential K25 on FiQA (BGE +.009436 [+.003390,+.015461], Qwen +.011344 [+.005645,+.017017]); the other four cells have intervals spanning zero. Only the two FiQA RRF K25 results approach or exceed the stronger K100+E5 baseline: the Qwen interval resolves, while the BGE interval slightly contains zero. This is a more honest six-cell statement than the earlier fixed-head K40 table: open-pool selection is promising on FiQA only.

SciDocs gives a direct negative-transfer check. With the selector, budget, and fusion frozen from FiQA, its mean nDCG@10 is .227742 at K25 (18.062 head and 6.938 tail documents on average), compared with .229628 for sequential K25, .229831 for K100 equal-z, and .230458 for K100+E5. The paired RRF K25−K100+E5 difference is **−.002716 [−.004922,−.000525]** (p=.0142); K25 is also unresolved against K100 (−.002089 [−.004657,+.000460]) and sequential K25 (−.001886 [−.004635,+.000869]). It exceeds only K100+BM25-support20 (.226881) by +.000861 [−.001541,+.003334]. The full budget curve makes the failure clearer: RRF rises from .211224 at K=10 through .220705 (15), .223466 (20), .227742 (25), .228392 (30), .228520 (40), and .228920 (50) to .230458 (100), while sequential K10–K50 remains between .229556 and .232008 and meets RRF only at K=100 (.230458). The frozen selector is thus below sequential at every intermediate budget, not just at K25. SciDocs has low absolute nDCG (~.23) and sparse qrels, so this is a distribution-shift check rather than a high-quality benchmark, but it rules out a universal K25 claim.

ArguAna (BEIR argument retrieval; 1,406 queries, 8,674 arguments, one relevant document per query) is a further distribution-shift check with only BGE on the mxbai top-100 pool. The 2026-12-15 correction removes each query's same-ID document from every candidate list: 1,298/1,406 queries had a self-match, and each retriever's top-101 was filtered before truncating to 100. The corrected frozen RRF K25 selector scores .680489, below sequential K25 .695157 (−.014668 [−.020896,−.008675], p=.0002) and below both support baselines (support20 .689721, −.009231; support10 .690822, −.010332), while the comparison with K100+E5 .685199 is unresolved (−.004709 [−.010186,+.000429]). It is also below plain K100 .683405 in point estimate. The earlier .471528/.479527 table was produced by leaving self-matches in the candidate lists and is withdrawn. ArguAna therefore reinforces negative transfer of the frozen K25 selector, not a new replication of the depth effect. Stage timing for the corrected run was BM25 257.6 s, mxbai 131.0 s, E5 98.0 s, and BGE 24.3 s for 1,298 newly exposed pairs; model loading, I/O, and a separate K25 timing are excluded.

### 4.7 Calibration, set-level selection, adaptive heads, and local exchange

Holding the candidate set fixed at the frozen global RRF K25, we compared six calibration rules: Pool Z (the reference: mean and standard deviation on the selected pool), Head Z (mean and standard deviation fixed from mxbai ranks 1–30), Dense100 (dense statistics from the full mxbai top-100), Robust Z (median and 1.4826×MAD on the pool), Rank Fusion (within-pool reciprocal-rank fusion of dense, reranker, and E5 ranks), and a logistic Learned Calibration trained leave-one-dataset-out on the primary collections. Table 4.7a gives nDCG@10; all comparisons are paired query bootstraps against Pool Z.

| Dataset | Reranker | Pool Z | Head Z | Dense100 | Robust Z | Rank fusion | Learned |
|---|---|---:|---:|---:|---:|---:|---:|
| FiQA | BGE | .497397 | .492793 | .495445 | .494295 | .476870 | .493082 |
| FiQA | Qwen | .495120 | .491948 | .493923 | .495988 | .480233 | .490572 |
| NFCorpus | BGE | .401021 | .403528 | .402180 | .398984 | .401347 | .401530 |
| NFCorpus | Qwen | .409225 | .406416 | .409109 | .406443 | .409790 | .411470 |
| SciFact | BGE | .775105 | .774896 | .775016 | .774954 | .764079 | .769955 |
| SciFact | Qwen | .777077 | .773879 | .773652 | .774282 | .766825 | .768165 |

No calibration variant consistently beats Pool Z. Resolved differences are negative: FiQA BGE Head Z −.004604 [−.009190,−.000153] and Rank Fusion −.020527 [−.031927,−.010301]; SciFact Qwen Head Z −.003198 [−.007403,−.000119], Dense100 −.003425 [−.007589,−.000300], and Learned −.008913 [−.017494,−.000273]. NFCorpus Qwen Learned is +.002244 [−.000582,+.005227] and unresolved. Pool Z is the conservative default; Head Z additionally reranks the union of the top 30 and the selected set (38.06 documents on FiQA at K25, not 25).

A corrected set-level LightGBM selector (`learned_set_selector.py`) uses only first-stage features and leave-one-dataset-out validation to choose the 25-document RRF set. The 2026-12-15 fix corrects the inside-set exchange-label sign and evaluates the full 25×75 grid (1,875 swaps per query per reranker; 2,383,125 total pairs) with fixed top-100 statistics and separate BGE/Qwen utility labels. With binary qrel relevance labels, FiQA BGE loses −.007408 [−.012695,−.002194] and FiQA Qwen −.005778 [−.011156,−.000798]; the other four cells are unresolved (NFCorpus +.000636/−.000977; SciFact +.001852/+.001462). Corrected utility labels are no longer catastrophically negative, but the learned selector is still below RRF K25 in all six cells: absolute nDCG is FiQA .496195/.484401, NFCorpus .398523/.405974, and SciFact .764209/.776281 (RRF K25 .497397/.495120, .401021/.409225, .775105/.777077). The earlier 25×12 results and their −.149579/−.576138 values are withdrawn.

The corrected marginal-utility pilot now audits BGE/Qwen report identity and yields distinct results: FiQA RRF K25 .494334/.491927 versus utility .491118/.489343; NFCorpus .400731/.408471 versus .399836/.403235; SciFact .776482/.776629 versus .776087/.776871. The earlier BGE=Qwen duplicate artifact is invalid.

A protected-head grid evaluates `C_{K,H}=D_{1:H} ∪ Top_{K-H}(RRF(d), d in D_{H+1:100})` for K∈{15,20,25,30,40} and H∈{0,5,10,15,20,25}. At H10/K25, FiQA reaches .493616/.491357 (BGE/Qwen), above sequential K25 (.487961/.483777) with resolved gains (+.005655/+ .007581) but below global RRF K25 (.497397/.495120; −.003781/−.003763, resolved). NFCorpus gives .400460/.408047, SciFact .776721/.778162, SciDocs (BGE) .228101, and corrected ArguAna (BGE) .688699. H=0 reproduces global RRF and H=K reproduces sequential selection exactly. The protected rule is not a general replacement for RRF, particularly on SciDocs and ArguAna where it is below sequential selection.

The global K25 candidate/scale decomposition (replacing the earlier fixed-head K40 prototype) resolves candidate effects on FiQA for both rerankers (BGE +.005957 [+.001867,+.010069], Qwen +.007670 [+.003373,+.011949]) and a scale effect on FiQA Qwen (+.003674 [+.000391,+.007044]) and SciFact Qwen (+.002485 [+.000088,+.005765]); the other components have intervals crossing zero. A first-stage adaptive-head selector over H∈{0,5,10,15,20,25} is unresolved against fixed H=0 in all six cells and does not realize the label-aware oracle headroom. A local exchange selector starting from sequential K25, predicting single-swap utility from first-stage features and allowing at most 3–5 swaps, is negative on FiQA/NFCorpus/SciFact BGE and has only one non-resolved positive point estimate (SciFact Qwen B5 .781237 vs RRF .777077). Adaptive and local policies therefore remain exploratory.

Dynamic-budget and direct-triage results also remain negative after the audit. The budget regressor at λ=.005 still selects 49–56 documents and loses to fixed K25 in four of six cells; a leak-free direct-triage policy (unscored documents' true reranker scores set to sentinels do not change output; 18 checks) loses quality at r=20, with r=0 exactly reproducing full K25. Query-strata analysis shows K25 is at least tied with K100+E5 on 92.4%/93.8% of FiQA queries but strictly better on only 16.5%/16.4%; the low-budget default is a tie-heavy choice, not a deployable query-level predictor.

### 4.8 Real component timing on SciFact

`end_to_end_benchmark.py` measures the actual query path on SciFact (5,183 documents, 20 queries, shared RTX 3090, CUDA 1, BGE/Qwen batch 2, one window: BGE 512 tokens, Qwen 1,024 tokens). Each stage is measured independently; the composed path sums both dense encoders, both retrievals, RRF selection, and reranking, but excludes corpus encoding, index construction, model loading, and serving overhead. The corpus and query counts are deliberately small and the GPU was shared, so these are component measurements, not an SLA.

| Component | Mean / p50 / p95 (ms) | Other measured values |
|---|---:|---|
| BM25 query | 16.1 / 13.6 / 31.0 | index build 1.180 s |
| mxbai corpus encoding | — | 68.47 s for 5,183 documents |
| mxbai query encode / retrieval | 43.8 / 41.0 / 79.9 ; 24.6 / 23.6 / 40.2 | query encode peak 746.1 MiB |
| E5 corpus encoding | — | 68.64 s for 5,183 documents |
| E5 query encode / retrieval | 38.8 / 37.8 / 66.2 ; 25.5 / 25.7 / 38.9 | |
| RRF selection | 0.145 / 0.126 / 0.152 | K25 candidate set |
| BGE rerank K25 / K100 | 414.9 / 398.2 / 569.0 ; 1545.3 / 1532.6 / 2204.6 | 500 / 2,000 pairs; 204,130 / 777,949 tokens; peak 1,114.2 MiB |
| Qwen rerank K25 / K100 | 1285.8 / 1193.5 / 1876.4 ; 4975.4 / 4879.8 / 6483.4 | 500 / 2,000 pairs; 229,623 / 855,495 tokens; peak 2,557.4 MiB |

The composed query path falls from 1,694.3 to 563.9 ms for BGE (−66.7%) and from 5,124.4 to 1,434.8 ms for Qwen (−72.0%) at K100 vs K25; the reranker stage alone falls by 73.2% and 74.2%, and reranker tokens by 73.8% and 73.2%. Storage is also measured: the SciFact zip is 2.82 MB, `corpus.jsonl` 8.11 MB, model directories are 671.3 MB (mxbai), 1,341.3 MB (E5), 2,293.2 MB (BGE), and 1,207.5 MB (Qwen), and each dense corpus embedding is 21.23 MB; no persistent dense index was written and BM25 index memory was not measured. CPU concurrency is only a 20-query check: BM25 at 1/2/4 workers gives 75.15/57.00/51.66 qps, and selection gives 4,114/6,470/4,700 qps. GPU concurrency and a served end-to-end system remain unmeasured.


### 4.9 Second-phase utility-aware study (2026-12-15)

A follow-up protocol fixes the budget at K=15 and separates the two-way RRF baseline from a two-stage selector over the mxbai top-100: stage one takes the three-way RRF top-25 with E5 and BM25 ranks supplying support; stage two scores those 25 by `Z25(s_M)+P(r_E)+P(r_B)`, keeps 15, reranks them with BGE or Qwen, and fuses the final 15 by `Z15(s_M)+Z15(s_CE)+P(r_E)` without BM25. The reranker-averaged nDCG@10 changes from .48785 to .49297 on FiQA, .40626 to .40576 on NFCorpus, and .77269 to .77521 on SciFact (macro .55560 to .55798); BGE-only and Qwen-only means are in the artifacts. The E1 decomposition over 2,542 reranker-query cells closes to 2.08e-16: new relevant entrants contribute +.010170, removed relevant documents -0.003965, and shared-document rank changes -0.003826. The factorial candidate/normalization split gives macro candidate +.003557, normalization-at-baseline +.000535, normalization-at-two-stage -.000643, and interaction -.001177 (identity residual 8.7e-19). On the 82 shared-relevant exits from the top ten, 46 are primarily caused by new unjudged entrants and 32 by new relevant entrants; a provisional single-auditor review of 23 pairs labels 11 relevant, 7 partially relevant, and 5 not relevant, so unjudged is not a synonym for non-relevant.

The label-aware oracle is a hindsight ceiling, not an online score: K15 ideal-pool oracles are .8125/.6969/.9620, while an online full-mxbai-100 baseline reaches .4913/.4039/.7768. Exchange-utility diagnostics show weak predictability of incoming contribution and weak component-level linear signal (E7-E12). Under the fixed K=15 budget, V1 per-document utility selection scores .549994 macro, V2 decomposed local exchange .558825 (vs two-stage .000381 [95%-CI -.002785,+.003465]), and V3 two-round CE allocation .557225 (-.000947 [-.002245,+.000148]); none clears the prespecified +.003 same-budget target, and V4 is skipped because the protocol requires a positive prior signal. The exact decomposition, axis, oracle, utility, and method widgets are in `results/analysis/two_stage_*_20261215.json.gz`, `oracle_reference_20261215.json.gz`, `utility_hypotheses_20261215.json.gz`, `two_round_budget_20261215.json.gz`, `utility_aware_methods_20261215.json.gz`, and `budget_sweep_20261215.json.gz`; scripts and the 151-check utility test plus the 1,038-check multi-budget test are listed in the report.

**External checks and expanded budgeted benchmark.** Three 200-query BEIR probes (Quora, NQ, DBPedia-Entity) used restricted BM25 top-100 unions (19,047, 19,593, and 18,469 documents); dense and reranker models scored only each union, so these are not open-corpus dense top-100 protocols. On Quora two-stage K15 does not improve on two-way RRF K15: BGE .809092 vs .811415 (−.002322 [−.007050,+.000889]) and Qwen .804950 vs .805541 (−.000590 [−.003526,+.002091]); both intervals contain zero. On NQ two-stage vs two-way is −.000911 [−.005772,+.003535] (BGE) and +.000650 [−.000575,+.002355] (Qwen); two-stage is below K100+E5 on both rerankers (−.019237 [−.032314,−.007392] and −.015258 [−.026939,−.005224]). On DBPedia-Entity the two-stage vs two-way differences are +.000023 [−.002670,+.002632] (BGE) and −.001685 [−.005020,+.001464] (Qwen); BGE two-stage is below K100+E5 (−.012641 [−.019556,−.006003]) and Qwen is unresolved. CQADupStack and Climate-FEVER were not run under the remaining disk, corpus-scale, and shared-GPU constraints; a full open-corpus Quora run was also started and stopped before its dense stage completed, and no open-corpus Quora result is claimed. The expanded SciFact benchmark measures two-way K15, two-stage K15, three-way K25, full K100, and a two-round split of two-stage K15 in one harness: with BGE/Qwen, two-stage K15 uses 121,388/137,773 reranker tokens versus 777,949/855,495 at K100, selection mean latency is .246 ms, and the sequential query-path sum is 260.2/521.5 ms versus 1,219.0/3,332.6 ms at K100. That run has 20 queries on 5,183 documents on a heavily shared server (corpus encode 348.5/179.7 s versus 68.5/68.6 s in the quieter run), so it is a component record, not a served SLA. Probe and benchmark artifacts and scripts are listed in the report §13; the probes and expanded benchmark do not change the negative selector conclusion.
 To make the remaining human audit concrete, we prepared a blinded audit package of 189 disputed query–document pairs with two independently shuffled annotator sheets and no method or provenance fields; the package is **not completed** and contains no human labels.


**Budget robustness (K=10/20/25/40).** Repeating the same offline harness with stage-1 width max(25,K) gives two-stage versus two-way macro nDCG@10 of .555073 versus .548474 (K10), .557974 versus .556421 (K20), .559158 versus .557456 (K25), and .558096 versus .557855 (K40). The gain shrinks with K and the K25/K40 two-stage policy becomes exactly three-way RRF because every stage-1 document is reranked. V1 remains below two-stage at every budget; V2 stays above two-way but does not consistently beat two-stage; the whole-set oracle ceiling narrows from .567488 (K10) to .559781 (K40). Independent check `test_budget_sweep.py`: 1,038 checks, 0 failures; artifact `budget_sweep_20261215.json.gz`.

## 5. What Would a Method Need?

The results rule out two easy methods:

- **A single global λ per K.** In-domain K50 works, external transfer fails.
- **A per-query λ learned on the same depth.** P0 found it loses to equal-z out-of-fold; the feature importances were dominated by query length and score spread, not by a depth mechanism.

They do not rule out a method that decides *which* documents to score deeply. The diagnostic evidence points to two conditions that must hold for depth to help:

1. **Availability:** relevant documents exist beyond the current cut. This is not observable without labels, but dense-score decay and query ambiguity are weak proxies.
2. **Separation:** the cross-encoder assigns deep relevant documents scores that are distinguishable from shallow non-gold documents. NFCorpus fails this condition even though availability is high.

A deployable method would need to estimate separation *before* paying for all deep scores, for example by scoring a small stratified sample of rank 31–100 and predicting whether the deep score distribution is separated from the top-30 distribution. We have not validated such a selector. The earlier selective-scoring curve (contiguous depths 30/35/40/50/60/70/80/100) shows that contiguous depth is smooth but does not saturate: 70 documents recover 69% of the 30→100 gap, 80 recover 77%, and only 100 matches the full gain on RETECO. That is a budget curve, not a selector.

The fixed-budget results in §4.6 are a first step toward such a selector: standard three-way RRF selecting globally at K25 beats K100+E5 on FiQA (both rerankers, BGE interval borderline) but not on NFCorpus or SciFact, and on SciDocs it is significantly below K100+E5; neither the relevance learner nor the binary marginal-utility pilot beats RRF. The exact fixed-head oracle adds only +.0006–.0043 nDCG@10, concentrated in 2–18 queries, so the room for a tail selector is much smaller than the old greedy oracle suggested. We therefore present this as an exploratory prototype and a measurement of the exact headroom, not as a validated method contribution. A deployable version would need a set-level marginal-utility objective without the candidate's own reranker score, training on one collection and validation on a held-out collection; that is future work.

---

## 6. Discussion

**Why the earlier claim looked stronger.** RETECO and BRIGHT both have substantial candidate headroom and a fusion form that benefits from the larger pool. On these collections, the scale effect and the candidate effect have the same sign. On NFCorpus they have opposite signs; on SciFact both are near zero. On FiQA both are small and positive, but the total interval still crosses zero. A single-dataset study cannot see this.

**Why fixed reference is not a free fix.** Fixed-reference normalization recovers about half of the in-domain gain because it isolates the scale change. But it does not create separation: on NFCorpus, fixing the reference at 30 makes the result worse, and the RETECO-fitted weight is worse still. The normalization is a confound, not the mechanism.

**What “depth” means for a system.** If the reranker is the only stage that can promote a deep candidate, then depth is an accuracy intervention. If fusion already protects the top-10 from the reranker’s deep false positives, depth is mostly a recall intervention whose nDCG effect is small. The RETECO decomposition (admission +.0079, departure −.0021, retained +.0035) is consistent with the second view: fusion wins by avoiding exits, not by maximizing entries.

**Implication for benchmarks.** Reporting only nDCG@10 at the final depth conflates candidate availability, normalization, and reranker behaviour. At minimum, papers that change depth should report the fixed-reference 2×2 or an equivalent decomposition.

---

## 7. Limitations

- RETECO and BRIGHT are reused; SciFact, NFCorpus, FiQA, SciDocs, and ArguAna are external. All are public and may be in pretraining data.
- BEIR relevance is binary (SciFact, FiQA) or graded (NFCorpus); absolute nDCG is not comparable across datasets.
- The external runs use the public BGE-M3 checkpoint, while RETECO/BRIGHT use the frozen tuned checkpoint. The transfer is checkpoint-and-dataset, not dataset-only.
- The λ grid is 0–3 step .05. The oracle λ is in-sample and not deployable.
- External intervals are paired query bootstrap, not domain-cluster bootstrap. Domain-level uncertainty is not estimated for BEIR.
- The nine-cell reranker-only family is not an independent paired design: 2,271 unique queries yield 3,813 query-setting cells, and queries are reused across settings and cross cells. The bootstrap is conditional on the observed queries; Holm/BH are sensitivity checks, not nine independent replications.
- Reranker context lengths are not matched: BGE-M3 uses 512-token pairs in the primary pipeline and Qwen uses one 1,024-token pair. Documents are truncated at these limits, no length sweep was run, and token/wall-time numbers are protocol-specific.
- SciFact/NFCorpus/FiQA primary retrieval uses mxbai dense top-100; SciDocs adds the same mxbai/BM25 contrast but only with BGE. The model-pair checks use one BM25 configuration and one Qwen3-Reranker-0.6B model on two candidate-pool families; hybrid retrieval, other dense retrievers, other BM25 configurations, and other reranker sizes are untested. SciDocs has low absolute nDCG and sparse qrels, so it is a directional check. ArguAna adds a fifth external collection but only an mxbai+BGE check: no Qwen, no BM25-pool contrast, and no 2×2, so it too is a directional check; its self-match correction removes 1,298/1,406 query documents, and the corrected numbers supersede the earlier table. The historical report caches have no cryptographic model signature, so the BGE/Qwen identity audit detects slot swaps and duplicate caches but cannot independently prove the original model weights. The Qwen FiQA reports' internal `cross` blocks used candidate-local relevance labels; all Qwen FiQA numbers reported here are recomputed against the full qrels.
- The SciDocs Qwen−BGE depth-gain difference is +.001358 [−.000719,+.003493], unresolved; the earlier +.001994 was an arithmetic error and the “Qwen significantly better than BGE” claim is withdrawn. Qwen's own +.002338 gain remains.
- FiQA dense caches omit 420 positive labels over 244 queries. The constructed-competition and cross-dataset-multiplicity scripts now use official qrels; the corrected constructed curve still reverses sign (+.0991 to −.0256). SciFact/NFCorpus/SciDocs/ArguAna caches pass the audit.
- Most fixed-budget selection and calibration results are an offline replay over existing score caches; the separate SciFact component benchmark (§4.8) measures real stages but has only 20 queries on a 5,183-document corpus, uses a shared GPU, and excludes corpus encoding, model loading, and serving. Pool Z is the best calibration default; Head Z/Dense100/Rank Fusion/Learned were resolved negative in at least one cell, and the set-level relevance and exchange-utility learners fail under leave-one-dataset-out transfer. Dynamic-budget and direct-triage pilots also lose to fixed K25 in most cells. Candidate selection alone is unresolved in five of six standard-decomposition cells, neither learned selector beats RRF, and the method uses a second retriever whose encoding/index cost is not included in the 25/40-document budget. On SciDocs the frozen K25 selector is significantly below K100+E5, and the BM25-support K100 baseline does not beat K100+E5 on any primary cell; the FiQA gain is therefore a dataset-specific prototype, not a validated selector. The exact oracle is fixed-head and fixed-scale; open-pool or adaptive-scale oracles are not computed. On corrected ArguAna the frozen K25 selector is significantly below sequential K25 and support20/support10, while its comparison with K100+E5 is unresolved; the selection result is therefore FiQA-specific and does not transfer to SciDocs or ArguAna. The corrected exchange labels use the full 25×75 grid and the proper inside-set sign; the old 25×12 exchange table and the BGE=Qwen marginal artifact are invalid. Protected-head, adaptive-head, and local-exchange results are exploratory and do not consistently beat RRF.
- The 100-case audit uses two AI annotators and truncated excerpts; it is not human adjudication and not a prevalence estimate over all deep candidates.
- The RETECO GPU timing uses 100 queries, one window, batch 8, on a shared 3090; the SciFact component timing adds 20 queries, a 5,183-document corpus, and measured storage/CPU concurrency. Long-document multi-window scoring and served end-to-end latency remain unmeasured; GPU concurrency is quantified only in the expanded 20-query benchmark and is subject to shared-server load. TREC-COVID and Touché-2020 are restricted BM25-pool probes (4,370/4,845-document unions), not open-corpus replication, and no qrels were used for selection.
- Three 200-query restricted BM25-pool probes (Quora, NQ, DBPedia-Entity) were completed among the five requested new BEIR collections; CQADupStack and Climate-FEVER were not run, and a full open-corpus Quora attempt stopped before dense completion. The expanded SciFact benchmark is 20 queries with heavy shared-server contention and is not a served pipeline. The planned 150–200-pair human double-blind adjudication has not been performed; a blinded 189-pair package (`blind_audit_sheets_20261215.zip`) is prepared but unlabeled, and the 23-pair unjudged-competitor audit in this report is provisional single-assistant review only.
- The SemEval frozen system is a separate artifact; its live chain has not been shown stable. It is not used as evidence for the depth claim.
- The 20-case extreme-tail audit is single-annotator and failure-enriched.

---

## 8. Conclusion

Depth is not a free accuracy knob. On two collections, 30→100 reranking gives a small positive nDCG@10 gain; for the primary mxbai+BGE pipeline on three external BEIR collections it gives a null result, with every 95% interval crossing zero. The gain decomposes into a candidate-order effect and a score-scale effect that can have opposite signs. A global calibration weight selected in-domain does not transfer, and candidate headroom alone does not predict whether depth will help. Replacing the first stage with BM25 changes the sign on NFCorpus and enlarges the FiQA gain; crossing candidate source with first-stage score shows that the two jointly determine the depth gain (FiQA candidate +.0451, score −.0307; NFCorpus interaction +.0130 [.0026,.0234]). Qwen3-Reranker-0.6B leaves the SciFact/NFCorpus totals null on mxbai pools but yields a small resolved FiQA gain; on BM25 pools it resolves NFCorpus and FiQA, the latter at +.0202 even though Qwen's absolute nDCG is below BGE's. Cross-retriever matching explains why: on FiQA, 41/43 BGE entrants from BM25 deep candidates were already in the mxbai top 30, and a fixed-candidate sweep drives the gain from +.0353 to −.0095 as the initial order becomes more dense-like. On SciDocs the same asymmetry appears on a fourth collection: mxbai+BGE is flat (−.0001) while BM25+BGE gains +.0015, even though mxbai's absolute nDCG is much higher (.2299 vs .1646). The boundary is therefore a property of the retriever–reranker *pair and candidate pool*, not the corpus alone. The honest conclusion is conditional: deeper reranking helps when the new candidates are both available and separable under the specific scoring pair, and current systems do not know either condition before paying for the scores. Calibration and learning experiments on the frozen K25 set point the same way: Pool Z is the safest normalization, the corrected full-grid set-level learner does not beat RRF, and protected-head, adaptive-head, local-exchange, dynamic-budget, and leak-free direct-triage policies remain negative or unresolved.

Under a fixed budget, standard truncated three-way RRF selecting globally at K25 exceeds the K100+E5 baseline only on FiQA; on SciDocs the frozen selector is below K100+E5, and on corrected ArguAna it is below sequential K25 and both support baselines while the K100+E5 comparison is unresolved. Adding BM25 support terms to K100 does not yield a resolved positive gain on any primary collection, although support beats K100+E5 on ArguAna. Neither a learned relevance selector nor a binary marginal-utility classifier beats RRF; the corrected full-grid set-level learner also fails, protected-head gains over sequential selection on FiQA but not RRF, adaptive heads are unresolved, and local exchange is negative except for one non-resolved point estimate. The exact fixed-head oracle adds only +.0006–.0043 nDCG@10 (2–18 queries per cell), far below the old greedy oracle’s +.004–.008; the room for a deployable selector is real but narrow. The second-phase K=15 study (Section 4.9) confirms a positive two-stage average on FiQA and SciFact but a near-zero/negative normalization channel; its V1-V3 learners are negative or unresolved and its oracle is label-aware, so it does not establish a deployable selector either. On restricted BM25-pool probes, TREC-COVID is unresolved against K100+E5 (and Qwen K25 beats sequential K25) while Touché-2020 has Qwen K25 above K100+E5 but far below RRF-only, so there is no universal transfer. Quora, NQ, and DBPedia-Entity restricted probes likewise leave two-stage K15 versus two-way K15 unresolved on both rerankers. A 20-query SciFact component benchmark confirms a large K25/K100 time and token reduction (composed query path −66.7%/−72.0%), but it is not a served-system SLA. We therefore treat fixed-budget selection as a FiQA-specific prototype, not a validated method.

We release the decomposition, the negative transfer results, the fixed-budget selection results, and the cost protocol so that future depth/calibration claims can be checked against the same 2×2 design.

---

## Appendix A. Reproducibility

Artifacts and commands are listed in `docs/DEPTH_CALIBRATION_EXTERNAL_20261213.md` §12–13. The canonical JSON files are the source of every number in this draft; the Markdown tables are generated from them.

## Appendix B. Open items before submission

- Replace the AI audit with a human two-annotator replication of the 100-case random sample, and report a human prevalence estimate with the same sampling frame. The current 17/58/25 split is AI-assisted and truncation-biased.
- Add a second BM25 configuration and open-corpus runs for TREC-COVID and Touché-2020; the current runs are restricted BM25-pool probes, ArguAna has only mxbai+BGE, and the current E5 SciFact/NFCorpus/SciDocs/FiQA runs remain exploratory.
- The full-qrels audit and metric-identity tests are now in the artifact set; rerun them on every new cache before citing a number. Second-phase artifacts and scripts include `budget_sweep.py`, `test_budget_sweep.py`, `two_stage_selector.py`, `two_stage_decomposition.py`, `two_stage_axes.py`, `shared_ranking_causes.py`, `unjudged_doc_audit.py`, `oracle_reference.py`, `utility_hypotheses.py`, `two_round_budget.py`, `utility_aware_methods.py`, and `test_utility_analysis.py`. A deployable selector still needs a set-level marginal-utility learner that beats the same-information K100+E5 baseline on a held-out collection; the corrected full-grid learner, protected-head, adaptive-head, and local-exchange pilots do not meet that bar. Real component timing (§4.8) and the expanded budgeted benchmark (§4.9) are measured, but served end-to-end latency, GPU concurrency, full multi-window accounting, CQADupStack and Climate-FEVER, a full open-corpus Quora/NQ/DBPedia-Entity run, human double-blind adjudication, and a deployable utility-aware selector remain open. Restricted-probe and benchmark scripts/artifacts are `new_dataset_selection_analysis.py`, `quora_restricted_selection_20261215.json.gz`, `quora_pool_probe_summary_20261215.json`, `nq_restricted_selection_20261215.json.gz`, `nq_pool_probe_summary_20261215.json`, `dbpedia_restricted_selection_20261215.json.gz`, `dbpedia_pool_probe_summary_20261215.json`, `budgeted_system_benchmark.py`, `budgeted_system_benchmark_scifact_20261215.json`, and `test_external_and_system.py`.
- Expand the related-work citations beyond the current draft references (dense retrieval, cross-encoder reranking, BEIR, RRF, and the “drowning in documents” scaling result).
- Decide whether the paper is a short analysis paper (current draft) or a method paper; the latter requires a validated selector, which this draft does not have.
- Add the SemEval artifact as a separate system paper, not as a contribution of this paper.


## References

- Karpukhin, V. et al. (2020). Dense Passage Retrieval for Open-Domain Question Answering. EMNLP.
- Nogueira, R. and Cho, K. (2019). Passage Re-ranking with BERT. arXiv:1901.04085.
- Thakur, N. et al. (2021). BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of Information Retrieval Models. NeurIPS Datasets and Benchmarks.
- Cormack, G. V., Clarke, C. L. A., and Buettcher, S. (2009). Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods. SIGIR.
- “Drowning in Documents: Consequences of Scaling Reranker Inference.” arXiv:2411.11767, 2024. https://arxiv.org/abs/2411.11767
