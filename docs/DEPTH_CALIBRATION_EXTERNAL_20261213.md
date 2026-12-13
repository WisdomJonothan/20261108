# Depth or Calibration? External Validation, GPU Cost, and SemEval Freeze Stability

**Date:** 2026-12-13

**Status:** empirical report; not a paper draft and not a submission claim.

**Scope:** RETECO TRAIN (1,211 topics), BRIGHT (1,384), BEIR SciFact (300), BEIR NFCorpus (323), plus the frozen SemEval-2027 DEV system (519 topics).

## 0. Revision note

This report replaces the earlier informal claim that reranking depth gives a stable gain and that a global fusion weight can recover most of it. The corrected position is narrower:

- Depth helps on RETECO and BRIGHT, but **not** on the two untouched BEIR datasets.
- A RETECO-fitted global weight **does not transfer**; on NFCorpus it is significantly worse than equal weighting.
- Fixed-reference normalization is worth about half of the RETECO depth gain and about half of the BRIGHT 2×2 depth decomposition, but is negligible or negative externally.
- The frozen SemEval artifact is deterministic on replay; the live system has not been shown stable.
- A headroom diagnostic now separates the SciFact ceiling effect from NFCorpus, where relevant documents exist beyond rank 30 but BGE does not score them highly enough to realise the gain.

Two process corrections are recorded here so they are not repeated:

1. The first SciFact run was invalid: `--lambdas 0,0.05,3` was parsed as `start=0, stop=0.05, step=3`, leaving only λ=0. The corrected parser is `start,step,stop` with `np.arange(start, stop + 1e-9, step)`. All numbers below use the corrected run.
2. An earlier audit said the SemEval live repeat was blocked because the six cross-encoder checkpoints were unpublished. They are present locally with pinned MD5s. The actual blocker is different: the full live chain also needs the original Qwen3-8B/4B and the 4B/8B reranker weights. A 16 GB Qwen3-8B base checkpoint is present on the server, but the 4B-Instruct, Qwen3-Reranker-4B, Qwen3-Reranker-8B and Yuanbao checkpoints are absent. No live-repeat claim is made.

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

These rules are deliberately conservative. Four datasets with different qrel densities and candidate headroom are not enough to support a universal law.

## 2. Protocol

### 2.1 Data and labels

| Dataset | Split | Queries | Corpus | Relevance | Role |
|---|---|---:|---:|---|---|
| RETECO | TRAIN, 3-fold OOF | 1,211 | 13 domains | graded qrels, domain macro | in-domain development |
| BRIGHT | full released set | 1,384 | 12 collections | binary/graded per collection | reused external replication |
| BEIR SciFact | test | 300 | 5,183 | qrels/test.tsv, 0/1 | untouched external |
| BEIR NFCorpus | test | 323 | 3,633 | qrels/test.tsv, 0/1 | untouched external |

RETECO and BRIGHT were used in the earlier P0 analysis. SciFact and NFCorpus were not used to choose the depth, λ, or normalization rules in this report. They are therefore the only clean external checks here.

For BEIR, retrieval uses the corpus and queries only. Qrels are read after the ranking is fixed, for nDCG@10, and for the out-of-fold global-CV λ selection described below; the query's own label does not enter its own score or its fold's λ. No qrel or gold label enters dense retrieval, BGE scoring, or fixed-reference statistics. The RETECO-λ transfer uses no BEIR qrels at all.

### 2.2 Ranking pipeline

1. Dense retrieval: `mxbai-embed-large-v1`, cosine similarity, top-100 per query. The query prefix is `Represent this sentence for searching relevant passages: `; documents are mean-pooled without a prefix.
2. Reranking: `BAAI/bge-reranker-v2-m3` cross-encoder, fp16, max length 512, one window, batch 16 on the RTX 3090 timing run. The earlier RETECO/BRIGHT banks use the frozen tuned cross-encoder; the BEIR runs use the public base checkpoint, not a RETECO-finetuned one.
3. Fusion: per query, z-score the dense score and the BGE score over the scored candidate set, then sum with weight λ on BGE:
   `score = z(dense) + λ · z(bge)`.
   Equal-z means λ=1.
4. Fixed-reference: standardize BGE scores with the top-30 mean/std and dense scores with the top-100 mean/std, then sum. This isolates the score-scale change from the candidate-set change.
5. Global CV: one λ per K, selected on the other two RETECO folds (or, on BEIR, selected by 3-fold CV over queries), then applied out-of-fold. It is a single global number, not a per-query or per-domain weight.
6. RETECO-λ transfer: the λ selected on RETECO at the same K, applied unchanged to BRIGHT/SciFact/NFCorpus. This is a transfer test, not a refit.
7. Oracle: λ selected on the same evaluation queries. It is an upper bound only and is never presented as deployable.

### 2.3 Metrics and uncertainty

The metric is nDCG@10 with all judged positives in the ideal DCG. Dataset scores are macro-averages over queries; RETECO is additionally macro over 13 domains. Intervals are paired query bootstrap (4,000 draws) for the external BEIR runs, and the previously documented paired/domain bootstrap for RETECO/BRIGHT. Domain-macro point estimates and query-level intervals answer different questions; both are reported where available.

## 3. Headline cross-dataset result

| Dataset | N | Equal-z K30 | Equal-z K100 | Depth Δ (K30→K100) | 95% CI | Fixed-ref Δ at K30 | Best global CV Δ | RETECO-λ transfer |
|---|---:|---:|---:|---:|---|---:|---:|---:|
| RETECO TRAIN | 1,211 | .262416 | .271695 | **+.009278** | [+.004498, +.015005] | +.004525 | +.005520 (K50) | same as CV (in-domain) |
| BRIGHT | 1,384 | .158945 | .167307 | **+.008362** | not computed | +.004098 (2×2 scale) | — | +.004452 (K60) |
| BEIR SciFact | 300 | .772548 | .773250 | +.000701 | [−.004107, +.006272] | +.000134 | +.000067 (K30) | +.000940 (K30) |
| BEIR NFCorpus | 323 | .399844 | .400400 | +.000556 | [−.003906, +.005159] | **−.002923** | +.003818 (K50) | **−.010458** (K100) |

Notes:

- RETECO fixed-ref Δ is the K30 fixed-reference gain over equal-z. BRIGHT’s +.004098 is the scale component of the 2×2 rank/stat decomposition, not the same estimator; do not compare the two shares mechanically.
- BRIGHT has no paired depth interval in the current artifact, so the point estimate is reported without a CI.
- The RETECO interval is the shared-support bootstrap 95% interval; the external intervals are paired query bootstrap. The RETECO CV gain at K50 is in-domain and cross-fitted over the existing folds; it is not an external transfer result.
- The NFCorpus CV gain at K50 has interval [−.000710, +.008960]; it includes zero. The RETECO-λ transfer at K100 is negative with an interval that excludes zero.

The direction is clear. The depth gain that motivated the project is real on RETECO and BRIGHT, but it is **not reproduced** on SciFact or NFCorpus. On those datasets the point estimate is less than one thousandth of nDCG and the interval spans zero.

## 4. External datasets in detail

### 4.1 SciFact

SciFact has 300 test queries and 5,183 documents. Dense top-30 already gives .747279. Equal-z fusion raises that to .772548 at K30, a +.025269 gain over dense alone. The oracle over K and λ is only .774039 at K30, so the remaining ranking headroom is about .0015.

| K | BGE only | Equal-z | Global CV | RETECO-λ transfer | Oracle λ | Oracle |
|---:|---:|---:|---:|---:|---:|---:|
| 30 | .745438 | .772548 | .772615 | .773488 | 1.35 | .774039 |
| 50 | .737870 | .773547 | .769342 | .769041 | 1.10 | .773684 |
| 60 | .738282 | .773549 | .769482 | .768124 | 1.10 | .773675 |
| 75 | .736924 | .775127 | .773211 | .769746 | 1.00 | .775127 |
| 100 | .732601 | .773250 | .769760 | .770544 | 0.80 | .774856 |

Three observations:

- BGE alone **degrades** from .745438 at K30 to .732601 at K100 (−.012837). This is the same qualitative failure seen on RETECO.
- Fusion is flat: .772548 → .773250, +.000701, CI [−.004107, +.006272]. The K75 point is .775127, but that is a single point on a flat surface, not a trend.
- Global CV is worse than equal-z at K50–K100 (for example −.004204 at K50). The RETECO-fitted λ is also worse at K50–K100. At K30 the transfer gain is only +.000940. The global weight is not buying anything here.

Fixed-reference at K30 gives .772683, +.000134, CI [−.003024, +.003635]. That is negligible. The dense and BGE score spreads on this short-document corpus are apparently close enough that changing the reference does not move the ranking.

### 4.2 NFCorpus

NFCorpus has 323 test queries and 3,633 documents. Dense top-30 is .394642; equal-z at K30 is .399844; the in-sample oracle is .403285. Again the headroom is small.

| K | BGE only | Equal-z | Global CV | RETECO-λ transfer | Oracle λ | Oracle |
|---:|---:|---:|---:|---:|---:|---:|
| 30 | .364323 | .399844 | .401797 | .394456 | 0.75 | .403285 |
| 50 | .359063 | .398762 | .402580 | .394229 | 0.75 | .403340 |
| 60 | .356226 | .399303 | .399447 | .394319 | 0.60 | .403238 |
| 75 | .353377 | .401064 | .398062 | .393895 | 0.65 | .403447 |
| 100 | .346971 | .400400 | .396750 | .389942 | 0.65 | .404004 |

BGE alone falls from .364323 to .346971 (−.017352). Fusion is again flat: +.000556, CI [−.003906, +.005159]. Fixed-reference at K30 is **.396921, −.002923, CI [−.005402, −.000592]** — significantly worse than equal-z. This is the clearest external failure of the fixed-reference rule.

Global CV at K50 is +.003818 over equal-z, but its interval [−.000710, +.008960] includes zero, and the K75/K100 CV values are negative. The RETECO-λ transfer is negative at every K; at K100 it is −.010458, CI [−.017053, −.004427]. The RETECO weight is too large for this data.

### 4.3 What replicates and what does not

**Replicates:** BGE-alone degradation under deeper candidates. RETECO tuned BGE loses .013300 from K30 to K100; SciFact loses .012837; NFCorpus loses .017352. The sign is consistent on all three datasets where the arm was run. Fusion protects against this loss: on RETECO fusion gains .009278, on SciFact it is flat, on NFCorpus it is flat rather than negative. The protective role of fusion is the most stable empirical pattern in the project.

**Does not replicate:** fusion gain from depth. RETECO +.009278 and BRIGHT +.008362 are positive; SciFact +.000701 and NFCorpus +.000556 are statistically indistinguishable from zero. Depth is not a universal free improvement.

**Does not replicate:** the value of fixed-reference normalization. It recovers 48.8% of the RETECO depth gain and about half of the BRIGHT 2×2 decomposition, but is +.000134 on SciFact and −.002923 on NFCorpus. The normalization gain is not a property of “depth” as such; it is a property of the particular score distributions and candidate pools.

### 4.4 Depth headroom: candidate availability is necessary, not sufficient

A natural explanation for the flat external results is that the first 30 documents already contain nearly all relevant material. To test that, `scripts/headroom_diagnostic.py` computes a **true depth-oracle nDCG@10** from the retrieved pool: relevant documents in the pool are placed first, and the ideal DCG uses every judged relevant document in the qrels, so relevant documents missing from the pool are penalised. This is deliberately harsher than an “oracle over the pool only” calculation. It measures what *added candidates* can contribute, not the total ranking-quality ceiling: even at K30 the oracle can be far above the actual ranker. The script also reports domain-macro candidate recall and the share of relevant documents that appear in ranks 31–100.

| Dataset | Queries | Depth oracle@10, K30→K100 | Recall@30→@100 (domain macro) | Deep relevant share | BGE@10, K30→K100 | Fusion@10, K30→K100 | Fusion capture |
|---|---:|---:|---:|---:|---:|---:|---:|
| RETECO TRAIN | 1,211 | .554684→.711659 (+.156975) | .4963→.6611 | 16.5% | .256438→.243143 (−.013295) | .262416→.271695 (+.009278) | 5.9% |
| BEIR SciFact | 300 | .945377→.962044 (+.016667) | .9450→.9617 | 1.7% | .745438→.732601 (−.012837) | .772548→.773250 (+.000701) | 4.2% |
| BEIR NFCorpus | 323 | .586784→.696963 (+.110179) | .2746→.3761 | 10.1% | .364323→.346971 (−.017352) | .399844→.400400 (+.000556) | 0.5% |

The table separates two cases that the aggregate nDCG alone conflates:

BGE@10 is the cross-fitted tuned BGE for RETECO and public BGE-M3 for SciFact/NFCorpus. Do not compare absolute BGE levels across those models; the comparable quantity is the sign and size of the K30→K100 change within a dataset.

1. **SciFact has little *depth-specific* headroom.** The top 30 already contain 94.5% of judged relevant documents; adding ranks 31–100 can raise the depth oracle only +.0167. A flat fusion result from extra candidates is therefore expected. This is **not** a claim that SciFact ranking is near-perfect: its K30 depth oracle is .945 while fusion is .773, leaving .172 of ordinary ranking headroom that better scoring could target. The ceiling is on candidate expansion, not on reranking in general.
2. **NFCorpus has substantial depth headroom but does not realise it.** The depth oracle rises +.1102 and candidate recall rises +.1015, yet fusion gains only +.000556 (0.5% of that depth headroom). BGE-alone simultaneously loses .017352. The deep relevant documents exist, but the BGE scores do not identify them; adding candidates mostly adds high-scoring non-relevant documents.
3. **RETECO has both.** It has .1570 depth headroom and a positive, if modest, fusion gain (+.009278), while BGE-alone still degrades. Fusion is what converts part of the available depth headroom into nDCG.

The diagnostic therefore rejects a simple “external datasets have no headroom” story: it fits SciFact’s candidate-expansion ceiling, but not NFCorpus. The remaining bottleneck is **score identifiability of deep relevant documents**, not candidate availability alone. This is descriptive evidence over three datasets; it does not identify a causal mechanism, and the RETECO depth oracle is an upper bound computed against sparse TRAIN qrels.

Pool alignment check: recomputing dense-only nDCG from `retrieval.first[:K]` reproduces the external calibration artifact (SciFact .747279 at both K30 and K100; NFCorpus .394606/.394606 vs the artifact’s .394642/.394642, a difference from query filtering). The oracle therefore uses the same candidate ordering as the curves, not the separate BGE score packet from the second-retriever experiment.

The P0 curve’s `candidate_recall` is a query mean (.5331 at K30, .7016 at K100); the table above uses a domain macro (.4963/.6611), which is why the two values differ. Both are computed from the same 100-document pool.

## 5. Normalization decomposition

For RETECO, the fixed-reference intervention at K30 is the cleanest test: keep the 30 candidates and change only the reference used to standardize BGE and dense scores. Equal-z K30 is .262416; fixed-reference K30 is .266941. The gain is +.004525, or **48.8%** of the +.009278 depth gain.

For BRIGHT, the 2×2 decomposition is:

| Rank set | BGE/dense statistics | nDCG@10 |
|---|---|---:|
| top-30 | top-30 | .158945 |
| top-30 | top-100 | .162090 |
| top-100 | top-30 | .162256 |
| top-100 | top-100 | .167307 |

Candidate-order component: +.004264. Scale component: +.004098. Total: +.008362. Scale share: **49.0%**. The two datasets agree on the approximate size of the scale component when depth actually helps.

For SciFact, the fixed-reference gain at K30 is +.000134, CI [−.003024, +.003635]; for NFCorpus it is −.002923, CI [−.005402, −.000592]. There is no stable “about half” rule. A paper should report the decomposition per dataset and explicitly reject a universal share.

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

| Dataset | K | Equal-z | Global CV Δ | RETECO-λ Δ |
|---|---:|---:|---:|---:|
| SciFact | 30 | .772548 | +.000067 | +.000940 |
| SciFact | 50 | .773547 | −.004204 | −.004505 |
| SciFact | 100 | .773250 | −.003489 | −.002705 |
| NFCorpus | 30 | .399844 | +.001953 | −.005388 |
| NFCorpus | 50 | .398762 | +.003818 | −.004533 |
| NFCorpus | 100 | .400400 | −.003650 | −.010458 |

No cell has a positive point estimate with an interval that excludes zero, for either the global CV or the RETECO-λ transfer. The NFCorpus K30 transfer is negative with interval [−.008937, −.002100]; the K100 transfer is negative with [−.017053, −.004427]. A λ learned on long RETECO passages is too aggressive on short NFCorpus documents.

This is the central negative result for the calibration branch: **a global fusion weight is an in-domain tuning knob, not a depth substitute**. It cannot be sold as “cheap calibration replaces expensive reranking” without dataset-specific fitting, and dataset-specific fitting is itself a cost and a leakage risk.

### 6.3 What would be needed for a calibration claim

A defensible calibration method would need, at minimum:

- nested selection: the weight must be chosen without the evaluation query's labels or its fold's evaluation rows;
- a dataset-level transfer test, not only a within-dataset CV;
- a paired comparison against equal-z and against K=100 equal-z;
- a positive interval on at least two datasets;
- a cost accounting that includes the selection pass.

None of the current global-weight results meet that bar. Per-query weights were already tested in P0 and lost to equal-z out-of-fold; they are not revisited here.

## 7. RTX 3090 cost

Benchmark: 30 RETECO queries, dense top-100 fixed, BGE-M3 fp16, one window, max length 512, batch 16, three runs per K, median reported. Peak memory is reserved memory from the timing script.

| K | Pairs | Tokens | Median seconds | s/query | s/1000 pairs | Relative time | Tokens/query | Peak MiB |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 50 | 1,500 | 608,769 | 56.18 | 1.873 | 37.5 | 0.523× | 20,292 | 2,530 |
| 60 | 1,800 | 730,239 | 64.48 | 2.149 | 35.8 | 0.601× | 24,341 | 2,530 |
| 100 | 3,000 | 1,221,289 | 107.35 | 3.578 | 35.8 | 1.000× | 40,710 | 2,530 |

K50 uses 52.3% of K100 wall time and 49.9% of its tokens; K60 uses 60.1% and 59.8%. Peak memory is unchanged because the batch shape, not K, controls it. Per-pair throughput is essentially flat at K60/K100 (35.8 s per 1,000 pairs) and slightly worse at K50 (37.5), consistent with fixed batching overhead.

On a full BEIR run (short documents, batch 16), SciFact K100 took 269.62 s for 30,000 pairs (11,712,652 tokens), and NFCorpus took 285.57 s for 32,300 pairs (12,783,087 tokens), both at 1,271 MiB peak. These are about 0.88–0.90 s/query at K100, much cheaper per query than the long-document RETECO benchmark. Do not quote one number as the system cost without the workload.

What this supports: a 40–48% reranker-stage cost reduction at K50/K60 is real on a 3090. What it does not support: that the reduced budget preserves quality on a new dataset. The quality side failed on SciFact and NFCorpus, so the cost frontier is conditional, not deployable.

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

This is a replay determinism check. It is not a neural stability check: no model is invoked, and the archive is read-only. It cannot tell us whether a second live run would reproduce the first.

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

The full live chain also needs the original Qwen3-8B/4B and the 4B/8B reranker weights. A 16 GB Qwen3-8B base checkpoint is on the server at `/homeB/wujiaheng/scratch/ntl-qwen3-8b-base-49e3418` (five safetensors shards), but the `Qwen3-4B-Instruct-2507` and `Qwen3-Reranker-4B` symlinks under `/homeC/wujiaheng/RETECO/models` point to missing `/tmp/reteco/models` targets, and no Qwen3-Reranker-8B or Yuanbao checkpoint is present. The local `models/qwen` directory is a 1.5B model, not an 8B model. Therefore the three-repeat 26-topic run and the planned 100-topic run cannot be executed now, and no claim of live stability is made.

The blocker is concrete and was rechecked on 2026-12-13:

| Requirement | Status |
|---|---|
| Qwen3-8B anchor | present on server, 16 GB, five shards |
| Qwen3-4B-Instruct-2507 | missing; symlink target `/tmp/reteco/models/...` does not exist |
| Qwen3-Reranker-4B | missing; same broken symlink |
| Qwen3-Reranker-8B | missing locally and on server |
| Yuanbao-Reranker-0.6B | present locally, not on server |
| six RETECO CE checkpoints | present locally with pinned MD5s; not public |
| server disk | `/homeC` 47 GB free (100% used), `/homeB` 3.3 GB free |
| server GPU | 4×RTX 3090; largest free block ≈15 GB, others 4–5 GB |
| network | `huggingface.co` and `hf-mirror.com` both time out; no download proxy is running |

An 8B reranker in FP16 needs roughly 16 GB before activations, so it would not fit in the current free block even if downloaded. The 4B components would fit, but their weights are absent. Using a smaller substitute would change the system and would not test the frozen 0.40674 pipeline. This is why the live repeat is blocked rather than merely unfinished.

The SemEval submission itself remains frozen at 0.40674. No new predictions have been generated.

## 9. Verdicts

| Hypothesis | Verdict | Evidence |
|---|---|---|
| H1: reranking depth gives a universal gain | **Rejected** | RETECO +.00928 and BRIGHT +.00836; SciFact +.00070 [−.00411,+.00627], NFCorpus +.00056 [−.00391,+.00516] |
| H2: normalization contributes about half of the depth gain | **Rejected as universal** | RETECO 48.8%, BRIGHT 49.0%; SciFact +.00013, NFCorpus −.00292 |
| H3: a global fusion weight transfers across datasets | **Rejected** | RETECO CV helps at K40–K75; SciFact K≥50 negative; NFCorpus RETECO-λ negative at every K, K100 −.01046 |
| H4: cheap calibration can replace deeper reranking | **Not supported** | no external CV or transfer cell with a positive interval; per-query weights already lost in P0 |
| H5: BGE alone is sensitive to deeper non-gold candidates | **Supported** | RETECO −.01330; SciFact −.01284; NFCorpus −.01735 |
| H6: fusion protects against that sensitivity | **Supported** | fusion flat on SciFact/NFCorpus, positive on RETECO/BRIGHT, while BGE alone falls on all |
| H7: K50/K60 is a deployable cost frontier | **Conditional, not established** | 40–48% cost saving is real; quality retention holds on RETECO/BRIGHT but not on SciFact/NFCorpus |
| H8: the frozen SemEval artifact is deterministic | **Supported at artifact level** | 5,190/5,190 replay; 100-question three-read byte identity |
| H9: the live SemEval chain is stable | **Not established** | one live run; 20/26 final-set, 14/26 final-order; live repeats blocked |

## 10. What this means for the paper

A paper claiming “more candidates improve reranking” would be contradicted by two of four datasets. A paper claiming “calibration replaces depth” would be contradicted by the external transfer table. The defensible paper is an analysis paper:

**Depth gains are dataset-dependent. The stable effect is not depth itself but the interaction between candidate order, score scale, and the reranker's treatment of deep non-gold documents. Fusion protects against the reranker's deep-candidate failure; whether depth adds anything depends on the candidate headroom and score distribution of the corpus.**

That is a narrower contribution than the original plan, but it is supported by four datasets and a real GPU cost measurement. It also explains why the earlier RETECO-only claims looked stronger than they were.

For SIGIR Short, the contribution would need a sharper predictive diagnostic: given a corpus and a K=30 ranking, can we tell whether K=100 will help before paying for it? The current report does not provide that diagnostic. Oracle and candidate headroom are obvious candidates, but they have not been tested as predictors. Without that, the paper is a negative/audit paper, not a method paper.

## 11. Limitations

- RETECO and BRIGHT are reused, not blind. Only SciFact and NFCorpus are untouched external checks, and both are small (300/323 queries).
- BEIR relevance is binary; RETECO/BRIGHT use graded qrels. nDCG@10 is not directly comparable in absolute value across datasets.
- The external runs use the public BGE-M3 checkpoint, while RETECO/BRIGHT use the frozen tuned checkpoint. The transfer test is therefore a checkpoint-and-dataset transfer, not a clean dataset-only transfer.
- The λ grid is 0–3 step .05. The oracle λ is an in-sample upper bound and is not deployable.
- The external intervals are paired query bootstrap, not domain-cluster bootstrap. Domain-level uncertainty is not estimated.
- SciFact/NFCorpus retrieval uses mxbai dense top-100 only. Other first-stage retrievers, hybrid retrieval, and other rerankers are untested.
- No qrels enter representation, BGE scoring, or the per-query ranking; qrels are used only for out-of-fold λ selection and evaluation. SciFact/NFCorpus are public benchmarks and may be in the pretraining data of mxbai/BGE. This is a contamination caveat, not a measured effect.
- The GPU timing uses 30 RETECO queries and one window; long-document multi-window scoring and full-system latency are not measured.
- The SemEval live chain cannot be repeated without the missing Qwen weights. The 26-topic L2 numbers are one run, not a distribution.
- The frozen SemEval result is a DEV result. Test predictions must wait until the 2027-01-10 window.

## 12. Reproduce

All commands assume the repository root and a CUDA machine. On the server, the venv is `/homeC/wujiaheng/RETECO/.venv` and the model root is `/homeC/wujiaheng/RETECO/models`.

```bash
# SciFact / NFCorpus reranking and calibration
PYTHONUTF8=1 python scripts/external_depth_calibration.py \
  --zip incoming/scifact.zip --work results/analysis/external_work/scifact \
  --out results/analysis/scifact_depth_calibration_20261213.json.gz \
  --dense-model models/mxbai-embed-large-v1 \
  --ce-model models/bge-reranker-v2-m3 \
  --queries 300 --widths 30,50,60,75,100 --folds 3 --bootstrap 4000 \
  --lambdas 0,0.05,3 --seed 20261213 --fp16

PYTHONUTF8=1 python scripts/external_depth_calibration.py \
  --zip incoming/nfcorpus.zip --work results/analysis/external_work/nfcorpus \
  --out results/analysis/nfcorpus_depth_calibration_20261213.json.gz \
  --dense-model models/mxbai-embed-large-v1 \
  --ce-model models/bge-reranker-v2-m3 \
  --queries 323 --widths 30,50,60,75,100 --folds 3 --bootstrap 4000 \
  --lambdas 0,0.05,3 --seed 20261213 --fp16

# Merge and analyze
PYTHONUTF8=1 python scripts/analyze_external_depth.py \
  --input results/analysis/scifact_depth_calibration_20261213.json.gz \
  --input results/analysis/nfcorpus_depth_calibration_20261213.json.gz \
  --out results/analysis/external_depth_analysis_20261213.json

# Markdown tables
python scripts/render_external_tables.py

# True-oracle headroom diagnostic
PYTHONUTF8=1 python scripts/headroom_diagnostic.py \
  --out results/analysis/headroom_diagnostic_20261213.json

# GPU timing (server)
PYTHONUTF8=1 python scripts/ce_depth_timing.py \
  --rows results/analysis/deep_cutoff_bge_base_20261213.json.gz \
  --data /homeC/wujiaheng/RETECO/data/track1_tempo \
  --model /homeC/wujiaheng/RETECO/models/bge-reranker-v2-m3 \
  --out results/analysis/ce_depth_timing_3090_20261213.json \
  --queries 30 --ks 50,60,100 --batch 16 --repeats 3 --max-length 512

# SemEval frozen-artifact audit (no model calls)
PYTHONUTF8=1 python scripts/semeval_stability_audit.py \
  --root . --out results/analysis/semeval_stability_audit_20261213.json
```

The `--lambdas` parser is `start,step,stop`. A previous run used `start,stop,step` and silently collapsed the grid to λ=0; that output is invalid and has been overwritten.

## 13. Artifacts

| Artifact | Path |
|---|---|
| SciFact depth/calibration | `results/analysis/scifact_depth_calibration_20261213.json.gz` |
| NFCorpus depth/calibration | `results/analysis/nfcorpus_depth_calibration_20261213.json.gz` |
| Combined external analysis | `results/analysis/external_depth_analysis_combined_20261213.json` |
| GPU timing | `results/analysis/ce_depth_timing_3090_20261213.json` |
| SemEval stability audit | `results/analysis/semeval_stability_audit_20261213.json` |
| Headroom diagnostic | `results/analysis/headroom_diagnostic_20261213.json` |
| Generated tables | `docs/EXTERNAL_TABLES_GENERATED_20261213.md` |
| This report | `docs/DEPTH_CALIBRATION_EXTERNAL_20261213.md` |

Scripts: `scripts/external_depth_calibration.py`, `scripts/analyze_external_depth.py`, `scripts/render_external_tables.py`, `scripts/ce_depth_timing.py`, `scripts/semeval_stability_audit.py`, `scripts/headroom_diagnostic.py`.

## 14. Decision and next steps

**Decision:** do not advance a universal depth or global-calibration claim. Keep the RETECO/BRIGHT depth decomposition and the 3090 cost numbers as conditional evidence. Keep the SemEval system frozen at 0.40674 and do not describe it as live-stable.

**Next, in order:**

1. **Headroom diagnostic (completed).** Candidate availability separates SciFact (ceiling) from RETECO, but not NFCorpus: NFCorpus has +.110 oracle headroom and still captures only 0.5% of it. A simple pre-depth headroom statistic is therefore not a deployable selector; the next test should be a measure of whether deep candidates receive *separated* BGE scores, not merely whether they exist.
2. **Model-pair transfer.** Repeat SciFact/NFCorpus with BM25+BGE and with a different reranker (Qwen3-Reranker-0.6B if available). If the flat result persists, it is not a BGE artifact.
3. **SemEval live repeats.** Once the missing 4B-Instruct, Qwen3-Reranker-4B/8B and Yuanbao weights are available, run the 26-topic chain three times and extend to 100 topics. Record exact set/order counts and every changed decision. The current push skips this step at the user’s request.
4. **Do not retrain** until 1–2 produce a positive, interval-supported signal. The deep-negative pilot already failed its gate.

The project should not present the current K50/K60 frontier as a deployable method. It is an in-domain cost-accuracy observation whose quality retention failed on the only untouched datasets.

---

*Report generated 2026-12-13. All numbers above were recomputed from the artifacts in §13; the earlier invalid SciFact pass and the earlier “unpublished CE checkpoints” blocker are superseded by this note.*
