# Which order errors matter in the same ten documents?

The previous replay measured +0.13461 and +0.13835 potential nDCG gains from reordering the maintained ten on two RETECO training-side assessments. A single rank-ten admission had much smaller ceilings. Earlier learned same-ten corrections preserved rank one. The present test permits every position to move, with the ten document IDs and independent Mixedbread logits shared across arms. [Rank-ten headroom analysis](INDEPENDENT_EVIDENCE_TAIL_20261130.md) · [Prior fusion objective](FUSION_OBJECTIVE_SAME_TEN_20261127.md) · [Registered protocol](https://github.com/WisdomJonothan/20261108/blob/22753c8b07913e791cba3aa7c8c4e9e675468c91/docs/SAME_TEN_DISCOUNT_PROTOCOL_20261130.md)

Use the same pointwise scorer, list and pair features in every learned preference arm. Train either with equal weight per unequal-relevance comparison or with the exact nDCG@10 magnitude of changing each pair's original positions. The latter uses discount differences and each question's complete qrel IDCG. A second factor estimates whether the documents differ in benchmark relevance. Multiplying that probability by the signed conditional preference estimates the expected binary relevance difference. Order documents by their average difference against the other nine. The pointwise control learns document relevance from the same five document features. The discount weighting uses established metric-weighted pairwise learning. The specific question here concerns its contribution and the contribution of equal-relevance modeling inside a fixed list served by a strong existing ranker. [LambdaMART](https://www.microsoft.com/en-us/research/wp-content/uploads/2016/02/LambdaMART_Final.pdf) · [LambdaLoss](https://marc.najork.org/papers/cikm2018.pdf)

Each native model fits on the archived 450 questions after excluding the evaluated domain. The 450, 242 and 191 panels contain disjoint question IDs and have prior project exposure. The other 328 official training questions all belong to History and are accounted for by two earlier studies. The native results use the complete original 13- and 8-domain assessment panels. The RETECO competition reference remains 0.40674 on the earlier official dev run. An external model fit uses all 450 fitting questions and the same fixed rules. It goes to a prospectively reserved MuSiQue-Ans block with zero external fitting. [History holdout of 163](RETECO_EVIDENCE_CONFIRMATION_20261129.md) · [History follow-up of 165](NATURAL_EVIDENCE_AND_EXCHANGE_20261129.md) · [MuSiQue-Ans](https://aclanthology.org/2022.tacl-1.31/)

## RETECO training-side results

| Macro nDCG@10 | Fitting 450, leave-one-domain-out | Assessment 242, 13 domains | Assessment 191, 8 domains |
| --- | ---: | ---: | ---: |
| Maintained order | 0.31347 | 0.27935 | 0.28212 |
| Raw Mixedbread | 0.29615 | 0.27573 | 0.28205 |
| Fixed 3:1 blend | **0.31614** | 0.27929 | 0.28162 |
| Learned pointwise | 0.30896 | 0.29285 | 0.28395 |
| Equal-weight pair preference | 0.31222 | **0.29328** | **0.28534** |
| Discount-weighted pair preference | 0.31170 | 0.29295 | 0.28408 |
| Equal weight with equal-relevance modeling | 0.31040 | 0.29257 | 0.28283 |
| Discount weight with equal-relevance modeling | 0.31155 | 0.29195 | 0.28418 |

The exact-discount weighting changes the same learner by **−0.00032** [−0.00218, +0.00134] and **−0.00125** [−0.00305, +0.00008]. Adding equal-relevance modeling to that learner changes it by **−0.00100** [−0.00276, +0.00039] and **+0.00010** [−0.00011, +0.00035]. The registered model with both changes falls short of the matched-control adoption screen. The 450 column is an out-of-domain replay inside the development population. Intervals resample question source groups within each evaluation domain, holding macro weights fixed.

The equal-weight pair control gains **+0.01393** [0.00146, 0.02772] and **+0.00322** [−0.00439, +0.01138] versus the maintained order. It loses 0.00125 in the 450-column replay. In the 242 holdout the one IOTA topic changes by +0.15130, contributing +0.01164 to the 13-domain macro. Omitting IOTA leaves +0.00248. In the 191 the minimum estimate after omitting one domain is +0.00002. These contrasts describe the fixed controls and are additional to the primary weighting and tie comparisons.

### Where the gain comes from

| Equal-weight preference replay | Assessment 242 | Assessment 191 |
| --- | ---: | ---: |
| nDCG@10 change, all positions movable | +0.01393 | +0.00322 |
| nDCG@10 change, force original rank one first again | −0.00175 | +0.00013 |
| Difference from allowing rank one to move | +0.01568 | +0.00309 |
| Rank-one relevance recovered / lost | 8 / 4 | 3 / 0 |
| Queries improved / harmed | 51 / 67 | 41 / 41 |
| Annotated step recall at two, maintained | 0.26955 | 0.23936 |
| Annotated step recall at two, learned | 0.32114 | 0.27139 |

Reinstating the original first document reproduces the same lower-document order with the incumbent placed first. The difference therefore includes shifts caused by that placement. It is +0.01568 [0.00761, 0.02764] on 242 and +0.00309 [0.00026, 0.00712] on 191. On the 242, the changes in positions of judged relevant documents add +0.03267 from promotions and lose 0.01874 from demotions. These parts sum to the measured gain. The experiment shows why counting successful edits alone misses the metric effect of an edit to first place.

## Independent MuSiQue-Ans transfer

Run the frozen paper system on 96 new questions with 32 apiece from the published 2-, 3- and 4-hop strata. Its 21,100 documents match the earlier independent experiment exactly. The topic IDs have zero overlap with the earlier 336 selected IDs and eight related archived public result files. This sample uses the paper stack originally reported at 0.3581 on RETECO, with a fresh dense top 100 and the exact tuned BGE checkpoint. The later four-list competition stack has its separate RETECO results. Each added policy sees the same ten excerpts and logits. The frozen fit uses only the 450 RETECO questions. [Previous external setup](FROZEN_EXTERNAL_STACK_20261129.md) · [MuSiQue-Ans release](https://aclanthology.org/2022.tacl-1.31/)

| Frozen paper stack and add-on | Hop-macro nDCG@10 | Supporting-document recall@2 |
| --- | ---: | ---: |
| Maintained order | **0.61421** | 0.42535 |
| Raw Mixedbread | 0.56333 | 0.35330 |
| Fixed 3:1 blend | 0.61313 | 0.41580 |
| Learned pointwise | 0.60689 | 0.42622 |
| Equal-weight pair preference | 0.61075 | **0.43403** |
| Discount-weighted pair preference | 0.61086 | 0.42708 |
| Equal weight with equal-relevance modeling | 0.60624 | 0.42361 |
| Discount weight with equal-relevance modeling | 0.61010 | 0.42361 |
| Equal-weight preference, original rank one restored | 0.61406 | **0.43403** |
| Ideal order of the same ten | 0.69563 | 0.57378 |

Equal-weight preference changes external nDCG by **−0.00346** [−0.01589, +0.00881] while supporting-document recall@2 increases by 0.00868. The first document changes on 11 questions, giving two gains and four losses of judged support at rank one. Restoring the incumbent shifts the nDCG difference to **−0.00016** [−0.00984, +0.00909] with the same increase in recall@2. The three-hop group contributes the largest decline.

The original first result already has a judged positive on **65/242**, **46/191** and **77/96** questions, respectively. The same ten can repair first-place relevance on 99, 74 and 17 questions, respectively. These counts record the different opportunities in the observed lists. Together with the matched head-fixed replay they identify original head reliability as a concrete transfer diagnostic. A follow-up can test observable signals for preserving or releasing the first result and track both types of rank-one change.

## Measured cost

The native CPU replay fits the 13 held-domain and one transfer model in 2.01 seconds. Applying all arms to 883 cached questions takes 0.183 seconds with zero new sequence inputs. The table reports actual new scoring on a local RTX 4060 Laptop. Counts use attention-mask tokens, including special tokens. The added reader shares one GPU score bank across all arms.

| MuSiQue online stage | Model inputs / forward batches per question | Input tokens per question | Seconds per question | Questions per second | Peak allocated MiB | GPU-hours per 1,000 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dense query encoder | 1.00 / 0.0625 | 34.1 | 0.00371 | 269.69 | 673 | 0.00103 |
| Tuned BGE windows from the frozen paper system | 106.46 / 4.00 | 16,946 | 1.05720 | 0.95 | 1,315 | 0.29367 |
| Added Mixedbread read of the retained ten | 10.00 / 0.625 | 1,437 | 0.21734 | 4.60 | 1,476 | 0.06037 |
| Sum of measured online model stages | 117.46 / 4.6875 | 18,416 | 1.27825 | 0.78 | 1,476 | 0.35507 |

The corpus encoder builds the shared index in 216.13 seconds of model time for 21,100 paragraphs. The add-on runs 960 model inputs in 60 synchronized batches, covers 137,911 input tokens, and generates zero tokens. Preparation, load and scoring are measured separately. The summed online row uses sequential model stages as in this run and excludes the one-time corpus encoding and process startup. The base retrieval latency and end-to-end driver times are in the aggregate result.

## Reproduce

Use the three archived Mixedbread score files from the [fifth-ranker experiment](FIFTH_RANKER_20261127.md). Their SHA-256 values and their query truncation policy are in the aggregate results. Use fresh output paths for rank and grade. The grader checks every archived reference and matches the independent binary nDCG formula on each order.

~~~bash
python scripts/replay_same_ten_discount.py native-rank --archive-dir tmp --data data/track1_tempo --output native-rank.json.gz
python scripts/replay_same_ten_discount.py native-grade --ranks native-rank.json.gz --data data/track1_tempo --output native-result.json
python scripts/prepare_discount_order_musique.py --external external-data --previous-plan previous-transfer-plan.json --output musique-transfer
~~~

Paired ranking on MuSiQue uses a frozen dense and supervised CE pipeline. In the prepared transfer directory keep the repository's canonical scripts under its scripts directory as in the [earlier transfer instructions](FROZEN_EXTERNAL_STACK_20261129.md#reproduction). Point the commands at the released local weights. The exact tuned model SHA-256 is 0227ff42dca10494dde631590b8a45fc659f1fa92e54a4aa25e87acacd24e682.

~~~bash
python scripts/profile_frozen_external_stage.py --stage dense --profile dense-profile.json -- --index-data data/track1_tempo/musique --split transfer --model /models/mxbai-embed-large-v1 --tag mxbai --pooling mean --query-prefix 'Represent this sentence for searching relevant passages: ' --batch-size 32 --topk 100 --work emb --out dense.trec --meta dense-meta.json
python scripts/profile_frozen_external_stage.py --stage ce --profile tuned-profile.json -- --domain musique --split transfer --run dense.trec --k 100 --model /models/reteco-bge/best --q-mode title --q-cap-words 256 --q-tokens 256 --win 250 --stride 192 --pool max --batch 32 --out tuned-ce.trec --meta tuned-meta.json
python scripts/fuse_scores.py --run-a dense.trec --run-b tuned-ce.trec --norm z --wa 1 --wb 1 --out tuned-fusion.trec --json tuned-fusion-meta.json
~~~

Run the added scoring and the frozen ranking from the repository.

~~~bash
python scripts/score_musique_discount.py --transfer musique-transfer --model /models/mxbai-rerank-large-v1-98f6558 --output external-scores.json.gz
python scripts/replay_same_ten_discount.py transfer-rank --scores external-scores.json.gz --frozen-native native-rank.json.gz --output external-rank.json.gz
python scripts/replay_same_ten_discount.py transfer-grade --ranks external-rank.json.gz --external external-data --output external-result.json
~~~

The run fingerprints, outcome counts, full contrasts and cost measurements are in the [aggregate results](../results/analysis/same_ten_discount_20261130.json).
