# Learn whether a first-place exchange helps

The previous nomination audit separated 173 repairable lists into 29 inside the old edit mask and 144 outside. This run trains a reader of the question and the actual two candidate passages to distinguish helpful, harmful and neutral exchanges. It evaluates the choice of challenger and the allocation of the same number of exchanges. [Registered objectives and controls](TEXT_SWAP_PROTOCOL_20261130.md) · [Protocol fixed before grading](https://github.com/WisdomJonothan/20261108/blob/6d4889b86af4d8c7b3a87955babc35d28c1771e2/docs/TEXT_SWAP_PROTOCOL_20261130.md)

## Exactly matched training and inference

Both models use the same six-layer MiniLM backbone, four-state output head initialization, fit questions, excerpt tokens, example order and optimizer settings. Every state represents the binary relevance of Passage A and Passage B under the supplied positive judgments and benchmark-zero convention. The support objective learns both marginal labels. The gain objective groups both-positive and both-zero states into the neutral class and learns the three exchange outcomes. Both predict P(challenger only) minus P(incumbent only). Every pair is read in both orders and its signed predictions are averaged after correcting the direction. Training uses all nine challengers, ties included, equal domain weighting and exact swap discount and inverse-IDCG weights.

Fit on the same original 450 RETECO questions, with alternating sorted domain groups held out in full. The native models use 221 or 229 queries to fit and exclude every target domain. All 450 and both historical panels are evaluated using the relevant domain-excluded model. The historical questions have prior project exposure. The simple score-only comparator is refit on precisely those same training domains. Its nominal input is the cached Mixedbread bank. The full-450 fits supply the independent transfer. The registered run uses one seed and one epoch.

| Training subset per objective | Questions | Sequences | Updates | Support seconds | Gain seconds |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 221 | 3,978 | 63 | 24.34 | 24.51 |
| 1 | 229 | 4,122 | 65 | 25.82 | 25.11 |
| transfer | 450 | 8,100 | 127 | 48.79 | 49.47 |

The six valid fits use 198.03 seconds of timed training, with a maximum allocated GPU peak of 1250 MiB. All three pairs of fits match in head initialization, training topic digest, sequence count and input-token count. The two scoring policies also match exactly in sequence counts, GPU batch counts, real tokens and padded tokens. Checkpoint hashes and fit digests are included in the aggregate result. [Native results and training records](../results/analysis/text_swap_reteco_20261130.json)

## Ranking results

The equal-count comparison preserves the earlier number of edits separately inside every domain or external hop stratum. Each policy assigns those edits by its predicted utility. The fixed-mask comparison changes only the challenger on the exact earlier edited questions. A query receives at most one first-place exchange and every ranking contains its original ten document IDs.

| Fixed cohort | Starting order | Score-only, same counts | Text support, same counts | Text gain, same counts |
| --- | ---: | ---: | ---: | ---: |
| 450 | 0.31347 | 0.31683 | 0.31081 | 0.31149 |
| 242 | 0.27935 | 0.29246 | 0.27274 | 0.29154 |
| 191 | 0.28212 | 0.28648 | 0.28134 | 0.27992 |
| MuSiQue new 96 | 0.58061 | 0.57937 | 0.55651 | 0.54485 |

On the 242 native questions the gain objective improves by +0.01220 [+0.00107, +0.02682] against the starting order and +0.01880 [+0.00509, +0.03463] against the matched support objective. The latter point estimate is positive under every domain omission, with a minimum of +0.00776. Its difference from the matched score-only model is -0.00092 [-0.01720, +0.01659]. The 191-panel gain-versus-start contrast is -0.00220 [-0.00950, +0.00362], and gain versus support is -0.00142 [-0.01086, +0.00733]. Confidence intervals resample complete question sources within each domain, with 10,000 paired draws, then average the domain means equally.

| Fixed edited questions | Original nominee | Score-only nominee | Text support nominee | Text gain nominee |
| --- | ---: | ---: | ---: | ---: |
| 242 | 0.29802 | 0.29807 | 0.27578 | 0.29366 |
| 191 | 0.28452 | 0.28452 | 0.28528 | 0.28190 |
| MuSiQue new 96 | 0.57860 | 0.57838 | 0.54377 | 0.54412 |

The native advancement gate selects the existing competition reference. The 242 and 191 outcomes have different signs for the primary objective contrast, and the gain reader trails the score-only comparator on both. At equal counts, gain training activates 16 of 99 repairable queries on the 242, compared with 14 for the score-only model. On the 191, it activates six of 74 compared with ten for score-only. Text-based opportunity detection therefore shares the same directional inconsistency as the final scores in these two panels. The previously verified official dev score is 0.40674.

## Independent MuSiQue confirmation

The next 32 hash-ordered questions in each hop group form 96 new questions. Their IDs and normalized query texts are disjoint from the earlier 672 reserved questions. The evaluation shares the established 21,100-paragraph global corpus, its verified embedding cache and the original tuned BGE checkpoint. This is the project's full-corpus retrieval adaptation of MuSiQue-Ans. Both new model weights use only the 450 RETECO fitting queries. Freeze the new question choices, two text score banks and final rankings before reading the support judgments. [MuSiQue-Ans release and task](https://aclanthology.org/2022.tacl-1.31/) · [Established transfer setup](FROZEN_EXTERNAL_STACK_20261129.md)

At the same 18 edits, the gain reader makes one helpful, twelve harmful and five neutral exchanges. Its change against the frozen starting rank is -0.03575 [-0.05844, -0.01513]. Every hop stratum has a negative point estimate. Gain versus support is -0.01165 [-0.03927, +0.01597], and gain versus score-only is -0.03452 [-0.06021, -0.01043]. The support reader makes two helpful, ten harmful and six neutral exchanges. All eighteen selected gain utilities are positive. The transfer loss therefore persists among the exchanges the model itself expects to help. [Independent aggregate results](../results/analysis/text_swap_musique_20261130.json)

The largest per-query loss is on `2hop__10515_21567`. The question seeks the fourteenth-century creator of a notation system used in a region identified through an invasion of the Eastern Roman Empire. Its original first excerpt names John Kukuzelis and identifies the century and the Balkans. The promoted ninth-ranked excerpt explains Middle C and octave labeling. The released decomposition marks the former as supporting evidence. Its complete 124-token excerpt fits the 144-token passage allowance. The model therefore receives that evidence in both text orders. The exchange decreases this question's nDCG by 0.42857. This counterexample concerns selecting the useful passage when its decisive information is present.

## What changes when the two passages exchange position

Let f be the raw signed prediction when the incumbent comes first and r its raw prediction in the reversed reading. The odd component (f-r)/2 is the deployed document preference. The even component (f+r)/2 is the part of the signed output that persists under exchanging the input roles. This is an exact output decomposition. Its even part can include position preference and other context interference.

Across all 7,947 native pairs, the support reader's two raw signs disagree after correcting for the swapped roles on 100% of pairs. The gain reader gives 93.32%. The median absolute odd component grows from 0.0000487 under support training to 0.0007303 under gain training. The median absolute even component decreases from 0.01928 to 0.00795. The gain objective strengthens the relative document signal and reduces the persistent component under these fixed settings. The external ranking result shows that the resulting signal remains poorly aligned with beneficial exchanges in the new collection.

The input audit also quantifies the actual text budget. Of 883 native questions, 322 exceed the 192-token query cap. Of 8,830 passages, 5,461 exceed the 144-token passage cap. The new MuSiQue questions all fit the query cap, and 224 of 960 passages exceed the passage cap. Both trained arms see exactly the same clipped text. These counts define the scope of the paired reader's evidence access.

Pairwise text encoding is established in duoBERT. Metric-weighted pair objectives have established learning-to-rank foundations. This experiment examines how two targets use identical text and which learned gains survive domain exclusion and independent data. A further controlled hypothesis is to enforce the reversal relation inside the training objective, before the softmax, so that a fixed passage-position contribution cannot dominate the fitted signed comparison. That comparison can reuse the same examples, token cap and paired compute. [Multi-stage ranking with BERT](https://arxiv.org/abs/1910.14424) · [RankNet](https://doi.org/10.1145/1102351.1102363)

## Measured inference cost

All timings use the RTX 4060 Laptop GPU. Model inputs count separate query encodings, query–document windows or paired passages. GPU forwards batch those inputs. Tokens exclude padding and include the passage markers. Generated tokens are zero. The correction reads eighteen sequences, two per challenger. The shared ten-document Mixedbread stage is required for the old proposal budget and the common inverse-IDCG estimate, and it is included in the complete pipeline row.

| Stage on new MuSiQue questions | Inputs / forward batches per query | Input tokens per query | Seconds per query | Queries/s | Peak MiB | GPU h/1,000 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dense query encoder | 1.00 / 0.0625 | 34 | 0.01260 | 79.35 | 675 | 0.00350 |
| Tuned BGE windows | 107.39 / 4.0000 | 17,716 | 0.99470 | 1.01 | 1,315 | 0.27631 |
| Shared Mixedbread reference | 10.00 / 0.6250 | 1,493 | 0.18872 | 5.30 | 1,603 | 0.05242 |
| Gain text reader | 18.00 / 0.5625 | 4,574 | 0.03027 | 33.04 | 238 | 0.00841 |
| All model scoring phases | 136.39 / 5.2500 | 23,817 | 1.22629 | 0.82 | 1,603 | 0.34064 |

The gain reader additionally spends 0.810 seconds on tokenization and 9.526 seconds loading its checkpoint for the entire 96-question batch. The sum of the four recorded stage drivers is 180.04 seconds, or 0.52095 GPU-hours per thousand questions at this batch size. That figure includes loading and work inside those drivers. One-time corpus embedding, external data preparation and process import overhead have separate scopes. The corpus encoder reuses the validated embedding file. Local inference has zero API charge. A money estimate is the measured GPU-hours multiplied by the actual GPU-hour rate. The support reader uses the same token count and costs 0.03035 scoring seconds per question.

## Implementation audit and reproduction

An early tokenizer compatibility check stopped before weight updates. The first domain-key check identified hsm as the actual corpus key, corrected the sorted groups and restarted the six fits in a new model directory before assessment. The earlier attempt's checkpoint records are retained locally. A native-domain coverage assertion and exact paired-training checks verify the corrected partition. The initial external CE launch needed the canonical scripts under the prepared corpus root because the scorer locates data relative to its own file. The successful rerun uses byte-identical script copies, the original checkpoint and the registered scoring parameters.

Use the archived fifth-ranker input and Mixedbread score files and the original native qrels. Fit each objective for fold 0, fold 1 and transfer in separate output directories. Write every score and rank output to a fresh path.

~~~text
python scripts/train_text_swap.py fit --archive tmp --data data/track1_tempo --model models/ms-marco-MiniLM-L-6-v2 --objective gain --fold 0 --output models/text-swap/gain-0
python scripts/train_text_swap.py score --archive tmp --models models/text-swap --objective gain --output native-gain.json.gz
python scripts/replay_text_swap.py rank --archive tmp --data data/track1_tempo --reference previous-nominations-native.json.gz --support native-support.json.gz --gain native-gain.json.gz --output native-ranks.json.gz
python scripts/replay_text_swap.py grade --ranks native-ranks.json.gz --data data/track1_tempo --output native-summary.json
python scripts/prepare_text_swap_transfer.py --external external-data --previous-plan first-transfer-plan.json earlier-96-plan.json earlier-144-plan.json previous-nomination-plan.json --output musique
~~~

Run the canonical encoder, tuned BGE and equal-z fusion using the [previous transfer commands](SAME_TEN_DISCOUNT_20261130.md#reproduce), with the original CE scripts copied under the prepared corpus root and the validated cache sidecar beside its embeddings. Score the shared reference to prepare the original excerpt bank, then apply both transfer models before grading.

~~~text
python scripts/score_head_release_transfer.py --transfer musique --model models/mxbai-rerank-large-v1-98f6558 --output external-scores.json.gz
python scripts/train_text_swap.py score --archive tmp --models models/text-swap --objective gain --external musique-head-inputs.private.json.gz --output external-gain.json.gz
python scripts/replay_text_swap.py rank --archive tmp --data data/track1_tempo --reference previous-nominations-native.json.gz --support external-support.json.gz --gain external-gain.json.gz --external external-scores.json.gz --output external-ranks.json.gz
python scripts/replay_text_swap.py grade --ranks external-ranks.json.gz --external external-data --output external-summary.json
~~~

The frozen native rank digest is `efe8db2d02161d855060de0b53479e56a4527366375b992f55f1b773998bf692` and the independent rank digest is `5184263d9b62aa8aaf323aac628e73f622f86a9c9c0ade87db63bbcdf67abcf9`. Every selected exchange matches both independent nDCG implementations and the exact swap-gain formula. The public aggregates preserve all registered arms, source hashes, intervals, action counts and measured costs.
