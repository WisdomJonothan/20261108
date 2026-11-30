# Reversal projection and frozen-reranker state: complete results

This study compares matched passage-pair training and information already present in a frozen scalar reranker. The official competition reference remains 0.40674178096988606. The native tables below are historical training-side panels; the external tables use new questions and have their own baselines. [Registered protocol](SWAP_PROJECTION_PROTOCOL_20261130.md)

Six MiniLM fits use the same seed, initial head, one epoch, pair order, 18 sequence inputs per query, 192 query tokens, 144 passage tokens and metric weights. `paired` averages the two orientation losses. `projected` aligns and averages their four-state logits before the loss. Each model is evaluated using both probability averaging and logit averaging. Token counts, padded counts and update counts match exactly within each fold.

The shared Mixedbread reader supplies ten ordinary document reads. The full-state and scalar-orthogonal-state probes use 32 weighted PCA directions fitted only to the training domains. Controls use scalar scores alone, shuffled state-to-document assignment and pointwise prediction. Whole-domain exclusions give 221 and 229 fitting questions; the independent transfer fit uses all 450. Learned exchange decisions use no assessment labels.

## Native domain-macro nDCG@10 at the same action counts

The 450 and 242 panels contain thirteen domains; the historical 191 panel contains eight. Macro scores average the domains actually present. The paired intervals resample source clusters within those fixed domains or external hop strata. The complete official thirteen-domain dev has a separate evaluation role.

| Policy | 450 | 242 | 191 |
| --- | --- | --- | --- |
| Starting order | 0.313467 | 0.279346 | 0.282119 |
| uniform | 0.316832 | 0.293314 | 0.285859 |
| score_marginal | 0.316832 | 0.293314 | 0.286482 |
| score_pair | 0.314249 | 0.291190 | 0.282152 |
| full_pair | 0.318363 | 0.292656 | 0.280222 |
| null_pair | 0.316779 | 0.292893 | 0.280285 |
| shuffled_pair | 0.302183 | 0.287277 | 0.277593 |
| null_point | 0.316176 | 0.297110 | 0.283518 |
| paired_probability | 0.310054 | 0.288297 | 0.282067 |
| paired_logit | 0.309436 | 0.283113 | 0.281717 |
| projected_probability | 0.305245 | 0.292636 | 0.280868 |
| projected_logit | 0.307279 | 0.288297 | 0.282067 |

The 242-question primary projected-logit versus paired-probability contrast is +0.000000 [+0.000000, +0.000000]. The null-state versus scalar-marginal contrast is -0.000421 [-0.012942, +0.008631].

The 191-question primary projected-logit versus paired-probability contrast is +0.000000 [+0.000000, +0.000000]. The null-state versus scalar-marginal contrast is -0.006197 [-0.015582, +0.002799].

Projection gives exactly zero primary nDCG difference on both held panels. This is a score comparison; it does not imply identical predictions. The frozen-state route also fails the registered joint promotion gate. The complete fixed-mask outcomes, action counts and per-domain effects remain in the public aggregates.

## Fresh independent full-system transfer

The starting ranks use the original mxbai retrieval, tuned BGE document-window scorer and equal-z fusion. The first external block contains 96 MuSiQue questions at positions 256–287 in each of three hop strata, and 32 temporal MultiHop-RAG questions at positions 136–167. IDs and normalized texts are excluded from earlier blocks. Collections contain 21,100 and 609 documents. These query populations differ from earlier reports.

| Policy | MuSiQue fixed mask | MuSiQue same count | News fixed mask | News same count |
| --- | --- | --- | --- | --- |
| current | 0.551512 | 0.551512 | 0.829254 | 0.829254 |
| uniform | 0.550565 | 0.547947 | 0.827595 | 0.831763 |
| score_marginal | 0.548120 | 0.542086 | 0.834667 | 0.838835 |
| score_pair | 0.550565 | 0.546031 | 0.834667 | 0.844247 |
| full_pair | 0.545800 | 0.531985 | 0.814479 | 0.807141 |
| null_pair | 0.543307 | 0.532823 | 0.814479 | 0.786692 |
| shuffled_pair | 0.548682 | 0.540250 | 0.822331 | 0.812503 |
| null_point | 0.550565 | 0.542173 | 0.834667 | 0.841999 |
| paired_probability | 0.541474 | 0.549383 | 0.826373 | 0.805679 |
| paired_logit | 0.538677 | 0.541367 | 0.814711 | 0.800459 |
| projected_probability | 0.543756 | 0.549541 | 0.835953 | 0.815260 |
| projected_logit | 0.543756 | 0.549541 | 0.846862 | 0.815260 |

On temporal news, projected-logit scoring improves the fixed-mask result, while the same model loses when it chooses where to spend the fixed number of exchanges. The action scope is therefore part of the reported method. On MuSiQue all four paired-reader policies fall below the starting system. The primary transfer evidence keeps the maintained competition policy in place.

## Measured inference and training cost

Inputs count sequences; GPU forward calls batch those sequences. These are encoder/reranker input tokens, with zero generated tokens. Timings use the RTX 4060 Laptop GPU. The ten-read state probes share the same reader bank and add CPU fitting/prediction. They do not require a paired MiniLM pass.

| Dataset and stage | Inputs / batches per query | Input tokens/query | Driver s/query | Queries/s | Peak MiB | Driver GPU h/1,000 |
| --- | --- | --- | --- | --- | --- | --- |
| musique dense query | 1.00 / 0.0625 | 32.9 | 0.1776 | 5.63 | 675 | 0.04934 |
| musique tuned BGE windows | 106.43 / 4.0000 | 16966.8 | 1.4335 | 0.70 | 1315 | 0.39820 |
| musique shared Mixedbread | 10.00 / 0.6250 | 1418.9 | 0.3332 | 3.00 | 1621 | 0.09257 |
| musique paired MiniLM | 18.00 / 0.5625 | 4415.6 | 0.1367 | 7.32 | 238 | 0.03796 |
| musique complete scored pipeline | 135.43 / 5.2500 | 22834.3 | 2.0810 | 0.48 | 1621 | 0.57806 |
| multihop_news dense query | 1.00 / 0.0625 | 73.4 | 0.3727 | 2.68 | 699 | 0.10352 |
| multihop_news tuned BGE windows | 1368.62 / 43.2500 | 430248.3 | 20.8604 | 0.05 | 1360 | 5.79456 |
| multihop_news shared Mixedbread | 10.00 / 0.6250 | 3482.3 | 0.8901 | 1.12 | 1786 | 0.24724 |
| multihop_news paired MiniLM | 18.00 / 0.5625 | 6505.9 | 0.3555 | 2.81 | 276 | 0.09876 |
| multihop_news complete scored pipeline | 1397.62 / 44.5000 | 440309.9 | 22.4787 | 0.04 | 1786 | 6.24408 |

The table sums recorded stage drivers, including the loading and preprocessing inside them. They exclude shell startup, initial dataset preparation, corpus embedding and score-fusion CPU work. The embedding corpus cache is reused. Peak memory is the maximum stage allocation, rather than a sum. Raw model-scoring times, load times and tokenization times are separately retained in the aggregates. Local API charges are zero; monetary GPU cost equals the corresponding GPU-hours times the actual hourly rate.

The six MiniLM fits take 226.54 measured training seconds. Training summaries preserve all initialization, checkpoint, fitting-topic and token hashes.

## Artifacts and reproduction

Public aggregates are `results/analysis/swap_projection_{reteco,musique,temporal_news}_20261130.json` and `swap_projection_training_20261130.json`. Local model states, raw corpora and excerpts stay outside Git. Source: `train_projected_swap.py`, `extract_reranker_state.py`, `probe_reranker_state.py` and `replay_swap_projection.py`. Ranking digests are recorded in every aggregate. Run `rank` before `grade` with fresh output paths. The rank-stage model fits read only the original fitting qrels.

The paired text encoding, metric-weighted comparisons and reversal averaging have established precedents. This study contributes a matched falsifiable test and a measured transfer boundary for this system. [duoBERT](https://arxiv.org/abs/1910.14424) · [Equi-Tuning](https://arxiv.org/abs/2210.06475)

