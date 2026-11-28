# Spend the same calls on pair judgment or on more candidates

[Balanced evidence pairing](BALANCED_EVIDENCE_TRANSFER_20261129.md) found that unused pairs frequently determine the reported second result. This follow-up tests two responses. Score candidates against one fixed background reference to prevent the unused pair from changing across actions. Also spend the six extra prompts on candidates ranked five through ten, since they may contain evidence unavailable in the small comparison set.

[RefRank](https://arxiv.org/abs/2506.11452) already uses a shared document to support ranking comparisons. Our fixed-reference arm uses the difference between two joint relevance readings of the same candidate, with the output anchor and with the same background reference. Generic uncertainty-based routing is also prior work. The matched comparison here asks where the next six prompts belong when a second result is uncertain, using two independent evidence-labeled collections. [AcuRank](https://openreview.net/forum?id=H918WyPf0s)

## Fixed protocol

Use the same data releases, extraction, model, prompt token budget and relevance instruction as the preceding study. Select the next 48 hash-sorted questions per released category on MultiHop-RAG and the next 48 per hop count on MuSiQue-Ans. Exclude all preceding pilot IDs. Both 144-question pools and qrels remain separate from RETECO. Reuse full-corpus BM25 for news and the same 21,100-paragraph pool for the Wikipedia benchmark adaptation. On RETECO take eight other archived questions per eligible domain. Iota has no additional archived questions and the native diagnostic covers twelve domains. The native starting lists use maintained RETECO ranks and preserve their original first position. External arms preserve the strongest independently scored document among the original first four. These transfer conditions are fixed and native measures stay separate. No official dev or test judgments enter this run.

Every model arm independently scores the original four head candidates. Treat rank two as the best independent score among the three eligible candidates. Other independently scored head candidates occupy positions three and four. The direct anchor arm averages the two presentation orders of the anchor with each candidate and adds its standardized pair score to the standardized independent score. The fixed-reference arm uses the standardized score difference between that anchor and the original rank-ten reference, with the same candidate and both orders in each pair. It uses 16 logical prompts. The reference is text from the retrieval pool and can itself contain potentially useful evidence.

Use the same six additional prompts as the direct-anchor arm for two depth controls that independently score ranks five through ten. In one, only the independently best eligible candidate swaps into rank two. The second sorts all remaining nine by the independent score. The anchor stays fixed in each control. This distinguishes wider competition for one edit from broader reordering at an equal number of model inputs.

A pre-fixed gap of one raw yes-minus-no logit between the two best independently scored rank-two candidates determines routing. In three secondary arms, calculate the direct-pair, fixed-reference or wide result only when that gap is at most one. Otherwise serve the four-document baseline. A deterministic random-wide control selects the same number of topics within each stratum by ID hash. All full scores are collected once, and per-policy costs sum the measured stages the policy uses at batch size four or six. The selective costs are measured-stage replays and exclude cross-query scheduling savings.

Hash each ranking before reading qrels. Primary comparisons are fixed-reference against direct anchor, wide rank-two and wide full ordering against the direct anchor control, and routed depth against unconditionally wide and quota-matched random depth. A transfer gain should improve both nDCG@10 and evidence recall@2 on each external set, with uncertainty reported. A cost claim needs a positive effectiveness–compute comparison on both external datasets. Keep all outcomes and repeat only on disjoint IDs before considering changes to competition settings.

## Opportunity observed before this replay

On the preceding news pilot, 96 of 144 queries had at least two published evidence sources in the original first four, and 132 had at least two in the original first ten. The counts on MuSiQue were 33 and 51. The lower six contained a judged positive while the head contained fewer than two on 39 news questions and 26 MuSiQue questions. These were retrospective observations on the prior pilot and motivated the equal-input depth control. The new sample has zero exact topic-ID and normalized question-text overlap with the previous study in each dataset.

## Independent retrieval results

| Arm | MultiHop-RAG nDCG@10 | MultiHop-RAG evidence recall@2 | MuSiQue-Ans nDCG@10 | MuSiQue-Ans evidence recall@2 |
| --- | ---: | ---: | ---: | ---: |
| Maintained start / BM25 | 0.75056 | 0.49016 | 0.40078 | 0.24942 |
| Pointwise, four | 0.77911 | 0.53935 | 0.43943 | 0.29630 |
| Direct anchor pair | 0.78087 | 0.54919 | 0.44211 | 0.31134 |
| Fixed background reference | 0.76229 | 0.45775 | 0.43124 | 0.25637 |
| Pointwise, ten, only rank-two swap | 0.78558 | 0.55324 | 0.45690 | 0.34259 |
| Pointwise, ten, fixed first | 0.79055 | 0.55324 | 0.46157 | 0.34259 |
| Gap-routed direct pair | 0.77989 | 0.54340 | 0.44112 | 0.30556 |
| Gap-routed reference | 0.77799 | 0.53241 | 0.43857 | 0.29167 |
| Gap-routed depth | 0.78429 | 0.54456 | 0.44804 | 0.31597 |
| Budget-matched random depth | 0.78484 | 0.55208 | 0.44437 | 0.31076 |

**Where the six additional model inputs go matters.** Independently ranking all ten at the matching ten-input budget gains **+0.00968** [−0.00316, +0.02277] on news and **+0.01946** [+0.01072, +0.02849] on Wikipedia versus spending those inputs on pair comparisons. Evidence recall at two gains +0.00405 [−0.02951, +0.03704] and +0.03125 [+0.00635, +0.05556]. Holding the action space to one edit still yields +0.00471 and +0.01479 nDCG, respectively. The further gain from sorting positions two through ten is distinct from exposing more candidates to the position-two decision. The wide method also improves over unreranked BM25 on both samples, by +0.03999 and +0.06079. The improvement over the pair control is clearest on MuSiQue. On the 48 temporal news queries, the ten-document ordering scores 0.80122 against 0.81498 for the direct-pair control, so the aggregate news advantage does not carry to that group.

The shared background contrast falls **−0.01858** [−0.02574, −0.01166] on news and **−0.01086** [−0.01536, −0.00686] on Wikipedia against the direct anchor. Evidence recall@2 falls by 0.09144 and 0.05498. Holding the unused reference fixed does not recover the loss. The measurements show the effect of subtracting the reference score on the resulting ranking.

The margin gate expands only 31/144 news and 44/144 Wikipedia queries and uses about 40% and 35% fewer measured-stage seconds than always scoring ten. It loses 0.00626 and 0.01353 nDCG, respectively. Against random expansion at the same within-stratum quota it changes −0.00055 [−0.00963, +0.00843] and +0.00367 [−0.00304, +0.01081]. A particularly useful distinction is between uncertainty about the existing head and reachability of additional evidence. Among queries with fewer than two relevant documents in the first four and a labeled positive in positions five through ten, the gate finds only **10/34** news and **15/35** Wikipedia queries. It observes a score gap among documents it already reads and can leave missing evidence unseen. These are scoring and cost results on independently released collections. [News ranks and resource accounting](../results/analysis/reference_depth_multihop_news_20261129.json.gz) · [Wikipedia ranks and resource accounting](../results/analysis/reference_depth_musique_20261129.json.gz)

## RETECO training-side replay

| Arm | 12-domain macro nDCG@10 | Evidence recall@2 |
| --- | ---: | ---: |
| Maintained start / BM25 | 0.29833 | 0.19717 |
| Pointwise, four | 0.28927 | 0.16367 |
| Direct anchor pair | 0.28885 | 0.15933 |
| Fixed background reference | 0.28825 | 0.16131 |
| Pointwise, ten, only rank-two swap | 0.28048 | 0.14023 |
| Pointwise, ten, fixed first | 0.27153 | 0.14023 |
| Gap-routed direct pair | 0.29021 | 0.16974 |
| Gap-routed reference | 0.28937 | 0.16453 |
| Gap-routed depth | 0.28048 | 0.14544 |
| Budget-matched random depth | 0.28278 | 0.15064 |

With the actual maintained first result held in place, naive ten-document ordering still loses **0.02680** [−0.03918, −0.01562] versus the maintained order. The measured sign is the reverse of the externally observed comparison against a BM25 start. It supports treating the base ranker's strength as part of a transfer claim. The external pilot used a frozen generic scorer to study allocation; the separate [frozen-system transfer](FROZEN_EXTERNAL_STACK_20261129.md) executes the original RETECO-trained system on the next external questions. The new diagnostics leave the 0.40674 official dev configuration outside the experiment. [Native replay](../results/analysis/reference_depth_reteco_train_20261129.json.gz)

## Measured model-stage costs

RTX 4060 Laptop GPU. Per-query prompts and physical forward batches are averages. The selective costs reconstruct serving from the measured batches that each route would execute. They exclude CPU indexing and retrieval, model load, and multi-query scheduling changes. The raw artifacts include the CPU preparation and per-stage totals.

| Collection | Arm | Prompts / batches | Input tokens | Seconds | Peak MiB | Questions/s | Input tokens/s | GPU-hours per 1,000 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MultiHop-RAG | Pointwise, four | 4.00 / 1.00 | 1056 | 0.123 | 1282 | 8.16 | 8614 | 0.0341 |
| MultiHop-RAG | Direct anchor pair | 10.00 / 2.00 | 3430 | 0.315 | 1483 | 3.18 | 10898 | 0.0874 |
| MultiHop-RAG | Fixed background reference | 16.00 / 3.00 | 5795 | 0.506 | 1483 | 1.98 | 11456 | 0.1405 |
| MultiHop-RAG | Pointwise, ten, fixed first | 10.00 / 2.00 | 2637 | 0.254 | 1319 | 3.94 | 10378 | 0.0706 |
| MultiHop-RAG | Gap-routed depth | 5.29 / 1.22 | 1404 | 0.151 | 1297 | 6.63 | 9306 | 0.0419 |
| MultiHop-RAG | Budget-matched random depth | 5.29 / 1.22 | 1397 | 0.152 | 1309 | 6.60 | 9214 | 0.0421 |
| MuSiQue-Ans | Pointwise, four | 4.00 / 1.00 | 790 | 0.113 | 1222 | 8.87 | 7013 | 0.0313 |
| MuSiQue-Ans | Direct anchor pair | 10.00 / 2.00 | 2589 | 0.250 | 1362 | 4.00 | 10355 | 0.0694 |
| MuSiQue-Ans | Fixed background reference | 16.00 / 3.00 | 4425 | 0.392 | 1362 | 2.55 | 11281 | 0.1090 |
| MuSiQue-Ans | Pointwise, ten, fixed first | 10.00 / 2.00 | 1977 | 0.225 | 1222 | 4.44 | 8788 | 0.0625 |
| MuSiQue-Ans | Gap-routed depth | 5.83 / 1.31 | 1154 | 0.147 | 1222 | 6.80 | 7845 | 0.0409 |
| MuSiQue-Ans | Budget-matched random depth | 5.83 / 1.31 | 1153 | 0.147 | 1222 | 6.82 | 7870 | 0.0407 |
| RETECO train | Pointwise, four | 4.00 / 1.00 | 1192 | 0.118 | 1283 | 8.44 | 10057 | 0.0329 |
| RETECO train | Direct anchor pair | 10.00 / 2.00 | 3683 | 0.317 | 1486 | 3.16 | 11622 | 0.0880 |
| RETECO train | Fixed background reference | 16.00 / 3.00 | 6184 | 0.519 | 1486 | 1.93 | 11918 | 0.1441 |
| RETECO train | Pointwise, ten, fixed first | 10.00 / 2.00 | 2965 | 0.260 | 1350 | 3.84 | 11399 | 0.0723 |
| RETECO train | Gap-routed depth | 6.69 / 1.45 | 1986 | 0.181 | 1283 | 5.52 | 10953 | 0.0504 |
| RETECO train | Budget-matched random depth | 6.69 / 1.45 | 1973 | 0.180 | 1283 | 5.55 | 10954 | 0.0500 |

At USD 1 per GPU-hour, the final column gives the illustrative dollar amount per thousand queries. Local API charges are zero. Ten independent scores take **0.254 s/query** on news versus 0.315 s for the direct pair, and **0.225 s/query** on Wikipedia versus 0.250 s, despite the exact same ten logical inputs. The pair templates include two passages per model input.

The independent replay separately recomputed all decisions, the within-stratum control quotas, nDCG values, evidence counts and logical budgets from the stored vectors and released qrels.

## Replay

Use the pinned data and three prior question archives named in [the preceding report](BALANCED_EVIDENCE_TRANSFER_20261129.md). The previous output directory is needed to exclude previously scored IDs. Use new output paths.

```text
python scripts/eval_reference_or_depth.py prepare --external external-data --previous results/analysis --reteco-inputs inputs-450.json.gz inputs-242.json.gz inputs-191.json.gz --output fixed.json.gz
python scripts/eval_reference_or_depth.py infer --inputs fixed.json.gz --dataset multihop_news --model models/qwen3-reranker-0.6b --output news-ranks.json.gz
python scripts/eval_reference_or_depth.py evaluate --raw news-ranks.json.gz --inputs fixed.json.gz --external external-data --reteco data/track1_tempo --output news.json.gz
```

Repeat the latter two steps with `musique` and `reteco_train`.
