# Choosing the challenger to the first result

The previous study observed 8 and 3 useful first-place swaps on two historical RETECO panels with 99 and 74 repairable lists. Those counts combine the decision to swap and the choice of challenger. This replay gives every method the same ten documents and the same frozen Mixedbread logits. Each method can exchange the original first result with one of the other nine. The remaining positions keep their original document IDs. [Prior nomination audit](HEAD_RELEASE_20261130.md#candidate-nomination-headroom) · [Registered protocol](https://github.com/WisdomJonothan/20261108/blob/e0407d5d70e6115c355af979b615f298c66d6625/docs/HEAD_NOMINATION_PROTOCOL_20261130.md)

Let \(y_0\) be the incumbent's binary relevance, \(y_j\) the challenger's and \(c_j\) the first-versus-current discount gap. The exact swap gain is \(c_j(y_j-y_0)/\mathrm{IDCG}\). The two probability approaches estimate this same quantity. The shared fit estimates challenger relevance across all starting lists. The conditional fit learns \(y_j\) separately on lists with a judged-positive incumbent and with a benchmark-zero incumbent. If \(h=\widehat P(y_0=1)\), its signed challenger expectation is \((1-h)\widehat P(y_j=1\mid y_0=0)-h\widehat P(y_j=0\mid y_0=1)\). Both use inverse-IDCG training weights, the same head probability and the same estimate of inverse IDCG for comparing query priorities. The exact-gain ridge control predicts the signed, inverse-IDCG-adjusted relevance difference directly and applies the same position factor. Both probability approaches share the same features and regularization. [Metric-weighted learning](https://www.microsoft.com/en-us/research/wp-content/uploads/2016/02/LambdaMART_Final.pdf) · [Risk-sensitive ranking](https://www.cs.cmu.edu/~pbennett/papers/wang-et-al-sigir-2012.pdf)

The fixed-query comparison changes only the nominee on the questions for which the earlier ranker proposed a different first result. The equal-count comparison lets each method assign the same number of swaps by predicted utility within every evaluation group. All methods make at most one swap per chosen query. The third comparison uses judgments to reveal which questions have any useful candidate, then measures the useful nominations both across all those questions and inside the earlier edit mask. That audit conditions on opportunity and does not contribute labels to the decisions.

All fitting uses the original 450 native questions. Native results use the relevant held-domain exclusion. The 165-query History replay uses its earlier independent set of starting scores on the dense plus zero-shot BGE stack and excludes all History fitting labels. The fresh 96-question MuSiQue-Ans sample uses the exact frozen RETECO paper stack and the shared 21,100-paragraph corpus. This new cohort uses 32 questions from each hop stratum following the first 192 per stratum by the existing hash order. Both IDs and normalized texts are disjoint from the earlier sampled blocks. The earlier MuSiQue and MultiHop-RAG samples are retrospective checks of the fixed rules. Competition development and test scores are separate. [History starting lists](NATURAL_EVIDENCE_AND_EXCHANGE_20261129.md#fixed-exchange-on-the-remaining-history-group) · [MuSiQue-Ans](https://aclanthology.org/2022.tacl-1.31/) · [MultiHop-RAG](https://arxiv.org/abs/2401.15391)

## RETECO training-side replays

| Panel | Starting order | Original nominee on fixed queries | Marginal on fixed queries | Conditional on fixed queries | Conditional with same edit counts |
| --- | ---: | ---: | ---: | ---: | ---: |
| 450, leave-domain-out | 0.31347 | 0.31372 | 0.31384 | 0.31384 | 0.31724 |
| 242, 13 domains | 0.27935 | 0.29802 | 0.29807 | 0.29807 | 0.29680 |
| 191, 8 domains | 0.28212 | 0.28452 | 0.28452 | 0.28452 | 0.28486 |
| History 165, different starting ranker | 0.31542 | 0.32082 | 0.32082 | 0.32082 | 0.32096 |

Both probability models choose the exact same challenger on all 50 fixed-query edits in the 242 and 191 panels. Across all 433 topics they agree on 427 candidates. Their primary score difference is zero. At equal edit counts they still have identical macro points on both panels. The direct metric fit chooses one more helpful candidate on the 242 and reaches 0.29817, +0.00015 [0.00000, 0.00040] over the earlier nominee at the same 33 edited questions. In History the highest raw independent scorer among ranks two through ten gives 0.32310 with the fixed edit mask, while both probability fits reproduce the earlier nominee's 0.32082. With free allocation under equal counts, plain pointwise relevance gives 0.28558 on the 191, while the original fixed mask and original nominee give 0.28452. Intervals are paired 95% percentile bootstrap intervals over question sources within each domain or hop stratum, with 10,000 draws. Native scores use equal weights across the represented domains.

### Where the 173 opportunities go

The 99 and 74 cases with some helpful challenger were counted over the full evaluation panels. Only 18 and 11 of those cases belong to the previous edit masks. The earlier 8 and 3 realized useful nominations measure the result of both stages together. If it recommends a challenger on every topic for diagnosis, the earlier ranker puts a helpful one first among the nonhead candidates on 40/99 and 31/74 cases. The conditional estimator gives 41/99 and 26/74. Separating activation from nomination changes the interpretation of the earlier 11/173 count.

| Qrel-guided diagnostic | RETECO 242 | RETECO 191 |
| --- | ---: | ---: |
| Starting score | 0.27935 | 0.28212 |
| Best challenger within the old edit mask | 0.31226 | 0.29625 |
| Best query allocation with the original nominee and the old per-domain caps | 0.31119 | 0.29866 |
| Best query and challenger under the old per-domain caps | 0.32984 | 0.32352 |
| Best challenger per query across the entire panel | 0.39661 | 0.40025 |

The budgeted rows allow up to each old domain count. They use the judgments only after the predictions were frozen. Given ideal nominations, moving the same edit budget to better questions would add +0.01758 and +0.02727 relative to ideal nomination inside the old mask. The headroom from better query allocation and better challenger selection is material for both panels. The learned methods using this score bank leave most of it unclaimed. The prior official RETECO dev reference is 0.40674.

## Independent multi-evidence retrieval

### Fresh MuSiQue-Ans evaluation

The 96 new questions cover 32 each of the two-, three- and four-hop strata. The top ten of the frozen paper stack score 0.62716. Each policy receives the same 22 swaps in the equal-count comparison, with the counts fixed separately for each hop stratum. The public summary contains the full set of registered contrasts and reports top-two evidence recall alongside nDCG@10.

| Candidate rule | Fixed questions | Same per-stratum counts |
| --- | ---: | ---: |
| Original nominee | 0.62422 | 0.62451 |
| Highest raw challenger score | 0.62268 | 0.62692 |
| Pointwise challenger relevance | 0.62219 | 0.62398 |
| Marginal expected gain | 0.62449 | 0.62872 |
| Conditional expected gain | 0.62414 | 0.62837 |
| Conditional nomination without position discount | 0.62219 | 0.62398 |
| Direct metric fit | 0.60841 | 0.60817 |

Under the equal-count rule, marginal gain improves the mean by +0.00156 [−0.01178, +0.01468] versus the frozen starting order and +0.00421 [−0.00196, +0.01188] versus the original nominee under the same allocation budget. It makes five helpful, four harmful and thirteen neutral changes. Conditional minus marginal on the fixed queries is −0.00035 [−0.00541, +0.00436]. One supporting-evidence measure responds differently from nDCG. At the same counts, top-two evidence recall is 0.42274 for the conditional fit and 0.41927 for the marginal fit, with 0.41753 for the frozen list. Of 21 queries with a helpful candidate, the earlier mask includes six. Given the same per-stratum budget, the judgment-guided score is 0.64339 with ideal nomination on the old mask and 0.68085 with ideal allocation and nomination. [MuSiQue aggregate results](../results/analysis/first_nomination_musique_20261130.json)

### Retrospective checks

On the earlier 144 MuSiQue-Ans queries, marginal and conditional agree by score in both comparisons. The score is 0.56993 with the fixed mask and 0.56285 at equal counts, compared with 0.57109 for the frozen starting lists. On the 24 temporal MultiHop-RAG questions, the two probability models score 0.76728 with the fixed mask. All same-count arms score 0.77352 versus the 0.74342 starting score. The paired 95% interval for that change is [0.00000, +0.06864]. That observed gain is shared by all seven rules. [MultiHop-RAG temporal aggregate results](../results/analysis/first_nomination_multihop_temporal_20261130.json)

## Inference cost

These measurements are for the fresh 96 MuSiQue queries on an RTX 4060 Laptop GPU. Model inputs count independent texts or query–document windows. GPU batches count forward calls over those inputs. Input tokens exclude padding. The full stack includes query encoding against cached corpus embeddings, tuned BGE reranking, and the added ten-document reader. Each stage releases GPU memory before the next, so the combined peak is the largest stage peak. The measured policy comparisons share all their model outputs.

| Measurement | Added Mixedbread reader | Three scoring phases, combined |
| --- | ---: | ---: |
| Model inputs per question | 10.00 | 118.01 |
| GPU forward batches per question | 0.625 | 4.688 |
| Input tokens per question | 1,451 | 18,822 |
| Generated tokens per question | 0 | 0 |
| Scoring time per question | 0.228 s | 1.430 s |
| Scoring throughput | 4.39 questions/s | 0.70 questions/s |
| Peak allocated GPU memory | 1,672 MiB | 1,672 MiB |
| Scoring GPU-hours per 1,000 questions | 0.0632 | 0.3972 |

The sum of the complete processes for these three stages is 196.60 seconds, or 0.5689 GPU-hours per 1,000 questions when counted as occupied time. This includes process startup, model loading and work inside those drivers. The one-time corpus embedding and the separate CPU preparation and fusion are outside that figure. The money cost per 1,000 is the occupied GPU-hours multiplied by the local or contracted hourly rate. The four native replays and the two retrospective external checks reuse stored outputs with zero additional GPU queries. The model fits take 3.73 CPU seconds, and applying all methods to the original 883 native lists takes 0.117 CPU seconds. The complete CPU application to the fresh 96 lists takes 0.067 seconds.

## What the experiment narrows down

The expected change in nDCG from a single swap is linear in the two binary gains once the query normalization is accounted for. With the same evidence available to both policies, accurate weighted marginal estimates already determine the expected gain. Splitting the challenger fit by judged incumbent status changes how those estimates are learned. With the frozen logits, that split leaves the native choices almost entirely unchanged. The more immediate research target is question allocation. A controlled follow-up can use a shared evidence reading pass to score two distinct events, whether the first document meets the query's decisive constraints and whether a candidate supplies a supported correction. Keep the ten documents, edit quota and input budget fixed. Measure detection of repairable queries, successful swaps within that group, and harmful swaps before evaluating the held-out system score. This design tests whether evidence taken from the text explains the large allocation gap. [RETECO aggregate results](../results/analysis/first_nomination_reteco_20261130.json)

## Reproduction

Recreate the local native rank and score archive using the [fixed-list replay](SAME_TEN_DISCOUNT_20261130.md). Use the cached 165-query History bank from the [earlier report](NATURAL_EVIDENCE_AND_EXCHANGE_20261129.md#reproduction) for the additional native check.

~~~bash
python scripts/replay_first_nomination.py native-rank --native-ranks previous-native-ranks.json.gz --history-scores history-ranks.json.gz --data data/track1_tempo --output nominations-native.json.gz
python scripts/replay_first_nomination.py grade --ranks nominations-native.json.gz --data data/track1_tempo --output nomination-native-summary.json
python scripts/audit_first_nomination_budget.py --ranks nominations-native.json.gz --data data/track1_tempo --output nomination-native-budget.json
python scripts/prepare_nomination_musique.py --external external-data --previous-plan first-transfer-plan.json earlier-96-plan.json earlier-144-plan.json --output new-musique
~~~

Run the canonical dense encoder, tuned BGE and equal-z fusion from the [previous transfer instructions](SAME_TEN_DISCOUNT_20261130.md#reproduce), and reuse the exact validated corpus-embedding cache. Then run the common top-ten scorer and the frozen nomination rules. Use unique output paths. The prior MuSiQue and news banks run through the same external commands with the retrospective flag.

~~~bash
python scripts/score_head_release_transfer.py --transfer new-musique --model /models/mxbai-rerank-large-v1-98f6558 --output new-musique-scores.json.gz
python scripts/replay_first_nomination.py external-rank --scores new-musique-scores.json.gz --fitted nominations-native.json.gz --output new-musique-nominations.json.gz
python scripts/replay_first_nomination.py grade --ranks new-musique-nominations.json.gz --external external-data --output new-musique-summary.json
python scripts/audit_first_nomination_budget.py --ranks new-musique-nominations.json.gz --external external-data --output new-musique-budget.json
~~~
