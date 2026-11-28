# Route extra reading by previewing evidence beyond the current head

## Fixed protocol

We measure uncertainty among already read results, the opportunity to promote judged evidence from below the visible head, and the utility of running a particular reranker. Prior work allocates comparisons using ranking uncertainty, reranks with respect to aspects covered by the current set, and retrieves candidates to support a plan selected while reranking. Selective query processing already optimizes expected retrieval quality and downside risk. Our comparison uses a fixed one-swap correction and tests whether a label-free preview of the unread suffix can target it. [AcuRank](https://proceedings.neurips.cc/paper_files/paper/2025/hash/25d19cd0e9cc24869b1ed5669ea2fc83-Abstract-Conference.html) · [xQuAD](https://doi.org/10.1007/978-3-642-12275-0_11) · [Adaptive Retrieval for Reasoning](https://aclanthology.org/2026.acl-long.1734/) · [Selective Query Processing](https://arxiv.org/abs/2305.18311)

An earlier RETECO experiment estimated the expected count of positives in the current ten. A second spent neural scoring on both requirements before choosing different swaps. This comparison makes the routing decision before the extra model reads and uses an identical action across policies. [Coverage-routed admission](COVERAGE_ROUTED_ADMISSION_20261127.md) · [List-conditioned admission](LIST_CONDITIONED_EVIDENCE_ADMISSION_20261128.md)

Use the exact archived top ten and frozen Mixedbread scores for 883 RETECO training-side topics. The three panels totaling 450 topics fit a router when needed. The 242- and 191-topic panels are separately scored evaluation sets; both have earlier project exposure. Exclude the evaluation domain from all fits used to score it. No new official dev or test access. For external diagnostics, use the 144 prior BM25-start and 48 frozen-paper-start topics from each of MultiHop-RAG and MuSiQue, with their unchanged Qwen scores and previously archived model-stage telemetry. The external policies are all label-free and the four starts are reported individually. The main results retain the exact starting order except for the one permitted action.

For each question, expose the first four existing document scores to the routers. A deeper read returns the six existing scores for positions five through ten. The actor chooses the highest-scoring of those six. It swaps that document with the incumbent at rank two only if its independent model score is strictly larger. Every routing policy uses this same action. The first result and exact ten document IDs remain fixed. A router chooses exactly the nearest third of queries, with a minimum of one, in each evaluation domain or original external stratum. Divide the gap between the two best candidates at ranks two through four by the standard deviation of the four visible scores. Use SHA-256 for deterministic ties and one exact-quota random policy. Also compare to the exact expected random score under the same per-stratum quotas. Always read and no change are reference arms.

For preview, use the same archived excerpts, split the query into literal sentences or semicolon clauses, and retain terms weighted by inverse frequency in the ten excerpts. Use ordinary word overlap, including year tokens without interpreting temporal relations. For each clause compute the best weighted term coverage among already-read documents and among the six previewed candidates. Rank questions by the mean positive gain of suffix coverage over head coverage. The matched controls use only the head deficit, only the suffix's best clause coverage, or the visible model margin. Native learned controls use identical standardized features and fixed ridge strength to predict either the attainable nDCG gain of a perfect swap or the signed nDCG change of the actual fixed actor. For each held-out domain, fit only on the eligible subset of the 450 discovery questions, with domains weighted equally. This comparison changes the training target alone. No arm sees suffix neural scores before deciding how to assign the budget.

Freeze policy rankings and record a digest before scoring evaluation labels. Use macro nDCG@10 primary, evidence recall@2 secondary, paired query bootstrap within domains or strata, and report each domain. An oracle over the actual fixed actor and an oracle over all six possible swaps estimate value lost in choosing queries and in judging documents, respectively. These are diagnostic ceilings with ground-truth access. Test whether the preview or a learned variant beats the maintained ranking, the visible gap, and quota-matched random on both training-side evaluation panels. Report all results and leave the official configuration fixed unless the training evidence justifies a separate confirmation.

As a distinct diagnostic, require rank two to be judged zero and exactly one judged-positive document among original ranks three and four. Keep ranks one and two fixed, and use the earliest benchmark-zero document at ranks five to ten. Swap this suffix document with the judged-positive head document to simulate lost visible evidence. A placebo swaps it with the other head document, which is benchmark-zero. Both reassign the positions of the same fixed ten candidates and rebuild only the routing features. Count whether the evidence-removal intervention raises the preview signal more than the placebo. In RETECO, also count actual labeled evidence steps removed from head coverage by the intervention. These label-guided synthetic swaps diagnose signal response. The scores reported for natural rankings do not use these swaps.

Report the rank calculation, preview CPU time and model input counts. The earlier Qwen caches provide per-stage inputs, tokens, wall time, throughput and peak GPU allocation for each external policy. Tokenizer replay uses the native scorer's original 192-token query and 512-token pair caps. Profile the same four- and six-document batches on the 433 native holdouts. Use the originally cached logits for the ranking experiment and the new timing measurements for inference costs. Treat routed costs as replays of the stages each policy would use.

## RETECO training-side results

| Policy | 242 queries, 13 domains | 191 queries, 8 domains |
| --- | ---: | ---: |
| Maintained order | **0.27935** | **0.28212** |
| Run the fixed swap on every query | 0.26703 | 0.28111 |
| Visible score gap | 0.28145 | 0.28236 |
| Head deficit | 0.27585 | 0.28094 |
| Suffix overlap | 0.27389 | 0.28302 |
| Evidence preview | 0.27268 | 0.28334 |
| Quota-matched random, one fixed seed | 0.27167 | 0.28440 |
| Quota-matched random, exact expectation | 0.27481 | 0.28181 |
| Predict attainable swap gain | 0.27542 | 0.28013 |
| Predict actual actor gain | 0.27359 | 0.28202 |
| Oracle chooses when to run the fixed actor | 0.28569 | 0.29062 |
| Oracle also chooses the correct legal swap | 0.30522 | 0.31249 |

The evidence preview changes −0.00667 [−0.01830, +0.00224] and +0.00122 [−0.00385, +0.00648] from the maintained orders. Against the visible gap, the changes are −0.00878 [−0.01955, −0.00062] and +0.00098 [−0.00440, +0.00664]. Against quota-matched random in expectation, they are −0.00213 and +0.00153. The two fitted targets change order between the panels. No new policy passed the screen. The official development ranking and test data remained outside the study. [Native scores and ranks](../results/analysis/preview_routing_reteco_train_20261129.json.gz)

### Determine where the swap loses value

Perfect scheduling captures at most **+0.00634** and **+0.00850** with the fixed actor, versus **+0.02587** and **+0.03038** with a label-guided choice of legal swap. These are ceilings under the same per-domain quota. The actual actor can use approximately one quarter of the achievable gain even under oracle routing.

| Candidate decision on natural lists | 242 queries | 191 queries |
| --- | ---: | ---: |
| Positive swap is available among the six challengers | 55 | 40 |
| Model's first challenger enables a positive swap, before its incumbent check | 17 | 13 |
| Model's best three contain a challenger enabling a positive swap | 36 | 27 |
| Fixed actor actually improves the ranking | 14 | 11 |
| Fixed actor worsens the ranking | 29 | 15 |

The single best Mixedbread challenger misses **65 of 95** beneficial opportunities before comparing scores with the incumbent. The raw-score incumbent check rejects five more beneficial moves. A label-aware verifier limited to the strongest three could gain +0.01776 and +0.02117 with the same routing budget. The top-three audit was added after seeing the primary ranking results. It measures the value available to a future comparison strategy.

### Compare three nominees on the same read budget

The top-three audit motivates a second training-side diagnostic on the same panels. It freezes the gap-based route and quota-matched random expectation as evaluation schedules. For a routed query, score the same six candidates and allow only the strongest three to challenge rank two. Fit one shallow regressor to the signed nDCG effect of swapping each candidate with rank two. Its inputs are the difference in standardized model score, log-rank separation, difference in whole-question word overlap, and difference in mean literal-clause overlap. Fit a matched model that also sees each candidate's lexical support in excess of the retained three head documents and subtracts the same excess for the incumbent. Both fits use the same top-three candidates, labels, fixed ridge penalty, and domain weights. Each can abstain when all predicted gains are nonpositive. Apply the 450-topic fits to the same two evaluation panels with held-out domains excluded. The prepared model scores, GPU calls, and allowed edits are shared with the original actor. The earlier results informed this diagnostic.

| Schedule and swap decision | 242 nDCG@10 | 191 nDCG@10 |
| --- | ---: | ---: |
| Maintained order | 0.27935 | 0.28212 |
| Random expectation, fixed raw-score actor | 0.27481 | 0.28181 |
| Random expectation, calibrated comparator | 0.27949 | 0.28178 |
| Random expectation, head-conditioned comparator | 0.27966 | 0.28178 |
| Visible gap, fixed raw-score actor | 0.28145 | 0.28236 |
| Visible gap, calibrated comparator | 0.27935 | 0.28212 |
| Visible gap, head-conditioned comparator | 0.27895 | 0.28212 |

In the 242-topic random allocation, calibration recovers +0.00468 [0.00034, 0.00968] versus the raw actor, mostly by abstaining. Before routing, it proposes six swaps versus 164. The head-conditioned score adds +0.00017 [−0.00039, +0.00092] to calibration there and leaves the 191-topic score equal. Under the gap route it changes −0.00039 and 0. The remaining top-three ceiling calls for testing a verifier that checks concrete support in the passage, including what would be displaced from rank two. The current word-coverage feature fails to produce a stable gain under the matched budget. [Matched comparator rankings](../results/analysis/preview_comparator_reteco_train_20261129.json.gz)

The controlled intervention creates 51 and 38 matched cases. The preview responds more to removing a judged-positive document than to the placebo move in 28/51 and 16/38 cases. It ties the placebo 14 times in each panel. Among the 61 cases where the removal loses an annotated step from the first four, the preview responds more in 31 and the visible gap responds more in 30. These interventions keep text and candidate IDs fixed and show that cheap lexical overlap and head uncertainty are both imperfect signals of missing evidence. Performance on the original lists is scored separately.

## Independent external results

These are routing replays with the archived Qwen 0.6B logits and exact starting lists. The BM25 and frozen-paper samples use disjoint topics. The native fits are absent from all external policies.

| Collection and starting rank | Maintained nDCG@10 | Gap | Random expectation | Preview | Preview vs maintained |
| --- | ---: | ---: | ---: | ---: | ---: |
| MultiHop-RAG, BM25, 144 | 0.75056 | 0.75439 | 0.75345 | 0.75806 | +0.00751 [0.00035, 0.01511] |
| MultiHop-RAG, frozen paper, 48 | 0.77193 | 0.76406 | 0.76920 | 0.77052 | −0.00142 [−0.01672, 0.01362] |
| MuSiQue-Ans, BM25, 144 | 0.40078 | 0.40893 | 0.40700 | 0.41211 | +0.01133 [0.00481, 0.01858] |
| MuSiQue-Ans, frozen paper, 48 | 0.60089 | 0.60116 | 0.60200 | 0.60912 | +0.00822 [0.00000, 0.01860] |

On MuSiQue the preview also beats quota-matched random in expectation on both starts, by +0.00511 [0.00018, 0.01034] and +0.00712 [0.00096, 0.01474]. On the frozen news start it drops by 0.00142 relative to the unmodified rank. These comparisons support a limited finding for the Wikipedia evidence task. They leave the published RETECO system scores separate. [BM25 news](../results/analysis/preview_routing_multihop_news_bm25_20261129.json.gz) · [Frozen news](../results/analysis/preview_routing_multihop_news_frozen_20261129.json.gz) · [BM25 MuSiQue](../results/analysis/preview_routing_musique_bm25_20261129.json.gz) · [Frozen MuSiQue](../results/analysis/preview_routing_musique_frozen_20261129.json.gz)

## Inference cost

These costs measure the incremental reranking stages on a laptop RTX 4060 with within-query batches. Throughput uses model-stage time including pair tokenization and GPU synchronization. The preview itself takes about 1–3 ms of CPU time per question. Inputs count every query–document sequence and tokens count actual attention-mask positions. The RETECO results use new timing measurements on all 433 holdout questions. The measured batches and historical ranking scores use the same examples with different batch composition, so the stored logits and rank digests remain the reference for effectiveness. The routed controls use the same number of reads, with slightly different token and latency totals depending on the questions selected. The run uses local weights with zero API charges. At an illustrative USD 1 per GPU-hour, the final column is also the incremental dollar estimate per 1,000 questions. Base system measurements are in the earlier transfer report. [Base system measurements](FROZEN_EXTERNAL_STACK_20261129.md)

| Evidence preview policy | Inputs / GPU forwards per query | Input tokens/query | Seconds/query | Peak MiB | Queries/s | Tokens/s | GPU-hours/1,000 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RETECO training-side 242 | 6.03 / 1.34 | 2,086 | 0.226 | 1,271 | 4.42 | 9,210 | 0.0629 |
| RETECO training-side 191 | 5.98 / 1.33 | 1,998 | 0.219 | 1,271 | 4.57 | 9,133 | 0.0608 |
| MultiHop-RAG, BM25 | 6.00 / 1.33 | 1,587 | 0.167 | 1,319 | 5.97 | 9,479 | 0.0465 |
| MultiHop-RAG, frozen | 5.88 / 1.31 | 1,536 | 0.159 | 1,327 | 6.31 | 9,686 | 0.0441 |
| MuSiQue-Ans, BM25 | 6.00 / 1.33 | 1,187 | 0.150 | 1,222 | 6.65 | 7,896 | 0.0417 |
| MuSiQue-Ans, frozen | 5.88 / 1.31 | 1,251 | 0.145 | 1,230 | 6.90 | 8,628 | 0.0403 |

Reading all ten on RETECO takes 0.373 and 0.365 seconds per question, with 10 inputs and two GPU forwards. Reading the deeper six only within quota uses about 39–40% less measured model-stage time. The saved time and the ranking result should be reported together.

## Reproduce

Run the new evaluator from the repository with the original train labels and the prior frozen model inputs and score files. `input-450`, `input-242`, and `input-191` are the original fifth-ranker packages. Keep all five native panels complete. Each command uses a new output path. [Fifth-ranker archive preparation](FIFTH_RANKER_20261127.md)

```text
python scripts/eval_evidence_preview_routing.py prepare-native --inputs input-450.json.gz input-242.json.gz input-191.json.gz --scores score-450.json.gz score-242.json.gz score-191.json.gz --tokenizer models/mxbai-rerank-large-v1-98f6558/tokenizer.json --output native-preview.json.gz
python scripts/eval_evidence_preview_routing.py profile-native --inputs input-242.json.gz input-191.json.gz --model models/mxbai-rerank-large-v1-98f6558 --output native-profile.json.gz
python scripts/eval_evidence_preview_routing.py evaluate --prepared native-preview.json.gz --profile native-profile.json.gz --data data/track1_tempo --output native-result.json.gz
python scripts/replay_preview_comparator.py --prepared native-preview.json.gz --data data/track1_tempo --output comparator-result.json.gz
```

For each external start, pass its original fixed input bundle and saved rank result to `prepare-external`. Use `--dataset multihop_news` or `musique` and `--start bm25` or `frozen`. Then run `evaluate` with the independent corpus release folder as `--data`. The previous reports give the labels, input construction and scoring commands. [Depth experiment](REFERENCE_OR_DEPTH_20261129.md) · [Frozen-system add-on](FROZEN_EXTERNAL_STACK_20261129.md)
