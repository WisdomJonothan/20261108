# Check whether score gains come from the same passage

The [minimal time edits](MINIMAL_TIME_HEAD_20261129.md) made two scorers promote the same passage about a country that the question explicitly excluded. This trial tests a specific mechanism. Ranking may reward a document for answering the question in one window and for reacting to a changed temporal condition in another. Score both signals on each window and check how much of the document ranking depends on allowing them to come from different places.

## Fixed protocol

Reuse all 883 archived training rankings, the same 41 reviewed before/after topics, and the original four possible first-place documents. Reuse the unchanged original-text excerpts from the prior replay. Split each excerpt at the existing additional-excerpt separator. Use 72-word contiguous windows at stride 48 in each source piece, including a final window ending at the last word. A short piece yields one window. Keep document ID, piece number, word offsets and hashes. No window crosses a separator. Each window fits the shared 512-token evidence protocol with room for the complete focused and foil questions.

For each window use the same checkpoint to score the original full question, the focused sentence, its reversed time condition and its synonymous control. The first 192 tokens of the original input use the prior tokenizer. Score with frozen Mixedbread and Qwen3-Reranker-0.6B. Define A as the full-question raw score standardized across all of a question's four documents and their windows. Define B as the focused-minus-reversed difference, centered and divided by the larger of its raw standard deviation and the full-question raw standard deviation. The paraphrase difference uses the same divisor as B.

| Policy | Pooling within a candidate document |
| --- | --- |
| Direct window | Highest A |
| Independent windows | Highest A plus highest B, each chosen separately |
| Same window | Highest A + B from a single window |
| Shuffled windows | Highest A + rotated B within that same document |
| Paraphrase placebo | Highest A plus its same-window synonymous contrast |

The within-document rotation is by one window and retains every time score, all relevance scores and the independently pooled document score. It changes which local sources are paired. The same-window score can never exceed the independent score in these shared units. Their difference shows exactly how much a document benefits from combining the two separately selected signals. Both are model scores and a shared span does not certify that its content meets both conditions.

Every policy applies the same rank discount plus standardized document scores over the fixed four. Swap only with the first document. Keep the original order of all other results. Freeze all ranking hashes before opening training judgments. Report selected and full-panel domain macros and the number of positive first placements gained and lost. Count disagreements between score maxima among documents with more than one window, including the rates separately for judged positives and benchmark zeros. Report which first-place decisions differ between joint and independent pooling. Advance only with positive effects over the maintained ranking, direct scoring, independent pooling, rotated pairing and paraphrase in both populations and every domain omission. These 41 reviewed questions have prior experiment exposure. No official dev or test judgments enter the replay.

[MRAG](https://aclanthology.org/2025.findings-emnlp.167/) scores fine-grained evidence with semantic and symbolic temporal components. [Timeline-constrained retrieval](https://arxiv.org/abs/2611.04343) compares ordered and unordered alignments on the same sentence match matrix. Here the two scores are full-query relevance and a model's response to a temporal edit. The within-document rotation checks whether the source pairing matters while preserving both score distributions. This experiment tests within-document pooling for an individually requested condition. Contributions to a multipart answer can still come from different documents.

## Broader check of the direct window control

The Mixedbread direct control improved two reviewed queries and harmed none. The remaining 428 of the archived 450 questions provide a separate fixed screen for that control. Exclude all reviewed time topics by ID, including the 22 from this population. Reuse their original stored, untrimmed excerpts and the published 192-token query scoring. Split them with the same 72/48 window policy. The tokenizer check catches an exceptionally long code token in this larger group. Clip only the overflow windows to the model budget before scoring and count them in the replay. Compare the maintained rank, previously scored complete excerpts and the maximum native window score. All arms use the same checkpoint, documents and single-swap prior. A diagnostic agreement policy swaps only when the complete and window scores independently choose the same entrant. Set the decision criterion before scoring this group. Favor the window method only when it improves against maintained ranks and complete excerpts in the pooled 428, each of their three archived groups, and every domain omission. These training topics have prior project exposure and were outside the initial time-window experiment. The full excerpt has one model score per document and the maximum window method has several when needed.

## Results on the reviewed temporal topics

| Rule | Mixedbread, 41 topics | Qwen, 41 topics | Mixedbread, 883 topics | Qwen, 883 topics |
| --- | ---: | ---: | ---: | ---: |
| Maintained order | 0.36620 | 0.36620 | 0.30827 | 0.30827 |
| Direct window | 0.38610 | 0.36089 | 0.30953 | 0.30798 |
| Independent windows | 0.36493 | 0.36140 | 0.30819 | 0.30802 |
| Same window | 0.36397 | 0.36140 | 0.30807 | 0.30802 |
| Shuffled windows | 0.37369 | 0.36089 | 0.30822 | 0.30798 |
| Paraphrase placebo | 0.38610 | 0.35843 | 0.30953 | 0.30792 |

Across 41 topics and 164 documents, there are 493 windows. All four query views use them, for 1,972 scores per checkpoint. Mixedbread scores them in 26.4 seconds and Qwen in 38.6 seconds. The 144 documents with multiple windows include 33 judged positives. No common maximizing window exists on 92 for Mixedbread (21/33 positives, 71/111 benchmark zeros) and 95 for Qwen (25/33, 70/111). Counting only physically nonoverlapping spans still gives 47 and 43, respectively. Divergent maxima occur frequently among both relevance groups.

Enforcing the same window instead of independent pooling changes three Mixedbread first-place decisions. All three preserve the maintained first document. One preservation improves nDCG, one harms it and one leaves it unchanged. The selected-set paired difference is −0.00095 [−0.00766, +0.00385]. Qwen changes one first-place decision with identical per-query nDCG under the two policies. Neither scorer passes the transfer screen.

The conscription question illustrates two routes to the same initial error. In Mixedbread, the Ukraine article's strongest full-query window and strongest temporal-response window differ. Independent pooling effectively combines both strengths and promotes the article. Same-window pooling keeps the original document about other countries. For Qwen, the best full-question window on the Ukraine article is already far above the best window on the eligible article (raw yes-minus-no logits 9.00 versus 0.50). Its incorrect selection survives every window policy. The source pairing can cause an individual promotion, and the scorer can also place a high relevance value on an ineligible source passage. A shared location helps investigate the former.

An independent replay verifies the hashes for all source windows, every pooling calculation, all frozen swaps and nDCG. The differences in maxima are defined on spans and measure model behavior at the chosen window size. [Mixedbread scores, windows and ranks](../results/analysis/passage_alignment_mixedbread_883_20261129.json.gz) · [Qwen scores, windows and ranks](../results/analysis/passage_alignment_qwen_883_20261129.json.gz)

## Result of the broader direct-window check

| Mixedbread control on the remaining 428 questions | 13-domain macro nDCG@10 | First-place changes | Positive first places gained / lost |
| --- | ---: | ---: | ---: |
| Maintained order | 0.31068 | 0 | 0 / 0 |
| Complete stored excerpt | 0.31042 | 107 | 19 / 14 |
| Best window | 0.30873 | 99 | 18 / 12 |
| Agreement on the entrant | 0.30759 | 65 | 12 / 8 |

Best-window scoring changes nDCG by −0.00168 [−0.00791, +0.00397] versus the complete-excerpt scorer. It improves in one of the three archived groups and declines in two. There are 4,896 window scores, six budget clips and 107.4 seconds of model inference. Where all four complete excerpts fit the original query-document budget (368 topics), best-window scoring also trails complete excerpts, at 0.30364 against 0.30659. Its smaller-screen gain fails to reproduce on the broader population. Independent arithmetic verifies all candidate IDs, first-place changes, pooled scores and panel scores. [Larger matched replay](../results/analysis/direct_head_windows_428_20261129.json.gz)

## Replay

Rebuild the prior focused question inputs and fixed rankings from the [minimal time-edit experiment](MINIMAL_TIME_HEAD_20261129.md#reproduction). The passage prepare step uses those two files before scoring and writes the shared windows and hashes. Use new paths and pinned local checkpoints.

```text
python scripts/replay_passage_alignment_head.py prepare --base fixed-time-edit.json.gz --prior-inputs matched-time-inputs.json.gz --query-tokenizer models/mxbai-rerank-large-v1-98f6558 --score-inputs window-inputs.json.gz --output fixed-windows.json.gz
python scripts/eval_fifth_ranker.py score --inputs window-inputs.json.gz --model models/mxbai-rerank-large-v1-98f6558 --batch-size 16 --output mixedbread-windows.json.gz
python scripts/replay_passage_alignment_head.py score-qwen --model models/qwen3-reranker-0.6b --query-tokenizer models/mxbai-rerank-large-v1-98f6558 --score-inputs window-inputs.json.gz --output qwen-windows.json.gz
python scripts/replay_passage_alignment_head.py evaluate --fixed fixed-windows.json.gz --scores mixedbread-windows.json.gz --score-inputs window-inputs.json.gz --data-root data/track1_tempo --output alignment-result.json.gz
```

Repeat the evaluate stage for Qwen. For the 428-question check, use the archived fifth-ranker inputs and scores on 450 topics.

```text
python scripts/replay_direct_head_windows.py prepare --inputs inputs-450.json.gz --exclude results/analysis/minimal_time_head_selection_20261129.json --model models/mxbai-rerank-large-v1-98f6558 --score-inputs direct-window-inputs.json.gz --output direct-fixed.json.gz
python scripts/eval_fifth_ranker.py score --inputs direct-window-inputs.json.gz --model models/mxbai-rerank-large-v1-98f6558 --batch-size 16 --output direct-window-scores.json.gz
python scripts/replay_direct_head_windows.py evaluate --fixed direct-fixed.json.gz --whole scores-450.json.gz --score-inputs direct-window-inputs.json.gz --scores direct-window-scores.json.gz --data-root data/track1_tempo --output direct-window-result.json.gz
```
