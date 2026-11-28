# Balanced evidence pairing and independent transfer

The prior RETECO experiments showed two routes to a head error, one caused by combining strong scores from different source windows and one already present in the paragraph relevance score. A stronger score may simply prefer material that looks useful alone. This experiment asks whether a frozen model supplies a distinct signal about *which two documents belong together*. [Joint Passage Ranking](https://aclanthology.org/2021.emnlp-main.560/) and [SetR](https://aclanthology.org/2025.acl-long.861/) already model evidence sets. Our proposed control uses the same four documents in every allocation, once each. This makes any additive individual-document preference cancel exactly in the pairing contrast. Even with that cancellation, the score can still respond to layout, interference, source length or a property of the second pair.

## Frozen protocol

Use the [MultiHop-RAG](https://arxiv.org/abs/2401.15391) 609-article English news corpus as released by the authors. Select 48 answerable queries by a fixed ID hash from each pre-existing temporal, comparison and inference type. Select 48 answerable questions in each of the 2/3/4-hop groups from the public [MuSiQue-Ans](https://aclanthology.org/2022.tacl-1.31/) development file. Retrieve from a shared pool of all distinct development paragraphs, keyed by exact title and text. This global-corpus adaptation differs from MuSiQue's native per-question distractor QA task. For both external experiments fix CPU BM25 (k1=1.2, b=0.75), retrieve ten documents and change only the first four. No RETECO-trained checkpoint or corpus enters either external pipeline. Sample up to eight RETECO archived training queries per domain for a separate native replay of the same method, using their maintained candidate lists. Those topics have prior project exposure. Keep the official competition configuration, public dev and official test outside parameter selection and outside new inference.

Use the frozen Qwen3-Reranker-0.6B and the same official relevance instruction, in BF16. A literal lexical passage selector returns one 96-word excerpt per document. Within the 512-token limit, cap the query at 136 tokens and each source excerpt at 128. Use the same text in all arms. Independently score the four passages and keep the pointwise winner at rank one. Compare pointwise ordering, a lexical [MMR](https://www.cs.cmu.edu/afs/cs/Web/People/jgc/publication/MMR_DiversityBased_Reranking_SIGIR_1998.pdf) comparator, and two ways to add a pair signal. For each candidate d for position two, the ordinary pair arm adds the normalized model score for A+d. The balanced arm adds the normalized sum of the score for A+d and the score for b+c, where A is the anchor and b,c are the two other candidates. The weighted score in both arms adds equal standardized pointwise and interaction terms. Score every pair in both text orders and average its yes-minus-no logits. Each arm swaps a single document into rank two of the pointwise list. For the new bonus, each individual document appears exactly once in every pairing alternative, so replacing each pair score with (u_i+u_j+c) gives identical bonus totals. This protocol uses no fitted parameters.

Freeze ranking digests before evaluation. Track nDCG@10, source-evidence recall at two and three, and completion at two, with a paired query bootstrap. For external pilots use an equal-weight mean across the fixed strata, with separate temporal and hop-group results. Use equal-domain averages in the fixed RETECO sample. The methodological comparison is balanced versus the matched pointwise, direct-pair and lexical MMR controls. Advance only with a positive nDCG and evidence-recall difference against each control on both external datasets. Repeat in a larger untouched sample before opening competition dev or fitting a method. Report all arms and all predefined groups. These are small frozen-protocol pilots and do not compare to either benchmark's leaderboard.

Record all logical prompts and actual GPU forward batches, exact input-token counts including templates, forward-with-tokenization time per query, padded token throughput, and peak PyTorch GPU allocation per stage. Pointwise and MMR need only the initial stage. Anchor pair adds the six anchor prompts. Balanced pairing also needs the six non-anchor prompts. Cost per thousand queries is measured service time in GPU-hours and an illustrative cash equivalent at USD 1 per GPU-hour. Local model inference has zero API charges. The stage timer includes CPU tokenization, GPU synchronization and data transfer. BM25 index setup and online candidate prep stay separate from reranker inference. An end-to-end production latency comparison would have to include all upstream stages.

## Data and audit notes

The source of the MultiHop-RAG articles and questions is the [authors' release at revision 71ac0d0](https://huggingface.co/datasets/yixuantt/MultiHopRAG/tree/71ac0d0bd1f951d2d6b70311f7d2ae404e1ffa82). The 2,556 released records include 583 temporal, 856 comparison, 816 inference and 301 null queries. The evaluation uses only the answerable types. Corpus IDs use article URLs, and every cited URL in the release matches one of the 609 articles. The MuSiQue-Ans v1.0 development file is the 2,417-question file in the published format, obtained from a [pinned public mirror](https://huggingface.co/datasets/dgslibisey/MuSiQue/tree/c8f4f8c9465fb69d31a8eae894c3fd509c4ca321). The [authors' original repository](https://github.com/StonyBrookNLP/musique#data) gives its benchmark protocol and seed-dataset overlap guidance. This adaptation pools 21,100 unique paragraphs and uses the original supporting-paragraph flags as passage judgments.

| Input as used locally | SHA-256 |
| --- | --- |
| news-corpus.json | 20b61b5ab84de84a927420c5d265b7ec8d859ae49980699958a787ade9e4d28f |
| news-queries.json | 03cfb4926461f868684903aadc8024447bdda5bb3f6804741424cce338515bff |
| musique-dev.jsonl | 15fa63794d18a94ce12411aca6e2327e65b6e83b0b1490efab3f1962e48abf3b |

The shared scorer is the local [Qwen3-Reranker-0.6B revision e61197e](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B/tree/e61197ed45024b0ed8a2d74b80b4d909f1255473). Its pretraining provenance is outside project control. These independent collections and judgments are outside RETECO. Earlier [BRIGHT and BEIR](INDEPENDENT_ADMISSION_CHECK_20261127.md) tests reused released candidate rankings, and the historical FollowIR experiments use changed relevance instructions. Neither substitutes for running the new method on actual passages in independently released temporal and multievidence datasets. TempRAGEval is a relevant temporal replication candidate with Wikipedia evidence and 33.1 million official chunks. A retained-subset document pool would change its retrieval task. [TempRAGEval release](https://github.com/siyue-zhang/MRAG)

Recent [SetwiseEvalKit](https://arxiv.org/abs/2607.19747) evaluates redundancy, conflict and complementarity explicitly with rubric annotations. That literature already establishes the research problem of evidence-set quality. The specific contribution tested here is a controlled pairing intervention with exact cancellation of additive document preference on identical source sets, followed by a check that this signal survives final early-rank decisions. Relative to simple diversity, a matched implementation can preserve the actual query-relevant companion even when it has high lexical overlap with the anchor.

## Competition reference and historical cost audit

The frozen competition reference remains **0.40674 macro nDCG@10 on the 519-query, 13-domain RETECO dev**. Four-list consensus is 0.40400. The new local Qwen0.6B studies use the external or training-side populations declared above. Their per-query costs apply to their own scorer and candidate budgets. [Frozen competition evaluation](EVIDENCE_REASONER_20261125.md#let-two-scorers-justify-a-change-at-rank-one)

| Archived competition stage | Verified coverage | Sequence-level model inputs | Logged input tokens | Summed shard seconds | Peak allocated MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3-8B wide pointwise score used by the consensus | 484 of 519 topics with recoverable timings | 29,040 recorded of 31,140 required, 60/topic | 15,821,598 recorded | 5,014.44 | 17,515.28 |
| Qwen3-4B explanation and grading | All 519 topics, 7,266 query–document assessments | 21,798 input sequences, 42/topic, including direct grade, generation start and explanation-conditioned grade | Historical score archive records pairs, seconds and peak allocation | 5,777.01 | 12,936.35 |

The measured 8B subset processes 5.79 input sequences/s. It averages 32,689 input tokens and 10.36 summed-shard seconds per covered query. The 4B stage processes 1.26 document assessments/s and averages 11.13 summed-shard seconds/query. If each timed shard occupies one GPU, their respective stage costs are 2.88 and 3.09 GPU-hours per thousand covered queries. Shards ran concurrently, so sums are work estimates rather than measured single-user response latency. Autoregressive generation adds an unrecorded number of decoder forwards and output tokens to the 4B stage. Legacy timing and token coverage is incomplete for the remaining 8B examples, the 4B text and the upstream retrieval and scoring stages. A full competition cost, throughput and energy total call for a fresh instrumented end-to-end run of that frozen configuration. The new pilots below have complete per-query model-stage accounting. [Archived 8B and 4B score shards](../results/analysis/locked-local-vote-official-20261126.tar.gz) · [4B measurements](../results/analysis/evidence_reasoner_official_dev_20261126.json)

## Independent retrieval results

Each row uses the same candidate IDs within its dataset. Evidence recall is the fraction of the released relevant source IDs retrieved at the cutoff. All scores are equal-stratum means over the stated pilot.

| Collection | Questions | Policy | nDCG@10 | Evidence recall@2 | Evidence recall@3 | All evidence@2 |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| MultiHop-RAG | 144 | Fixed start | 0.75760 | 0.50116 | 0.60475 | 0.20833 |
| MultiHop-RAG | 144 | Pointwise | 0.78013 | 0.57292 | 0.63773 | 0.29167 |
| MultiHop-RAG | 144 | Lexical MMR | 0.76189 | 0.47627 | 0.60995 | 0.15278 |
| MultiHop-RAG | 144 | Anchor pair | 0.78067 | 0.57697 | 0.63542 | 0.29861 |
| MultiHop-RAG | 144 | Balanced pairs | 0.75557 | 0.43461 | 0.61632 | 0.06944 |
| MuSiQue-Ans | 144 | Fixed start | 0.43363 | 0.27488 | 0.33681 | 0.03472 |
| MuSiQue-Ans | 144 | Pointwise | 0.46908 | 0.33044 | 0.35301 | 0.04167 |
| MuSiQue-Ans | 144 | Lexical MMR | 0.46489 | 0.30845 | 0.35069 | 0.02778 |
| MuSiQue-Ans | 144 | Anchor pair | 0.47006 | 0.33623 | 0.35301 | 0.04861 |
| MuSiQue-Ans | 144 | Balanced pairs | 0.46070 | 0.28993 | 0.34317 | 0.02083 |

Single-document scoring improves over BM25 by **+0.02253** on the news benchmark (paired stratified bootstrap [ +0.00353, +0.04197 ]) and **+0.03545** on the Wikipedia benchmark ([ +0.01877, +0.05268 ]). The ordinary anchor pair adds +0.00054 and +0.00098 over pointwise scoring, with intervals [−0.00204, +0.00303] and [−0.00111, +0.00308]. Balanced pairing falls by **−0.02456** and **−0.00837** versus pointwise, and reduces evidence recall at both two and three. Its nDCG effects versus the matched anchor-pair comparator are −0.02510 [−0.03273, −0.01774] and −0.00936 [−0.01354, −0.00548]. Both external transfer criteria fail.

The 48 temporal news queries score 0.76141 with BM25, **0.80943** with pointwise or ordinary anchor pairing, and **0.77794** with balanced pairs. Evidence recall at two falls from **62.85%** for pointwise to **44.10%** for balanced pairing. Balanced pairing also trails pointwise nDCG in every other news type and each of MuSiQue's three hop groups. The fixed-anchor oracle can improve evidence recall@2 from 0.57292 to 0.64063 on MultiHop-RAG and from 0.33044 to 0.36111 on MuSiQue. There are 27 and 12 topics, respectively, where a positive replacement for rank two was already in the four documents. There is headroom even with the fixed pool.

Among the 91 news topics where balancing changes the second document relative to the ordinary anchor-pair rule, in **81** the raw score of the resulting output pair falls and the raw score of the unused pair rises. It changes the second choice on 63 MuSiQue topics, with **53** of that same pattern. News loses evidence recall on 54 questions and gains on 10 relative to the ordinary pair. MuSiQue loses on 20 and gains on one. The method cleanly removes additive preference, yet its two-pair objective makes the quality of the unreturned pair part of the decision. This is a measurable failure condition for this approach to balancing document relevance. An intervention that holds a background reference fixed across entrant choices would test the anchor-dependent effect while giving the unused comparison a fixed role. Evaluate any such revision on previously unused question IDs and compare it with the direct anchor-pair control at the same text and inference budget.

Normalized query strings have zero exact overlap between the two selected benchmark samples or with the official RETECO training questions. The endpoints are separate datasets and study metrics, including the scoped MuSiQue corpus adaptation. [MultiHop-RAG ranking and cost artifact](../results/analysis/balanced_evidence_multihop_news_20261129.json.gz) · [MuSiQue ranking and cost artifact](../results/analysis/balanced_evidence_musique_20261129.json.gz)

## RETECO training replay

This sample has 103 questions across the 13 domains, including seven in iota. The maintained order is the starting system. The other arms retain the same ten document IDs.

| Rule | Domain-macro nDCG@10 | Evidence recall@2 | Mean annotated step coverage@3 |
| --- | ---: | ---: | ---: |
| Fixed start | 0.33200 | 0.20117 | 0.38611 |
| Pointwise | 0.31020 | 0.15044 | 0.35370 |
| Lexical MMR | 0.31341 | 0.16940 | 0.36481 |
| Anchor pair | 0.31020 | 0.14596 | 0.36481 |
| Balanced pairs | 0.31131 | 0.15520 | 0.36481 |

The per-step figure uses the 90 annotated questions and averages over questions. Reordering the first four with the small Qwen scorer loses 0.02180 against the maintained rank. Balanced pairing adds only +0.00111 [−0.00419, +0.00642] over that pointwise control. Its domain-macro loss against the maintained rank is −0.02069. Most of the raw model-stage gain on the external BM25 starts does not transfer to this strong native start. The more useful next competition trial should preserve the existing first result and expand evidence availability on independently held-out training topics, using candidate recall and the labeled reorder ceiling to distinguish coverage limits from scoring limits. Apply a preregistered selection gate before any new dev readout. [Native ranks and costs](../results/analysis/balanced_evidence_reteco_train_20261129.json.gz)

## Measured inference costs

Single RTX 4060 Laptop GPU with 8,187.5 MiB total visible capacity, driver 566.36, CUDA 12.6, PyTorch 2.7.0+cu126, Transformers 5.22.2 and Python 3.12.7. Models are loaded and warmed once per dataset. Each timing uses one query at a time with prompt batches of 4, then 6, then 6 as applicable. Neither generation decoding nor API requests are used. Peak allocation includes model memory and tensors but excludes other GPU users and driver overhead. The artifacts also retain reserved-memory peaks, padded-token throughput and load seconds.

| Dataset | Model arm | Prompts / GPU batches per question | Input tokens/question | Mean seconds/question | Peak allocated MiB | Questions/s | Input tokens/s | GPU-hours/1,000 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MultiHop-RAG | Pointwise | 4 / 1 | 1,051 | 0.114 | 1,270 | 8.77 | 9,218 | 0.0317 |
| MultiHop-RAG | Anchor pair | 10 / 2 | 3,419 | 0.316 | 1,461 | 3.16 | 10,810 | 0.0879 |
| MultiHop-RAG | Balanced pairs | 16 / 3 | 5,785 | 0.523 | 1,461 | 1.91 | 11,063 | 0.1453 |
| MuSiQue-Ans | Pointwise | 4 / 1 | 812 | 0.114 | 1,228 | 8.76 | 7,109 | 0.0317 |
| MuSiQue-Ans | Anchor pair | 10 / 2 | 2,662 | 0.255 | 1,379 | 3.93 | 10,457 | 0.0707 |
| MuSiQue-Ans | Balanced pairs | 16 / 3 | 4,544 | 0.400 | 1,379 | 2.50 | 11,369 | 0.1110 |
| RETECO train | Pointwise | 4 / 1 | 1,187 | 0.113 | 1,283 | 8.84 | 10,489 | 0.0314 |
| RETECO train | Anchor pair | 10 / 2 | 3,659 | 0.308 | 1,487 | 3.25 | 11,887 | 0.0855 |
| RETECO train | Balanced pairs | 16 / 3 | 6,147 | 0.508 | 1,487 | 1.97 | 12,090 | 0.1412 |

At USD 1 per GPU-hour, the last column is numerically the illustrative dollar cost per thousand queries. The local API bill is zero. Electricity and hardware costs depend on the deployment and were outside these measurements. MMR reuses the pointwise model stage, with additional inexpensive lexical arithmetic. Pure BM25 makes zero model calls and uses zero GPU prompt tokens. CPU candidate retrieval plus excerpt extraction averages 0.0167 s/query for the full news corpus and 0.0172 s/query for the pooled Wikipedia corpus. Their one-time load and index preparation took 1.86 s and 4.87 s. RETECO candidate lookup and excerpt handling use a cache and took 0.00087 s/query. Those CPU measurements exclude disk/network first-time downloads and are separate from the model-stage table.

An independent replay reconstructs all rankings, metrics, the pairing invariance under additive document offsets and the actual per-query budget. The audit corrected floating-point ties to retain the pointwise order on two RETECO topics. The correction changes neither external result, uses no labels and keeps the original and corrected rank hashes in each artifact.

## Reproduction

Download the pinned data revisions from the links above and verify the three SHA-256 hashes. Name the files as shown in the data table. Rebuild the 450, 242 and 191 prior RETECO input archives from [the fifth-ranker experiment](FIFTH_RANKER_20261127.md#replay). Run the steps with new output paths.

```text
python scripts/eval_balanced_evidence_pairs.py prepare --external external-data --reteco-inputs inputs-450.json.gz inputs-242.json.gz inputs-191.json.gz --output fixed.json.gz
python scripts/eval_balanced_evidence_pairs.py infer --inputs fixed.json.gz --dataset multihop_news --model models/qwen3-reranker-0.6b --output news-ranks.json.gz
python scripts/eval_balanced_evidence_pairs.py evaluate --raw news-ranks.json.gz --inputs fixed.json.gz --external external-data --reteco data/track1_tempo --output news-result.json.gz
```

Repeat infer and evaluate using the dataset names `musique` and `reteco_train` and distinct output paths.
