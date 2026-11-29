# Head exchange decisions and temporal evidence selection

The RETECO experiment asks whether a model can predict the effect of exchanging two already ranked documents. The evidence experiment asks whether an explicit pointer to the period attached to an event improves year judgments. The first tests relevance ranking on archived candidate lists. The second tests a temporal mechanism on controlled cases drawn from an independent source. [Exchange protocol](PAIR_OUTCOME_PROTOCOL_20261129.md) · [Evidence selection protocol](TIMEQA_INTERVAL_SELECTION_PROTOCOL_20261129.md)

## RETECO training-side exchange experiment

Use the same maintained top ten and the same Mixedbread and text features in every learned arm. Compare rank one with ranks two through four and make at most one exchange. Fit on the original 450-query pool, excluding the evaluated domain for each held panel. The 242 and 191 queries were separate from fitting and had prior exposure in this project. Domain macro averages the 13 and eight observed domains, respectively. The study uses official train judgments. It leaves the 163-query History confirmation, the 519 official dev questions, and final test outside the experiment. [Inputs and previously measured costs](EVIDENCE_PREVIEW_ROUTING_20261129.md) · [Per-query predictions and scores](../results/analysis/factorized_head_outcomes_20261129.json.gz)

| Fixed arm | 242 queries | 191 queries |
| --- | ---: | ---: |
| Maintained starting rank | 0.27935 | 0.28212 |
| Pointwise relevance | 0.29940 | 0.28856 |
| **Direct harmful, neutral, useful exchange model** | **0.29644** | **0.30287** |
| Preference conditional on a difference | 0.30347 | 0.28874 |
| Factorized relevance difference and preference | 0.30347 | 0.29081 |

The direct model improves domain-macro nDCG@10 by **+0.01709** [0.00473, 0.03202] and **+0.02075** [0.00421, 0.03915] with paired within-domain resampling. It improves 17 and 21 queries and harms 12 and nine, making 71 and 63 exchanges. The minimum point estimates after omitting any one observed domain are +0.00591 and +0.01642. The first panel has a single IOTA topic with a +0.15130 effect. Without IOTA its paired interval is [−0.00748, 0.02208]. Query-weighted gains are +0.00640 and +0.01475. This is a candidate for a fresh RETECO evaluation, and the current official-dev result is still 0.40674. [Current official-dev experiment](TEMPORAL_CONFLICT_RERANKING_20261126.md)

The factorized arm gains +0.02413 [0.00916, 0.04149] and +0.00869 [−0.00383, 0.02221] over the maintained rank. Its differences against the direct arm are +0.00703 [−0.00313, 0.01800] and −0.01207 [−0.02784, 0.00086]. It misses the prespecified advancement gate. Brier scores decrease from 0.47649 to 0.46539 and from 0.43586 to 0.43355. A strictly positive probability of different relevance multiplies the signed preference. With the zero-gain gate this changes which positive exchange wins, while the sign of each candidate's gain and the decision to leave the list intact stay fixed. Both the preference-only and factorized policies make 67 and 59 exchanges, respectively, in the two panels, with identical rankings in the first panel. Better pair calibration alone yielded little change to the actual decisions under this gate.

## External ranking transfer

Fit the direct exchange model once on the same 450 RETECO topics, freeze it, and use the exact archived top tens of the mxbai and fine-tuned BGE paper system. There are 48 exposed topics from MultiHop-RAG news and 48 from MuSiQue-Ans. Both added stages use the same model, inputs, and candidate positions. The simple control adds standardized Mixedbread scores and the rank discount. External judgments are graded after the rankings are frozen, with no external fitting. The original paper system associated with the transferred ranks is the 0.3581 RETECO configuration. [Original frozen transfers, source collections, and costs](FROZEN_EXTERNAL_STACK_20261129.md) · [Transfer protocol](PAIR_TRANSFER_PROTOCOL_20261129.md) · [Per-query ranks and costs](../results/analysis/pair_external_transfer_20261129.json.gz)

| Arm | MultiHop-RAG nDCG@10 | MuSiQue-Ans nDCG@10 |
| --- | ---: | ---: |
| Frozen paper system | 0.77193 | 0.60089 |
| Direct score plus rank | 0.77258 | 0.60196 |
| RETECO-trained three-outcome exchange | 0.76897 | 0.57421 |

The learned comparator changes the scores by **−0.00296** [−0.02649, 0.02057] and **−0.02669** [−0.05387, −0.00088] against the frozen stack. The interval resamples queries within three equally weighted original strata. The learned comparator also trails the same-budget direct control by −0.00361 and −0.02775. The two-hop MuSiQue group accounts for the largest negative stratum effect, −0.08843. The transfer fails the advancement criterion on these samples.

## TimeQA evidence status

Use human-annotated relationship spans and time intervals from the authors' TimeQA release to construct cases with a supported year, a refuted year, or insufficient evidence. The supported and refuted examples have identical word multisets with the dates attached to different relations. The text is constructed from verified annotation fields using fixed templates. This is an evidence-status experiment with supplied periods. [Author data at pinned revision](https://github.com/wenhuchen/Time-Sensitive-QA/tree/38b05989070c1168b2bef3d5a2656afeeba763dc/dataset) · [Construction and first protocol](TIMEQA_PROOF_PROTOCOL_20261129.md)

On the first 78 pages and 234 cases, an explicit three-way verdict, aggregated over three option rotations, scores **78.21%** accuracy with **47.44%** of pages correct on all three versions. Dividing the task among three independent yes/no prompts yields **33.33%** accuracy. With the tested lower-case answer tokens, all 702 outputs favor yes, including both the inside and outside prompts. The probability rule then labels all cases insufficient. That difference is specific to the prompts and token scoring in this probe. [Judgment scores and logits](../results/analysis/timeqa_evidence_roles_20261129.json.gz)

The follow-up uses 47 disjoint source pages and 141 cases. It rotates the location of the relevant and unrelated intervals by family hash. All variants use the same Qwen2.5-1.5B-Instruct checkpoint and three input sequences per case. The locator returns one of the two printed intervals or selects no evidence. With a selected interval, an exact inclusive year check yields support or refutation. Giving the locator the query year is a fixed control on withholding it. [Interval choices, outcomes, and cost](../results/analysis/timeqa_interval_selection_20261129.json.gz)

| Policy | Three-way accuracy | All three right per page | Support recall | Refute recall | Insufficient recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| Direct verdict | 80.14% | 42.55% | 46.81% | 95.74% | 97.87% |
| Locate period, year hidden | 94.33% | 82.98% | 100% | 100% | 82.98% |
| **Locate period, year visible** | **99.29%** | **97.87%** | **100%** | **97.87%** | **100%** |

For the primary hidden-year contrast, accuracy gains **14.18 percentage points** [7.09, 20.57] over direct classification using a paired source-page bootstrap. The visible-year comparison gains **19.15 points** [14.18, 24.11] and is 4.96 points [1.42, 9.22] ahead of hidden-year extraction. All eight hidden-year mistakes are unsupported claims labeled as support. Under these templates, explicitly binding dates to the requested relation before checking the year greatly reduces verdict errors. The results also favor showing the full date question to the locator. Performance on naturally worded passages, implicit intervals, document selection and RETECO nDCG are separate research questions.

## Measured inference costs

All added model stages below run on the laptop RTX 4060 with local weights. A model input is one tokenized sequence. The GPU forward column counts batches of those sequences. Tokens count non-padding positions including special tokens. Seconds include stage tokenization and synchronization. The quoted peak is PyTorch allocated memory. The final column is GPU-hours per 1,000 inputs to that stage at the question or evidence-case level. At a reference price of USD 1 per GPU-hour the same numbers are the illustrative dollar estimates. External API charges are zero. Cold checkpoint loads, corpus indexing, and retrieval are outside these incremental timings. The archived baseline report also gives the base stack's separate costs. [Frozen paper base-stack measurements](FROZEN_EXTERNAL_STACK_20261129.md)

| Model stage, per query or case | Sequences / GPU forwards | Input tokens | Seconds | Peak MiB | Queries or cases/s | Tokens/s | GPU h/1k |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RETECO 242, ten Mixedbread scores | 10 / 2 | 3,364 | 0.373 | 1,271 | 2.68 | 9,030 | 0.10349 |
| RETECO 191, ten Mixedbread scores | 10 / 2 | 3,318 | 0.365 | 1,271 | 2.74 | 9,094 | 0.10135 |
| MultiHop-RAG, additional Mixedbread stage | 10 / 1 | 1,791 | 0.236 | 1,094 | 4.24 | 7,592 | 0.06553 |
| MuSiQue, additional Mixedbread stage | 10 / 1 | 1,320 | 0.108 | 1,070 | 9.27 | 12,235 | 0.02996 |
| First TimeQA panel, direct verdict | 3 / 1 | 522 | 0.118 | 2,991 | 8.47 | 4,424 | 0.03278 |
| First TimeQA panel, yes/no factorization | 3 / 1 | 441 | 0.113 | 2,986 | 8.82 | 3,889 | 0.03150 |
| New TimeQA panel, direct verdict | 3 / 1 | 529 | 0.118 | 2,993 | 8.47 | 4,484 | 0.03278 |
| New TimeQA panel, hidden year locator | 3 / 1 | 523 | 0.107 | 2,993 | 9.33 | 4,881 | 0.02977 |
| New TimeQA panel, visible year locator | 3 / 1 | 559 | 0.107 | 2,996 | 9.34 | 5,222 | 0.02975 |

The RETECO rows use prior exact-input open-loop profiling of all ten candidate reads. This round replays those stored scores with no additional model calls and takes 1.95 CPU seconds to fit and predict the compared arms for the 433 questions. External CPU processing averages 2.94 ms per news question and 2.65 ms per MuSiQue question for the recorded feature and decision pipeline, including matched controls. GPU cold loads are 14.96 s for Mixedbread and 22.18 s and 19.05 s in the two Qwen runs. GPU timing on each TimeQA panel measures one case at a time, with three label or instruction sequences in its batch.

## Reproduction

Recreate `native-preview.json.gz` using the prior `prepare-native` command, and create `transfer-top-ten.json.gz` using the published `prepare-transfer` command. The SHA-256 of the canonical JSON encoding of the 883 prepared native rows is `8568614f26bf994bb9c2f93492793312e5ecd0760e50a561c86af02aa0a545c0`. The TimeQA input is the author's `dataset/annotated_test.json` at the pinned revision, with SHA-256 `848226a51b31ca71f888e48ee799f48e7490161fad551822285257bb8cc884dc`. The local Qwen `model.safetensors` hashes to `dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee`. Preparation and scoring are separate steps with input and ranking fingerprints in the results. Use fresh output paths. [Native input history](EVIDENCE_PREVIEW_ROUTING_20261129.md) · [External bundle construction](FROZEN_EXTERNAL_STACK_20261129.md) · [TimeQA data](https://github.com/wenhuchen/Time-Sensitive-QA/tree/38b05989070c1168b2bef3d5a2656afeeba763dc/dataset)

```text
python scripts/eval_factorized_head_outcomes.py --prepared native-preview.json.gz --data data/track1_tempo --output native-exchange.json.gz
python scripts/replay_factorized_external_transfer.py score --native native-preview.json.gz --reteco data/track1_tempo --bundle transfer-top-ten.json.gz --paper results/analysis/frozen_external_stack_20261129.json.gz --model models/mxbai-rerank-large-v1-98f6558 --output transfer-ranks.json.gz
python scripts/replay_factorized_external_transfer.py evaluate --scores transfer-ranks.json.gz --external external-data --output transfer-exchange.json.gz
python scripts/eval_timeqa_evidence_roles.py prepare --source annotated_test.json --output first-prepared.json.gz
python scripts/eval_timeqa_evidence_roles.py score --prepared first-prepared.json.gz --model models/qwen --output first-logits.json.gz
python scripts/eval_timeqa_evidence_roles.py evaluate --scores first-logits.json.gz --output first-grades.json.gz
python scripts/eval_timeqa_interval_selection.py prepare --source annotated_test.json --previous first-prepared.json.gz --output next-prepared.json.gz
python scripts/eval_timeqa_interval_selection.py score --prepared next-prepared.json.gz --model models/qwen --output next-logits.json.gz
python scripts/eval_timeqa_interval_selection.py evaluate --scores next-logits.json.gz --output next-grades.json.gz
```

An independent recomputation from the raw relevance sets verifies all 433 native and 96 external query scores, each ranked permutation, and the score-based role decisions for 375 cases from 125 disjoint TimeQA source pages. The installed paper-claim traceability check also passes.
