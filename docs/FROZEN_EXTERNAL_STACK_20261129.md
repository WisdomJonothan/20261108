# Transfer the frozen paper system to independent evidence collections

The protected paper configuration archived at 0.3581 on RETECO uses mxbai-embed-large-v1 with mean pooling and the canonical query prefix, the exact RETECO-tuned BGE checkpoint, document windows of 250 tokens and stride 192 with max pooling, and z-normalized 1:1 addition on dense top 100. The later 0.40674 official-dev system adds wide 8B scores, 4B explanation and verification, and four-list consensus. Track which configuration is executed. [Frozen paper system](REPRODUCE.md) · [Later consensus](EVIDENCE_REASONER_20261125.md)

## Protocol

Take the next sixteen hash-sorted queries in each published news type and Wikipedia hop group after the 96 already sampled in each group. This yields disjoint 48-question samples per collection. Use the same full news corpus and same shared 21,100 Wikipedia paragraphs with the exact published labels. Perform no supervised training or adjustment on external data. Freeze the canonical generator, reranking and fusion settings. The external query's entire released string is used for the title-mode input because these releases provide no RETECO-style title and body fields. Score CPU BM25, canonical dense, original BGE and RETECO-tuned BGE on the same dense top 100, and the two corresponding fixed 1:1 fusions. Freeze rank IDs before reading the external qrels. Profile actual sequence inputs, attention-mask tokens, GPU batches, time and peak allocation while using the canonical entry points. This trial evaluates the frozen paper configuration. Its external scores are separate from RETECO and the later official-dev consensus.

The local fine-tuned checkpoint and the server copy have the same model SHA-256, `0227ff42dca10494dde631590b8a45fc659f1fa92e54a4aa25e87acacd24e682`. This prevents a freshly trained or substitute checkpoint from appearing as a transfer of the paper model.

## Frozen system versus external baselines

| Scoring arm | MultiHop-RAG nDCG@10 | MuSiQue-Ans nDCG@10 |
| --- | ---: | ---: |
| BM25 | 0.80152 | 0.48347 |
| Frozen dense | 0.64904 | 0.48160 |
| RETECO-tuned CE | 0.79255 | 0.58272 |
| **Frozen paper system, tuned CE plus dense** | **0.77193** | **0.60089** |
| Zero-shot CE | 0.83804 | 0.63997 |
| Zero-shot CE plus dense | 0.80373 | 0.62461 |

On these 48-question samples, the paper system gains +0.12289 [0.07636, 0.17884] on news and +0.11930 [0.08011, 0.16098] on Wikipedia against its dense stage. BM25 is ahead by 0.02959 on news [paper minus BM25, −0.08619, +0.02236]. The paper system beats BM25 on MuSiQue by +0.11742 [+0.04146, +0.19527]. The most informative comparison uses the same dense scores, candidates, BGE architecture, and windowing. Substituting the RETECO checkpoint for original BGE in the fusion changes nDCG by **−0.03180** [−0.05591, −0.00867] and **−0.02372** [−0.04810, −0.00242], respectively. All six external strata show that same direction. Intervals resample queries within public strata and average the three stratum means. They describe uncertainty on these samples.

The RETECO fine-tuning gain thus has a measured transfer cost under a fixed 1:1 fusion. Mean evidence recall in the shared dense top 100 is 0.98958 for news and 0.82292 for Wikipedia, so the tuned versus zero-shot comparison isolates choices inside the retrieved pool. The temporal-news group has 16 questions. The tuned fusion scores 0.73742, zero-shot fusion scores 0.77445, and BM25 scores 0.83986 there. The full per-stratum breakdown, evidence recall, ranking IDs and token measurements are archived. [Frozen system ranks and telemetry](../results/analysis/frozen_external_stack_20261129.json.gz)

## Inference costs

RTX 3090 at batch size 32 for CE and 16 for dense query encoding. A sequence is a single model input; several sequences can be scored in one GPU forward. Tokens count the attention mask, including model special tokens, and aggregate query tokens repeated across windows. Both CE checkpoints read exactly the same number of sequences and tokens.

| Collection and scored stage | Sequences/query | GPU forwards/query | Input tokens/query | Time/query (s) | Peak allocated MiB | Queries/s | Tokens/s | GPU h/1k |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| News dense query encoder | 1 | 0.0625 | 68.4 | 0.00427 | 689 | 234.0 | 16,006 | 0.00119 |
| News tuned BGE window scoring | 1363.15 | 43.10 | 424,618 | 6.10690 | 1,351 | 0.164 | 69,531 | 1.69636 |
| News original BGE window scoring | 1363.15 | 43.10 | 424,618 | 6.06790 | 1,351 | 0.165 | 69,978 | 1.68553 |
| Wikipedia dense query encoder | 1 | 0.0625 | 33.3 | 0.00149 | 669 | 671.9 | 22,396 | 0.00041 |
| Wikipedia tuned BGE window scoring | 107.25 | 4.00 | 17,676 | 0.41820 | 1,304 | 2.391 | 42,266 | 0.11617 |
| Wikipedia original BGE window scoring | 107.25 | 4.00 | 17,676 | 0.40350 | 1,304 | 2.478 | 43,806 | 0.11208 |

The frozen paper stack averages 1,364.15 and 108.25 online model inputs per question, split between one query encoding and reranker windows. The timed model stages sum to **1.698 and 0.117 GPU-hours per 1,000 queries**. At an illustrative USD 1 per GPU-hour this is about USD 1.70 and USD 0.12, with USD 0 in external API charges. The inference timers cover batched encoding and the CE tokenization, forwards, and pooling loop. One-time corpus encoding takes 7.11 s and 85.37 s. Average CE driver time including startup, corpus reading, building windows and writing the per-stage output is 6.907 s and 0.556 s with the tuned checkpoint. These timings report stage throughput on the measured GPU, rather than request-serving latency. They exclude electricity, dense neighbor lookup and CPU fusion.

## Does the equal-input method help this system?

On the same 96 transferred queries, take the exact tuned-fusion top ten and preserve its original rank one. Freeze the [independent-ranking and pairing arms](REFERENCE_OR_DEPTH_20261129.md) at their previous settings before evaluating these predictions. All arms read the same excerpts where they access the same document. The two ten-input arms differ in applying six additional same-anchor pair scores in both orders or reading ranks five through ten individually. The single-swap variant of the latter changes only which document enters rank two after the first four have been scored. No variant changes which documents belong to the top ten.

| Add-on | News nDCG@10 | News evidence recall@2 | Wikipedia nDCG@10 | Wikipedia evidence recall@2 |
| --- | ---: | ---: | ---: | ---: |
| Frozen paper system | 0.77193 | 0.53993 | 0.60089 | 0.40278 |
| Independent scores on the first four | 0.78068 | 0.58160 | 0.60761 | 0.41493 |
| Direct anchor pair | 0.78174 | 0.58681 | 0.60783 | 0.41667 |
| Fixed background contrast | 0.76870 | 0.52778 | 0.58845 | 0.32639 |
| Read ten, swap into rank two | 0.77887 | 0.57813 | 0.60944 | 0.42535 |
| Read ten, reorder positions two through ten | 0.77308 | 0.57813 | 0.60777 | 0.42535 |

The equal-budget depth advantage on the BM25 Wikipedia start shrinks to **−0.00006** [−0.00942, +0.00978] on the frozen paper start. On news it changes **−0.00866** [−0.02428, +0.00768]. Against the unmodified stack, the same ten-document reorder gives +0.00115 [−0.02130, +0.02431] and +0.00688 [−0.00625, +0.02068]. The fixed reference again trails the ordinary pair score on both datasets, most clearly on MuSiQue (−0.01938 [−0.02863, −0.01049]). The existing first-four gap also gives weaker rankings than quota-matched random depth on news (−0.00808 [−0.01583, −0.00118]). The BM25 and fused starts use different topic blocks, so their comparison motivates a candidate-availability hypothesis. It does not estimate a causal interaction between start and reranker.

The useful question for the next study is whether an unseen candidate can supply evidence missing from the current head. The margin between the two best already-scored candidates only measures local order uncertainty. An experiment can hold topics and candidate pools fixed, alter head coverage by moving one relevant candidate below the head in a labeled diagnostic, and test whether a deployable policy reacts to that lost evidence using a cheap preview of the unseen candidates. Validate any policy across RETECO training folds before a single frozen official-dev comparison. The full result here favors keeping the competition ranking fixed for this add-on.

Incremental timing on the laptop RTX 4060 is shown below. This is the extra model stage measured separately from the RTX 3090 base system. Exact inputs, rank IDs and all routed costs are archived. [News rankings and costs](../results/analysis/frozen_depth_addon_multihop_news_20261129.json.gz) · [Wikipedia rankings and costs](../results/analysis/frozen_depth_addon_musique_20261129.json.gz)

| Collection and add-on | Inputs/query | Forwards/query | Input tokens/query | Time/query (s) | Peak allocated MiB | Queries/s | Tokens/s | GPU h/1k |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| News, first four | 4 | 1 | 1,042 | 0.119 | 1,268 | 8.41 | 8,765 | 0.0330 |
| News, direct anchor | 10 | 2 | 3,391 | 0.316 | 1,456 | 3.17 | 10,742 | 0.0877 |
| News, read ten | 10 | 2 | 2,604 | 0.243 | 1,327 | 4.11 | 10,713 | 0.0675 |
| Wikipedia, first four | 4 | 1 | 843 | 0.112 | 1,230 | 8.96 | 7,557 | 0.0310 |
| Wikipedia, direct anchor | 10 | 2 | 2,788 | 0.262 | 1,383 | 3.82 | 10,647 | 0.0727 |
| Wikipedia, read ten | 10 | 2 | 2,132 | 0.219 | 1,266 | 4.57 | 9,751 | 0.0607 |

At USD 1 per GPU-hour, the last column is also the illustrative incremental USD cost per 1,000 questions. External API charges are zero. Read-ten consumes fewer tokens and less GPU time than anchored pairing even though both score ten inputs.

## Reproduction

Use the isolated corpus folder produced by the first command as the working directory for the middle two commands, and place the released runner under `ops/` and its Python dependencies under `scripts/` there. The two model directories must resolve to the checkpoints recorded above. Use a new directory for each run so profiling covers the full one-time corpus build.

```bash
python scripts/eval_frozen_external_stack.py prepare --external external-data --output transfer-work
bash ops/run_frozen_external_stack.sh multihop_news python /models/mxbai /models/reteco-bge/best /models/bge-v2-m3
bash ops/run_frozen_external_stack.sh musique python /models/mxbai /models/reteco-bge/best /models/bge-v2-m3
python scripts/eval_frozen_external_stack.py evaluate --runs transfer-work --external external-data --output transfer-scores.json.gz
python scripts/eval_reference_or_depth.py prepare-transfer --external external-data --runs transfer-work --output transfer-top-ten.json.gz
python scripts/eval_reference_or_depth.py infer --inputs transfer-top-ten.json.gz --dataset multihop_news --model /models/qwen3-reranker-0.6b --output transfer-news-ranks.json.gz
python scripts/eval_reference_or_depth.py evaluate --raw transfer-news-ranks.json.gz --inputs transfer-top-ten.json.gz --external external-data --reteco data/track1_tempo --output transfer-news-add-on.json.gz
```
