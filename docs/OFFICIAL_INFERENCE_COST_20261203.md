# Compute used by the maintained RETECO dev system

The published 0.40674 ranking on 519 released dev queries uses **432 logical LLM prompt evaluations and 243,569 nonpadding LLM input tokens per query** when the six-pair route uses its six selected comparisons. Each query also uses two dense encoders and two cross-encoder score streams. The historical experiments computed 18 pair candidates per query once and replayed the six chosen pairs from that cache. Counting the complete score banks as they ran gives **456 LLM prompt evaluations and 257,305 input tokens per query**. The runs use local weights and zero paid API calls. [Released policy and its comparisons](EVIDENCE_REASONER_20261125.md)

## Where the computation goes

Cost averages divide total work by the 519 questions. Ranking scores average the query scores within each domain, then weight the 13 domains equally.

| LLM stage, all 519 queries | Logical prompts per query | Total input tokens | Original allocated device-seconds | Recorded peak MiB on a single device |
| --- | ---: | ---: | ---: | ---: |
| Two display orders, six selected actions | 12 | 3,558,256 | Six selected from the timed 18-action cache | See next row |
| Full historical 18-action cache, including the six above | 36 | 10,687,270 | 3,805.41 | 9,438 |
| Qwen3-8B, 99 documents against a shared reference in two orders | 198 | 59,314,056 | 16,087.57 | 21,965 |
| Qwen3-Reranker-4B, 30 documents, single excerpt | 30 | 7,404,574 | 1,364.51 | 10,996 |
| Qwen3-Reranker-4B, the same 30, two excerpts | 30 | 8,586,155 | 1,802.20 | 11,499 |
| Qwen3-Reranker-8B, 60 documents | 60 | 17,119,044 | ≥6,753.44 | 17,515 on measured single-device shards |
| Yuanbao-Reranker-0.6B, the same 60 | 60 | 17,119,044 | 1,328.02 | 3,745 |
| Qwen3-4B-Instruct, direct grade, evidence generation, grade with evidence | 42 | 13,311,357 | 5,777.01 | 12,936 |

The 198-prompt stage supplies the near outsiders by ranking all 100 candidates. It accounts for 46.9% of deployed LLM input tokens. The earlier 54.43-prompt estimate describes the protected 34-document system. The maintained system also consumes the full-pool scores to construct its later candidate lists. [Candidate construction](../scripts/build_rerank_headroom_study.py) · [Expansion to 60](../scripts/extend_evidence_adapter_pools.py)

The full historical LLM score banks consumed at least **71.13 device-seconds per query**, equivalent to at most **0.0141 queries per allocated GPU-second** or at least **19.76 GPU-hours per 1,000 queries**. The largest recorded single-device allocation was **21.45 GiB**. At a device price of *p* per hour, the measured LLM work alone would cost at least **19.76 × p** per 1,000 queries. The project used its own hardware. These are sums across concurrent shards and heterogeneous batches. Original clocks exclude some startup and failed work. Online single-query latency for the entire multi-model chain needs a dedicated run. [Full LLM accounting and archive hashes](../results/analysis/official_llm_path_cost_20261203.json)

Four historical 4B shards performed 929 batched calls to each of direct scoring, generation, and scoring after generation. Generation itself takes multiple decoder steps. The 7,266 generated replies have 463,646 tokens when the decoded text is retokenized. Original token IDs including stop markers were not saved. Prompt accounting reconstructs the input actually passed on **each** of the three branches, including the decoded reply in the final grade prompt. All raw ratings and verification flags match the released score archive. [Stage clocks and per-domain tokens](../results/analysis/official_consensus_compute_20261203.json)

## Variation across questions

The [question-level ledger](../results/analysis/official_llm_path_cost_20261203.json) reports each of the 519 query IDs, prompt counts, nonpadding tokens by stage and the measured anchor-stage batch count and time. With 432 LLM prompts on every question, the workload ranges from **122,310 to 1,118,040 input tokens**. The median is **218,966**, and the 95th percentile is **403,608**. The corresponding anchor-stage timing distribution has a median of **27.77 s**, a 95th percentile of **51.18 s**, and a maximum of **146.95 s**. Other archived LLM stages timed groups of questions, so the ledger retains their original shard-level clocks.

The public 8B and original 4B rerankers have matching tokenizer files at the recorded revisions. Yuanbao supplies a different tokenizer configuration. Independent tokenization with its pinned files reproduces the same per-query token counts on the shared 60-document prompts, including all 31,140 pairs in the recorded aggregate. The sum across all 519 questions matches each stage's archival tally. [Qwen3-Reranker-8B files](https://huggingface.co/Qwen/Qwen3-Reranker-8B/tree/77d193c791ed757ca307ee72715aa132723da912) · [Yuanbao checkpoint files](https://huggingface.co/Yuanbao-Search/Yuanbao-Reranker-0.6B/tree/0101299a7937a016848d8d55b092f6e31cfa312d)

## Query encoders and cross-encoders

We reconstructed every online encoder input from the official dev query and corpus text, the archived top-100 lists and the original tokenizers. The two query encoders processed 519 questions each in 37 batch forwards each. Both cross-encoders processed 51,900 query–document pairs each. All 13 title-CE window counts match the original execution logs.

| Source | Forward calls across 519 questions | Nonpadding input tokens | Historical time | Peak allocation |
| --- | ---: | ---: | --- | --- |
| mxbai dense query encoder | 37 | 152,258 | Query encoding timer unavailable | 1,433 MiB in the retrieval job |
| BGE dense query encoder | 37 | 152,258 | 6.69 s query encoding | 827 MiB in the retrieval job |
| Fine-tuned title CE, batch 32 | 7,769 | 59,775,373 | 6,326.90 s across 13 domain jobs | 1,308 MiB |
| Full-question CE feature for action selection, batch 4 | 60,339 | 99,882,736 | 2,526.43 s between archived run-file writes | Full-CE peak unrecorded |

Both CEs read **240,554 document windows**. Actual batching gives **131.23 CE forward calls per question** across the two streams. The full-question CE rereads the longer query for each window, which adds **40,107,363** model input tokens over the title CE on identical candidate windows. Together, the online encoders and released LLM rules consume **286,375,111 input tokens**, or **551,782 per query**. This is a sum across different tokenizers, appropriate for workload accounting. The LLM prompt subtotal is **243,569 per query**. [Source counts, original run hashes and clocks](../results/analysis/official_source_encoder_cost_20261203.json)

For resource planning, summing the archived LLM device times, title-CE clocks, full-CE interval and measured BGE query encoding gives approximately **88.20 device-seconds per query**, or **24.50 device-hours per 1,000 queries** under the historical full-cache schedule. The full-CE interval includes model transition, corpus reads and writing. These clocks span different machines and batch sizes. Dense search timers end at host dispatch, before copying CUDA results back, so they do not measure completed search latency. One-time corpus indexing, failed runs and request-level service latency have separate accounting boundaries. At a uniform device rate *p* per hour, **24.50 × p** is the corresponding historical allocation estimate.

## A cheaper execution with the same archived rankings

In the selected policy, the four-list vote contains a reasoned list and a verified list. A direct grade enters the verified list only when the quotation check fails. We replayed the decision after physically withholding the direct score for every verified document. The replay recomputes both evidence rankings, rank fusion and the final head swap. It reproduced the **ordered top ten on 519 of 519 queries**.

This schedule can omit **3,856 of 7,266 direct grades** and **2,134,819 input tokens**, averaging 7.43 prompts and 4,113 tokens saved per query. Logical deployment cost drops from **432 to 424.57** LLM prompt evaluations per query. LLM input falls **1.69%**, to **239,456 tokens per query**. The ranking check reuses archived logits. Measuring the revised GPU runtime requires a run with the smaller, differently padded batches. This is a compute result with identical archived predictions. [Replay implementation](../scripts/audit_official_llm_path.py)

## Paired hardware test for the two 4B evidence views

The two reference views use the same instruction and checkpoint. The dispersed view appends a passage only when it covers a previously missing query term. For the same candidate, reuse the single-excerpt logit when both views yield identical unpadded model input IDs, otherwise evaluate both. A separate replay on 519 archived queries measures tokens and exact downstream equality, including any numerical variation in historically separate batches.

For a live timing comparison, select the first query in each of the 13 domains by SHA-256 of `reference-view-clock-v1|domain|qid`. Use all 30 reference candidates in original order for each selected query. Compare the two full views with identical-token reuse on a single RTX 3090, BF16, left padding and at most eight documents per forward call. Keep the model resident, warm up on an input from the selected sample and use both orders of the two schedules for each query. Report mean time per query, throughput, GPU-hours per 1,000, device memory, actual calls, unpadded and padded tokens and score drift. These 13 queries measure the reference stage. Use the frozen reference and consensus head to check live rank agreement where downstream observations exist. Query labels play no role in sampling, scoring or comparison.

Across 519 archived queries, 7,436 of the 15,570 second-view prompts had identical input tokens to the first view for that document. Reuse would save 14.33 logical evaluations and 6,114 prompt tokens per question, or 23.9% of this stage's prompts and 19.8% of its input tokens. Of these 7,436 matches, 5,049 had different archived logits. The largest absolute difference was 0.4375. Historical batches and execution conditions differed. PyTorch describes how batched computations can produce different floating-point results for mathematically identical inputs. [PyTorch numerical accuracy](https://docs.pytorch.org/docs/stable/notes/numerical_accuracy.html)

Replacing those second-view logits by their first-view counterparts preserved the exact ordered ten-document intermediate reference on 384/519 questions. For 494 questions all the required follow-up grades existed in the archive. Replaying them preserved the final ten positions on 430 and changed at least one position on 64. The remaining 25 require new evidence grading for a changed candidate set. The released competition system continues using the original two scored views. The audit reproduced both historical input token totals exactly, and measured 107 seconds of CPU-side replay with zero new model calls. [Reproduction code](../scripts/audit_reference_view_reuse.py) · [Query-level counts and decisions](../results/analysis/reference_view_reuse_20261203.json.gz)

The live RTX 3090 experiment completed all 52 timed runs. Both repeats of each individual schedule produced exactly the same logits. Changing schedules changed 219 of 780 scores across the two views, with a maximum difference of 0.25. The ordered intermediate reference matched on 9 of 13 questions. Final ten-document orders matched on 10 of the 12 questions for which both schedules' downstream grades were available. This directly isolates a deployment sensitivity under one checkpoint and device. Aggregate effectiveness awaits a separately evaluated policy. [Raw clock traces, weights and per-query comparison](../results/analysis/reference_view_clock_20261203.json.gz)

| Resident 4B reference stage | Full paired views | Reuse on exact token match |
| --- | ---: | ---: |
| Logical prompts / query | 60.00 | 44.46 |
| Batched model forwards / query | 8.00 | 6.31 |
| Actual / padded input tokens per query | 26,684 / 32,259 | 20,793 / 23,565 |
| Average query seconds | 6.546 | 4.794 |
| Median / 95th percentile seconds | 5.769 / 9.971 | 4.138 / 8.206 |
| Queries per GPU-second | 0.153 | 0.209 |
| GPU-hours per 1,000 queries | 1.818 | 1.332 |
| Peak allocated / reserved MiB | 8,399 / 12,664 | 8,399 / 12,664 |

Every sampled domain's question was faster under reuse. The mean decrease was 26.8% for this stage. Model loading took 27.41 seconds separately. At a price of *p* per GPU-hour, the measured resident stage costs 1.818 × *p* or 1.332 × *p* per thousand questions, respectively. Both schedules used local weights with zero API requests. The paired timings came from a shared server, with both execution orders represented for each question. [Hardware benchmark](../scripts/benchmark_reference_view_reuse.py) · [Ranking replay](../scripts/compare_reference_view_clocks.py)

## Shared-reference prefix reuse

The measured 8B anchor input reconstruction reproduces all 519 archived prompt workloads. Ordered prefix reuse projects a 61.69% reduction in this stage's fresh token evaluations. It retains all 198 logical prompts per question. In a separate 13-domain Qwen2.5-1.5B device profile, the resident stage took 14.049 seconds per question before caching and 8.384 with caching, while the exact blended top-ten order matched on 2 of 13 questions. This provides measured schedule costs at small scale. The maintained official result and its archived hardware costs are described above. [Workload, measured schedule costs and ranking agreement](ANCHOR_PREFIX_REUSE_20261211.md)

## Reproduce the accounting

Use the original 14-document manifest, unredacted evidence shards, four interrupted-shard domain checkpoints, rounded completion log and original local 4B tokenizer. The experiment workspace retains their private source archive, the original per-question anchor cost records, the pointwise-tokenizer directories, and hashed server output timestamps. Generated text and corpus content stay in the private workspace. The repository publishes source hashes and aggregate counts. The commands read inference records, official query text, and corpus documents. They compute no relevance scores from labels.

```bash
python scripts/audit_official_encoder_cost.py --base "$reteco_root" --work "$private_work" --output "$encoder_json"
python scripts/audit_official_consensus_compute.py --work "$private_work" --data data/track1_tempo --output "$stage_json"
python scripts/audit_official_llm_path.py --work "$private_work" --data data/track1_tempo --stage "$stage_json" --output "$path_json"
```
