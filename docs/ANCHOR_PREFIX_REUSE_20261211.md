# Reuse prompt prefixes in the shared-reference judge

The maintained Qwen3-8B anchor stage scores 99 candidates in both passage orders, for 198 logical requests per question. In one order the question and the shared reference appear before the changing candidate. In the other, only the question and instructions are necessarily common. Prefix caching is a standard causal-transformer technique. Here the question is how much it changes the actual bidirectional ranking workload and the resulting document ranks. [Competition cost ledger](OFFICIAL_INFERENCE_COST_20261203.md) · [Transformers cache documentation](https://huggingface.co/docs/transformers/main/kv_cache)

Reconstruct all 519 anchor input sets from archived candidate IDs and score sources, official source texts, the original lexical window function and the non-thinking Qwen template. Do not load relevance judgments. Require the historical 198 prompts and exact archived token count per question. Find the longest common token prefix across both display orders together and across each order separately. Always retain at least one token to score the next-token choice. Count only tokens evaluated by the transformer. Report unpadded evaluations, and padded token slots under batch size 4 with original interleaving, with grouping and with cache reuse. Logical prompt lengths and the text shown to the judge stay identical. Quantify what applies to the anchor stage and what share of the whole system's input workload it represents.

For a measured hardware check, choose one question per domain by fixed hash from that reconstructed workload. Test uncached interleaving, uncached grouping and cached grouping with the same full input IDs and Qwen2.5-1.5B on the local RTX 4060 Laptop GPU. This model tests the execution schedule at smaller scale. Use right padding, explicit positions, the final nonpadding hidden state and the same three output token IDs under every schedule. Hold batch size at four, warm the model, rotate schedule order, and count prefill and suffix forwards separately. Check absolute logit and probability differences, identity-aligned anchor rankings and the blended top ten. Report resident elapsed time, throughput, peak memory, setup cost and hardware-hours. Cached attention still reads the prefix; the workload reduction is not a latency estimate. The official Qwen3-8B and complete pipeline require their own hardware and agreement measurement before adopting the schedule.

## Reconstructed competition workload

All 519 questions across the 13 domains reproduce the archived prompt count and unpadded input token count separately. Reconstructing, tokenizing and checking the 102,762 prompts took 159.67 seconds on the local machine, with zero model calls. The shared-prefix schedule would evaluate 22,725,364 fresh tokens, compared with 59,314,056 originally, a reduction of **61.69%** in this stage. The saved token evaluations equal approximately 29% of the full pipeline's documented logical LLM input count. The schedule preserves 198 logical decisions per query and the nonpadding content of every input.

| Batch size 4 schedule | Unpadded token evaluations | Padded token slots |
| --- | ---: | ---: |
| Original interleaving | 59,314,056 | 61,664,110 |
| Group by display order | 59,314,056 | 63,906,079 |
| Group and reuse each prefix | 22,725,364 | 27,317,387 |

Grouping alone raises padded slots by 3.64%. Cache reuse reduces them by 55.70% relative to the original. Six of the 519 questions have an input longer than 2,048 tokens. The largest has 62,010. The maximum per question in the 13 hash-selected queries ranges from 376 to 1,006. The original evaluation identified runs of dash characters in some passages and evaluated long-prompt fallbacks separately. The batch-four counts here use the same accounting rule for all questions. The small-model profile leaves long-tail timing and memory for later measurement. [519-query workload, exact source hashes and sample identities](../results/analysis/anchor_prefix_reuse_20261211_workload.json.gz) · [Earlier prompt-length audit](ANCHOR_PROMPT_LENGTH_20261125.md) · [Reconstruction and benchmark script](../scripts/study_anchor_prefix_reuse.py)

## Measured runtime and rank agreement

All three schedules scored the same 2,574 full prompts using a resident Qwen2.5-1.5B checkpoint, BF16 and SDPA on the RTX 4060 Laptop GPU. Each schedule ran once per question. Grouping alone slowed every question. Adding the cache made all 13 faster than original interleaving, reducing mean resident scoring time by **40.32%**, from 14.049 to 8.384 seconds. Model loading took 20.407 seconds separately. There were zero paid API calls and zero generated tokens. [Benchmarked logits and raw clocks](../results/analysis/anchor_prefix_reuse_20261211_benchmark.json.gz) · [Verified summaries](../results/analysis/anchor_prefix_reuse_20261211_summary.json)

| Measured small-model anchor stage | Interleaved | Grouped | Grouped + cache |
| --- | ---: | ---: | ---: |
| Logical prompts / query | 198 | 198 | 198 |
| Fresh prefix + scoring forwards / query | 0 + 50 | 0 + 50 | 2 + 50 |
| Logical input tokens / query | 85,399 | 85,399 | 85,399 |
| Fresh token evaluations / query | 85,399 | 85,399 | 38,978 |
| Padded token slots / query | 89,376 | 92,955 | 46,533 |
| Mean resident scoring seconds / query | 14.049 | 14.582 | 8.384 |
| Questions / GPU-second | .0712 | .0686 | .1193 |
| GPU-hours / 1,000 questions | 3.902 | 4.051 | 2.329 |
| Peak allocated / reserved MiB | 3,223 / 3,756 | 3,223 / 3,728 | 3,291 / 3,908 |

At a device-hour price of *p*, the equivalent resident stage cost per thousand questions is 3.902 × *p* for interleaving and 2.329 × *p* for caching. The sample workload is lighter than the full 519-query cohort. Production memory and wall-clock estimates need observations on the actual 8B checkpoint and its full input lengths.

Grouping without a cache changed at least one logit on 934 of 2,574 prompts while preserving every prompt's top choice. Grouping with a cache changed at least one logit on 2,500 prompts and changed one top choice. The ranges of shifted scores still changed the blended ranking. Against original interleaving, the grouped version retained all ten members on 10 of 13 questions and all positions on 4. The cached version retained all ten members on 6 of 13 and all positions on 2. It exchanged one document on each of the other seven questions. Maximum absolute three-class probability drift was .08505. The cached schedule materially reduces this model's runtime and increases peak reserved memory by 152 MiB. Exact rank retention failed even when grouping alone preserved every discrete pairwise decision. The maintained ranking continues to use its archived execution schedule. [Per-query comparisons and resource accounting](../results/analysis/anchor_prefix_reuse_20261211_summary.json)

```bash
python scripts/study_anchor_prefix_reuse.py prepare --root "$reteco_root"
python scripts/study_anchor_prefix_reuse.py benchmark --root "$reteco_root"
python scripts/study_anchor_prefix_reuse.py summarize --root "$reteco_root"
python scripts/study_anchor_prefix_reuse.py verify-cache-math
```

Preparation expects the original stage's per-query timing ledger and tokenizer snapshot, along with the full dense and frozen base TREC runs. Token sequences are local files. The repository contains per-query counts and hashes, the three schedule logits and the aggregate rank comparisons. The float64 CPU check uses a two-layer Qwen2 with fixed random weights and mixed-length synthetic inputs, including partial batches and reused prefixes. Both regrouping and caching agree with original interleaving within 3.47e-17. This checks the position and masking construction in a high-precision control.
