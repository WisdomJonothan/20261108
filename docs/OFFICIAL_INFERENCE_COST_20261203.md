# Compute used by the maintained RETECO dev system

The published 0.40674 ranking on 519 released dev queries uses **432 logical LLM prompt evaluations and 243,569 nonpadding LLM input tokens per query** when the six-pair route uses its six selected comparisons. Each query also uses two dense encoders and two cross-encoder score streams. The historical experiments computed 18 pair candidates per query once and replayed the six chosen pairs from that cache. Counting the complete score banks as they ran gives **456 LLM prompt evaluations and 257,305 input tokens per query**. The runs use local weights and zero paid API calls. [Released policy and its comparisons](EVIDENCE_REASONER_20261125.md)

## Where the computation goes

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

## A cheaper execution with the same archived rankings

In the selected policy, the four-list vote contains a reasoned list and a verified list. A direct grade enters the verified list only when the quotation check fails. We replayed the decision after physically withholding the direct score for every verified document. The replay recomputes both evidence rankings, rank fusion and the final head swap. It reproduced the **ordered top ten on 519 of 519 queries**.

This schedule can omit **3,856 of 7,266 direct grades** and **2,134,819 input tokens**, averaging 7.43 prompts and 4,113 tokens saved per query. Logical deployment cost drops from **432 to 424.57** LLM prompt evaluations per query. LLM input falls **1.69%**, to **239,456 tokens per query**. The ranking check reuses archived logits. Measuring the revised GPU runtime requires a run with the smaller, differently padded batches. This is a compute result with identical archived predictions. [Replay implementation](../scripts/audit_official_llm_path.py)

## Reproduce the accounting

Use the original 14-document manifest, unredacted evidence shards, four interrupted-shard domain checkpoints, rounded completion log and original local 4B tokenizer. The experiment workspace retains their private source archive. Generated text and corpus content stay in the private workspace. The repository publishes source hashes and aggregate counts. The commands read inference records, official query text, and corpus documents. They compute no relevance scores from labels.

```bash
python scripts/audit_official_consensus_compute.py --work "$private_work" --data data/track1_tempo --output "$stage_json"
python scripts/audit_official_llm_path.py --work "$private_work" --data data/track1_tempo --stage "$stage_json" --output "$path_json"
```
