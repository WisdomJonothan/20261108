# RETECO-trained retrieval components on BRIGHT

All 1,384 questions from twelve short-document collections passed through the full retrieval and reranking pipeline. Commit `886f7f6` froze every prediction before this evaluation opened relevance judgments. The experiment transferred four fixed combinations to a reasoning-retrieval benchmark. The maintained RETECO official dev score is 0.40674178.

## What transferred

With frozen query encoding and identical top-100 candidates, native BGE tuning raised collection-macro nDCG@10 from **0.15212 to 0.16732**. Eleven collections improved. LeetCode fell by 0.00575. Dropping any one collection left a gain between 0.01282 and 0.01710. The checkpoint changed, while the document windows, scoring budget, normalization and fusion weight stayed fixed.

The RETECO-trained query adapter changed both the candidates and their scores. Macro Recall@100 fell from 0.39839 to 0.38687. With tuned BGE, the final nDCG moved from 0.16732 to 0.16211. The six-contrast interval for this query effect crosses zero. The experiment supports transferring the reranker across these collections. It gives a reason to evaluate a learned retriever and reranker independently whenever the corpus changes.

| Query encoder | Dense only | Zero-shot CE only | Zero-shot fusion | Tuned CE only | Tuned fusion |
| --- | ---: | ---: | ---: | ---: | ---: |
| frozen | 0.13751 | 0.12838 | 0.15212 | 0.15350 | 0.16732 |
| adapted | 0.13250 | 0.12659 | 0.15123 | 0.14902 | 0.16211 |

## Six registered contrasts

Intervals use 10,000 resamples. The simultaneous interval covers the six prespecified contrasts jointly under query resampling within each fixed collection. The final column resamples connected components of queries sharing a gold document. The full release has 1,035 components, largest 112. Component draws condition on presence of all twelve collections.

| Contrast | Delta | Paired 95% | Simultaneous 95% | Shared-support sensitivity |
| --- | ---: | ---: | ---: | ---: |
| query adaptation with zero ce | -0.00089 | [-0.00549, +0.00381] | [-0.00693, +0.00515] | [-0.00559, +0.00392] |
| query adaptation with tuned ce | -0.00521 | [-0.00983, -0.00044] | [-0.01130, +0.00089] | [-0.00989, -0.00041] |
| ce tuning with frozen queries | +0.01520 | [+0.01112, +0.01945] | [+0.00975, +0.02065] | [+0.01104, +0.01950] |
| ce tuning with adapted queries | +0.01088 | [+0.00679, +0.01514] | [+0.00536, +0.01640] | [+0.00663, +0.01521] |
| full core change | +0.00999 | [+0.00442, +0.01581] | [+0.00251, +0.01748] | [+0.00419, +0.01591] |
| interaction | -0.00432 | [-0.00809, -0.00053] | [-0.00920, +0.00057] | [-0.00819, -0.00062] |

## Collection results

Column pairs use zero-shot and tuned BGE, respectively. Recall uses all gold documents per question. Each collection receives equal weight in the headline.

| Collection | Frozen query + zero | Frozen + tuned | Adapted + zero | Adapted + tuned | Recall@100 frozen / adapted |
| --- | ---: | ---: | ---: | ---: | ---: |
| biology | 0.15780 | 0.19922 | 0.17567 | 0.20816 | 0.50221 / 0.54364 |
| earth_science | 0.32715 | 0.34620 | 0.32486 | 0.33204 | 0.53850 / 0.55833 |
| economics | 0.15222 | 0.17014 | 0.13980 | 0.14233 | 0.50893 / 0.46324 |
| psychology | 0.19329 | 0.22386 | 0.19187 | 0.24008 | 0.54186 / 0.51974 |
| robotics | 0.13513 | 0.14471 | 0.13740 | 0.14310 | 0.33056 / 0.32455 |
| stackoverflow | 0.15158 | 0.17156 | 0.15460 | 0.16166 | 0.49832 / 0.51112 |
| sustainable_living | 0.15761 | 0.18037 | 0.15061 | 0.16919 | 0.51046 / 0.49113 |
| pony | 0.03559 | 0.04683 | 0.02755 | 0.03947 | 0.14869 / 0.14893 |
| leetcode | 0.27835 | 0.27260 | 0.26430 | 0.26561 | 0.49859 / 0.46573 |
| aops | 0.05166 | 0.05837 | 0.04314 | 0.03908 | 0.20045 / 0.16785 |
| theoremqa_questions | 0.13686 | 0.13764 | 0.14881 | 0.14831 | 0.27625 / 0.26398 |
| theoremqa_theorems | 0.04820 | 0.05635 | 0.05615 | 0.05635 | 0.22588 / 0.18421 |

Removing three exact RETECO query overlaps gives a tuned-CE gain of +0.01525 with frozen retrieval. Removing all seven exact or high-containment lexical overlaps gives +0.01531 on 1,377 questions. All overlaps identified by these two controls are in economics. Earlier project work had accessed labels for archived ranking replays on seven collections. This experiment measures transfer under a fixed recipe. BRIGHT has its own metric table and task scope.

## Measured cost

Production counts below use all 1,384 questions. Timings use a separate predetermined 24-question sample on a GeForce RTX 4060 Laptop GPU. The timed path adds query encoding, CPU exact search, preparation and CE inference with resident models. The search uses stored production query vectors and the CE uses stored production candidates. Index page-in and cold loading are itemized separately. Throughput is the reciprocal of mean stage-sum latency. The time estimates include stage ordering and warm-up effects.

| Configuration | Input sequences / question | Forward batches / question | Input tokens / question | Mean / P95 seconds | Queries/s | Peak allocated MiB | GPU-stage hours / 1k |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| frozen/zero | 192.47 | 7.51 | 67435 | 3.101 / 5.710 | 0.323 | 2091.1 | 0.772 |
| frozen/tuned | 192.47 | 7.51 | 67435 | 3.113 / 5.744 | 0.321 | 2091.1 | 0.773 |
| adapted/zero | 181.30 | 7.14 | 62472 | 2.773 / 5.452 | 0.361 | 2091.1 | 0.688 |
| adapted/tuned | 181.30 | 7.14 | 62472 | 2.826 / 5.531 | 0.354 | 2091.1 | 0.699 |

Every query produces one query embedding and scores exactly 100 documents. Long documents contribute several model-input windows. Text tokens are encoder/CE inputs. Generative prompt requests, generated tokens, API requests and API charges are zero. For frozen/tuned, 1,000 questions correspond to 0.773 measured GPU-stage hours or 0.865 hours of single-stream resident stage time. At a supplied hourly tariff R the corresponding estimates are 0.773R and 0.865R respectively. Actual billing depends on reserved duration and tariff.

One-time indexing encoded 1,145,164 documents in 5.072 logged GPU-stage hours for 1,333,166 logical document rows. A byte-identical corpus served two collections. Actual shared CE scoring across the four research cells used 668,698 windows and 1.354 GPU-stage hours on a GeForce RTX 3090. The cost packet records hardware-specific totals, migration lineage and work outside committed counters.

## Reproduction

The grading command is `python scripts/evaluate_bright_full_pipeline.py --output results/analysis/bright_full_pipeline_results_20261202.json.gz`. The cost aggregator is `python scripts/report_bright_pipeline_cost.py --output results/analysis/bright_full_pipeline_cost_20261202.json`. The grader verifies frozen ranking bytes and pinned relevance-source bytes before scoring.

[Full protocol](BRIGHT_FULL_PIPELINE_PROTOCOL_20261202.md) · [Evaluation packet](../results/analysis/bright_full_pipeline_results_20261202.json.gz) · [Measured costs](../results/analysis/bright_full_pipeline_cost_20261202.json) · [24-question timing protocol](BRIGHT_COST_BENCHMARK_PROTOCOL_20261202.md) · [Overlap protocol](BRIGHT_QUERY_SOURCE_OVERLAP_PROTOCOL_20261202.md)
