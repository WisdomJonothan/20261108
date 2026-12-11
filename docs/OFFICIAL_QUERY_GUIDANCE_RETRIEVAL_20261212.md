# Retrieve with the organizer's query-side temporal guidance

The published test format includes query-side time anchors, temporal signals, and a retrieval plan stripped of its document links. This TRAIN-side pilot tests whether search for weakly represented plan actions adds relevant evidence at the same candidate budget. [Official guidance format](https://datascienceuibk.github.io/RETECO/data.html#formats) · [Participation rules](https://datascienceuibk.github.io/RETECO/participate.html#rules) · [Earlier model-generated query views](TEMPORAL_QUERY_VIEWS_20261125.md)

## Results on all 1,211 official TRAIN queries

Each domain has equal weight. Ideal nDCG@10 puts the labeled positives already in each pool at the top. It measures the opportunity available to a reranker.

| Fill the last 20 candidate slots with | Recall@100 | Change in recall | Paired shared-support 95% interval | Ideal nDCG@10 |
| --- | ---: | ---: | --- | ---: |
| Original query | .60018 | — | — | .65399 |
| One query with all guidance | .62219 | +.02201 | [+.00731, +.03863] | .67367 |
| RRF over action lists | .61116 | +.01098 | [−.00225, +.02552] | .66354 |
| Round-robin action lists | .61776 | +.01758 | [+.00483, +.03173] | .66971 |
| Least represented action | .61530 | +.01512 | [+.00258, +.02928] | .66790 |

Flattened guidance recovered the most labeled documents. It reduced the domain-macro share of queries with zero judged positives in the pool from **17.86%** to **16.69%**. The least represented action rule found the most distinct labeled steps beyond the protected 80, at **.10456** per query versus **.10235** for flattened guidance and **.05751** for the original. It finished **.00689** Recall@100 below flattened guidance, with a shared-support interval of **[−.01771, +.00282]**, and missed the registered advancement criterion. These figures measure candidate retrieval on TRAIN. The comparison establishes a cheap candidate-generation baseline for a fixed-budget end-to-end reranking test.

The RTX 4060 processed **6,422** logical encoder inputs across **207** batches and **2,105,389** input tokens for the five-arm comparison. Per query that is **5.30** inputs and **1,739** tokens. Encoding and exact search took **38.01** seconds total, or **0.0314** seconds per query and **31.86** queries per second. Total wall time including loading and checks was **121.55** seconds, or **0.1004** seconds per query. Peak reserved memory was **1.86 GiB**, device time was **0.00872 GPU-hours per thousand queries**, and paid API calls and generated tokens were zero. The measured cost covers the comparison with all action views. A single flattened-guidance arm only needs the original and flattened inputs.

The candidate pools were committed before opening the judgments. A separate calculation verified all **6,055** recall and ideal-nDCG pairs, 100 unique candidates in each pool and identical first 80 documents across all arms. The lowest per-domain mean overlap with the archived original-query top 100 was **99.96%**. [Frozen pools](../results/analysis/official_query_guidance_predictions_20261212.json.gz) · [Metrics, intervals and cost](../results/analysis/official_query_guidance_results_20261212.json.gz)

## Registered comparison

- Use all 1,211 queries in the 13 official TRAIN domains. Encode the unmodified whole question, one flattened guidance input, and one input per retrieval-plan action. Guidance views contain the action text, time cues and original question. All views use the archived BGE-base-en-v1.5 checkpoint, instruction, document vectors and 512-token limit. Check that the original query reproduces the corresponding archived candidate run. The inference loader reads the plan's action text and two query-side time fields.
- Keep the original 80 leading documents and fill 20 positions from the original tail, flattened guidance, RRF60 over action lists, round-robin action lists, or the primary policy. For each action, calculate how much reciprocal-rank mass its ranked documents already contribute to the selected set. Pick the next unused document from the action with the least represented mass and update every action it serves. Tie by original action order. All search views have depth 200 and all candidate pools contain exactly 100 distinct documents.
- Freeze all candidate sets before scoring the TRAIN judgments. Report domain-macro Recall@100, ideal nDCG@10, positive additions and departures, and new annotated steps beyond the common 80. Use shared-support paired intervals. Advance the primary rule to a BGE reranking comparison if recall improves by at least +.010, the paired lower bound is positive, and it beats the other guidance arms. Record separately the vetted candidate opportunity and any subsequent applied ranking gain. Official dev and hidden test stay outside this comparison.
- Record encoder and search time, logical input counts, tokens, throughput and peak memory. The representations come from the existing official-corpus index. The pilot adds zero generated tokens and zero paid API calls. The release preserves predicted IDs and input fingerprints.

```bash
python scripts/retrieve_official_query_guidance.py predict --root "$RETECO" \
  --output "$WORK/query-guidance-predictions.json.gz"
python scripts/retrieve_official_query_guidance.py score --data-root "$DATA_ROOT" \
  --predictions "$WORK/query-guidance-predictions.json.gz" --output "$WORK/query-guidance-results.json.gz"
```
