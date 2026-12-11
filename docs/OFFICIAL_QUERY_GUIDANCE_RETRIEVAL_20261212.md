# Retrieve with the organizer's query-side temporal guidance

The published test format includes query-side time anchors, temporal signals, and a retrieval plan stripped of its document links. This TRAIN-side pilot tests whether search for weakly represented plan actions adds relevant evidence at the same candidate budget. [Official guidance format](https://datascienceuibk.github.io/RETECO/data.html#formats) · [Participation rules](https://datascienceuibk.github.io/RETECO/participate.html#rules) · [Earlier model-generated query views](TEMPORAL_QUERY_VIEWS_20261125.md)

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
