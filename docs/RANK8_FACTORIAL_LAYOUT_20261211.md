# Cross document placement and answer letters in rank-eight judging

The two-layout experiment found 198 pairs that consistently chose the first displayed document and 48 that consistently chose the second, among 246 pairs that selected a different document after reversal without abstaining. The letter A always denoted the first result. An earlier independent VitaminC experiment crossed source placement with answer numbers and found sensitivity to both. Here the same distinction is tested in the RETECO decision that can replace a document in the final ten. [Rank-eight layout audit](RANK8_ORDER_AND_LABEL_20261211.md) · [Independent VitaminC evidence](REVISION_EVIDENCE_AND_PRESENTATION_20261130.md#presentation-sensitivity)

## Frozen evaluation

- Use the existing 351 RETECO TRAIN reserve questions, four candidates, rank-eight incumbent and exact previously displayed excerpts. The prompt continues to ask for direct relevance under the query's time, entity and version conditions. Label the two sections `Passage 1` and `Passage 2`. Cross which document is first with whether answer A or B denotes Passage 1. Answer C always means tie or insufficient evidence. The answer letter mapping is stated before the question. Run the original pinned Qwen3-4B-Instruct-2507 in BF16, with batch eight.
- For each pair, align every answer distribution to challenger, incumbent or abstention. Use all four readings to estimate the marginal differences in challenger-versus-incumbent log odds attributable to moving the challenger to the first position or changing its answer from B to A. Report their interaction and direction for the complete fixed pair bank. In the separately scored relevance analysis, use the full bank for counts and query/domain grouping for score intervals. Judgments stay outside prompt generation and inference.
- Compare the two-layout diagonal, the two-layout comparison holding the challenger letter A fixed, and the two-layout comparison holding the challenger in the second position. Each uses two calls per pair from the four scored layouts. The fully balanced arm uses four calls per pair. Compare with the unchanged and originally judged rankings. For each intervention, choose the same number of query edits as the archived direct method per reserve and domain, ranking them by the strongest candidate's mean challenger probability minus the stronger of the other mean probabilities. Break ties in archived input order. Change only rank eight. Report how many approved positives are retained, which of the separately identified one-order opportunities are captured and how many harmful swaps occur.
- Score first on the two fixed native TRAIN reserves without using official dev or test. Advance the fully balanced policy only with consistent improvements over the archived decision and the two-layout diagonal across both reserves and a positive pooled shared-support lower bound against both. If it advances, compare it and the simpler policies on an independent fixed-candidate evidence task before changing the competition system. Report exact input counts, prompt tokens, clocks, throughput, peak allocated and reserved memory, and GPU-hours per thousand. A compact local smoke run checks mechanics with a separate checkpoint.

## Input and hardware checks

The original 4B tokenizer renders **5,616** inputs across the 351 questions. Both sets of answer mappings contain exactly **2,025,973** input tokens and have a maximum length of **2,068** tokens. The server repeats the preflight and reproduces the prompt hashes. The 4B job is queued behind the competition system's live rehearsal and reserves capacity for the 242-query direct reader. [Public preflight lock](../results/analysis/rank8_factorial_layout_lock_20261211.json)

The compact smoke run on RTX 4060 Laptop completes **32** inputs on two frozen questions. Its two mappings each use 7,799 input tokens. Synchronized inference takes **4.29** seconds across four batches, with **3,268 MiB** peak allocation and **3,750 MiB** peak reservation. All output distributions contain the same three document-aligned options. These measurements describe the small local execution. [Smoke cost and hashes](../results/analysis/rank8_factorial_layout_smoke_20261211.json)

## Reproduction

Use the original fixed candidate fixture and source lock from the rank-eight comparisons. Apply the fixed script, original 4B tokenizer and original weights for the primary run. Freeze the resulting ranks before applying TRAIN judgments.

```bash
python scripts/audit_rank8_factorial_layout.py prepare --fixture "$FIXTURE" \
  --source-lock "$SOURCE_LOCK" --model "$MODEL" --output "$WORK/lock.json"
python scripts/audit_rank8_factorial_layout.py infer --fixture "$FIXTURE" \
  --source-lock "$SOURCE_LOCK" --model "$MODEL" --lock "$WORK/lock.json" \
  --checkpoint "$WORK/checkpoints" --output "$WORK/predictions.json"
python scripts/score_rank8_factorial_layout.py freeze --live "$WORK/predictions.json" \
  --lock "$WORK/lock.json" --archived results/analysis/retained_evidence_pair_pinned_predictions_20261211.json.gz \
  --output "$WORK/frozen.json.gz"
python scripts/score_rank8_factorial_layout.py score --predictions "$WORK/frozen.json.gz" \
  --data-root "$DATA_ROOT" --decision-path results/analysis/rank8_judge_decision_path_20261211.json.gz \
  --output "$WORK/results.json.gz"
```
