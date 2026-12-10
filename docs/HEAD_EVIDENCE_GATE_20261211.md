# Read the evidence before committing a first-place promotion

The position-aware scoring experiment assigned positive expected gain to all selected edits. Its selected first-place edits lowered average observed DCG on both training-side populations. Test whether fresh judgments from the document text improve these decisions. [Selected-action calibration](CROSSING_GAIN_20261211.md)

## Fixed protocol

- Use exactly the **90** head promotions chosen by the preceding frozen, rank-aware accumulation policy, 71 in the cross-fit 506 and 19 in the disjoint 186. Keep the nominee, incumbent, and complete proposed final list fixed. The outcomes of the earlier policy are known. This is a retrospective stress test of new judgments on all its first-place proposals, using only RETECO TRAIN. It is separate from official dev.
- Give the original question and the same query-matched dispersed excerpts to two prompt variants. Use the maintained A/B/C direct relevance prompt as the control. The temporal variant adds an instruction to check the requested event and its explicit temporal relations. Allow either document to support part of a question. The two prompts use the same checkpoint, documents, display orders, output choices, precision, batch size and decoding procedure. They receive no original position, score, document ID, or label.
- Judge each pair in both orders using one-token option probabilities. Approve a move only if the challenger wins in both orders and its mean probability exceeds .5. Inference uses BF16 and batches of 16. Compare the pinned 4B checkpoint in two orders, with the compact 1.5B run as engineering validation. Publish raw probabilities and measured resident cost per arm. The first arm runs after model load, so the single-pass clocks describe this execution order.
- Report approvals and agreement on the fixed cases, including pair preferences when exactly one of the two has a positive qrel. Separately compare DCG of executing the full proposal and score the gate on each original training-side population. All other queries preserve their original ranking. A pair judgment can favor the nominee even when moving it shifts other relevant results. Record retained-position loss separately. Freeze the model outputs before joining labels.
- For the primary comparison, the temporal gate must improve over the generic gate and the all-keep list on both populations, with a shared-positive/topic-family 95% interval above zero against all-keep on the 186. Run the same analysis on the compact checkpoint as a diagnostic. Advancing requires the pinned 4B result, followed by a new confirmation sample.

## Compact run

| Policy | 506 TRAIN questions | Disjoint 186 TRAIN questions |
| --- | ---: | ---: |
| Keep the original ranking | .28712 | .33821 |
| Execute all selected head moves | .28368 | .33443 |
| Generic text approval | .28766 | .33814 |
| Temporal text approval | .28784 | .33821 |

On the 506, the generic prompt approves nine moves with three gains and one loss. The temporal prompt approves five with three gains and zero losses. On the 186, the generic prompt approves one loss and the temporal prompt abstains on all selected moves. The evaluator treats an exact tie for highest probability as an abstention regardless of answer order. The independent score check prompted that correction before result publication. It changes the generic compact approvals on the 506 from thirteen to nine. [Frozen compact probabilities](../results/analysis/head_evidence_gate_compact_20261211.json) · [Strict-gate outcomes](../results/analysis/head_evidence_gate_compact_results_20261211.json.gz)

The original 90 moves include 59 pairs with the same binary qrel status. Ten of those moves still lose nDCG and three gain. A preference between the two first-place candidates covers a narrower comparison than the full promotion action. [Matched pair and list-level outcomes](../results/analysis/head_evidence_gate_compact_results_20261211.json.gz)

The 19 archived-186 proposals comprise 13 ties and six losses. Keeping all original results is already the exact action-set ceiling on that panel. It therefore measures harmful approvals, and a gain-over-current requirement for these particular proposals has no attainable outcome. An effectiveness confirmation needs a fresh population with candidate headroom. The original registered criterion remains in the record. [Per-proposal outcomes](../results/analysis/head_evidence_gate_compact_results_20261211.json.gz)

The local RTX 4060 Laptop processes 180 prompts in 12 forwards per arm. The generic and temporal arms use **136,469** and **143,669** input tokens and take **35.39** and **72.50** seconds, respectively. At those observed rates the stage takes **0.109** and **0.224 GPU-hours per thousand judged queries**. Peaks are 4,751 and 4,794 MiB allocated, with 6,652 and 8,110 MiB reserved. This is a single-pass compact run. There are zero paid requests.

## Pinned 4B run

| Policy | 506 TRAIN questions | Disjoint 186 TRAIN questions |
| --- | ---: | ---: |
| Keep the original ranking | .28712 | .33821 |
| Execute all selected head moves | .28368 | .33443 |
| Generic text approval | .28511 | .33774 |
| Temporal text approval | .28400 | .33774 |

On the 506, generic approval keeps **39** head promotions, with **8 gains and 14 losses**. Temporal approval keeps **32**, with **4 gains and 12 losses**. The temporal prompt gives a paired nDCG change of **−.00111** [−.00375, +.00112] against the generic prompt. On the 186 stress panel, the two arms approve ten and nine moves, respectively, with three losses in each. The fixed temporal rule remains on the training side. Reading the pair reduces the loss from executing every proposal. The added temporal instruction shifts which proposals pass and loses four beneficial moves on balance in the 506. [Pinned 4B probabilities and cost](../results/analysis/head_evidence_gate_4b_20261211.json) · [Full ranking scores and uncertainty](../results/analysis/head_evidence_gate_4b_results_20261211.json.gz)

On the RTX 3090, the generic and temporal arms use **132,689** and **139,889** nonpadding input tokens and each makes 12 model forwards. They take **32.16** and **33.02** seconds for 90 questions, or **.357** and **.367 seconds per judged question**. Observed throughput is **2.80** and **2.73** questions per GPU-second, with **.0993** and **.1019 GPU-hours per thousand**. Peak allocations are 9,891 and 9,944 MiB, and reserved peaks are 12,532 and 14,098 MiB. Model setup takes 4.85 seconds. There are no paid requests. A separate calculation reproduces the four official-score aggregates on both panels from the frozen moves and the raw probabilities.

## Reproduction

```bash
python scripts/audit_head_evidence_gate.py prepare --data-root "$data" \
    --prior results/analysis/crossing_gain_predictions_20261211.json.gz \
    --fixture "$work/head-evidence.private.json" --output "$work/head-evidence-lock.json"
python scripts/audit_head_evidence_gate.py infer --fixture "$work/head-evidence.private.json" \
    --lock "$work/head-evidence-lock.json" --model "$qwen_4b" --pinned --output "$work/head-evidence-4b.json"
python scripts/audit_head_evidence_gate.py evaluate --data-root "$data" \
    --prior results/analysis/crossing_gain_predictions_20261211.json.gz \
    --lock "$work/head-evidence-lock.json" --predictions "$work/head-evidence-4b.json" \
    --output "$work/head-evidence-results.json.gz"
```

The private fixture contains questions and document excerpts. Inference uses the hashed fixture and the checkpoint, and the scorer is loaded separately during local evaluation. The public lock and score reports contain identifiers and probabilities.
