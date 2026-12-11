# Pinned Qwen3-8B anchor replay

The shared-reference anchor stage is the largest recorded model stage in the submission recipe. Reconstruct the 519 archived inputs with the public Qwen3-8B tokenizer at revision `b968826d9c46dd6066d109eabc6255188de91218`. Compare per-question token counts and the 13 archived sample token sequences. The previous workload study used a tokenizer with the same vocabulary file and a different configuration file. [Historical configuration](ANCHOR_OFFICIAL_DEV_20261125.md) · [Pinned checkpoint](https://huggingface.co/Qwen/Qwen3-8B/tree/b968826d9c46dd6066d109eabc6255188de91218)

## Fixed live check

- Use the existing hash-selected question per domain, the original hundred candidates, rank-five reference, and two presentation orders. Verify all five weight shards and both tokenizer files against the pinned checkpoint inventory. Use the non-thinking template input IDs frozen during CPU preparation.
- Execute BF16 on one RTX 3090 with left padding, three A/B/C output tokens and batch size 12. The historical execution allowed smaller batches after out-of-memory exceptions. If needed, repeat that question at batch size 6 or 3 and record the actual size. Use the archived odds rule and original 70:30 standardized fusion.
- Compare original anchor scores, the fused top-ten order and membership, and the top-30, top-60 and top-100 results with the archived ranks. Report model setup, resident throughput, prompts, token slots and memory. This is a reproduction check with no relevance judgments and no optimization using official dev labels.

## Verified tokenizer inputs

The pinned tokenizer reproduces all **519** archived per-question workloads, totaling **102,762** prompts and **59,314,056** input tokens. The 13 frozen benchmark questions give **2,574** identical prompt token sequences, with the same padding ID and three single-token choices. This establishes identity of the saved sample and of the archived per-question workload counts. The five pinned weight shards total **16,381,516,776 bytes**. [Input lock and checkpoint hashes](../results/analysis/anchor_pinned_8b_input_lock_20261211.json)

## Original 8B replay completed

All five pinned shards and tokenizer files pass the inventory check. On the second RTX 3090 the checkpoint reproduces **all 1,300 archived scalar scores**, including the reference document assigned zero, and **all 13 ordered top hundreds** under the original 70:30 fusion. Top-ten, top-30 and top-60 agreement are each **13/13**. Every topic fits batch 12. The archive comparison requires the exact private input packet and performs no relevance scoring. [Raw probabilities, scores and run metadata](../results/analysis/maintained_anchor_pinned_8b_predictions_20261211.json.gz) · [Archived rank and score comparison](../results/analysis/maintained_anchor_pinned_8b_comparison_20261211.json.gz)

Across the 13 questions the GPU completes **2,574 prompts** in **221 physical forwards**, with **1,110,193 visible input tokens** and **1,236,330 padded positions**. The measured stage takes **302.03 seconds**, plus **7.49 seconds** of model setup. This corresponds to **198 prompts, 17 forwards and 85,399 input tokens per topic**, **23.23 seconds per topic**, **0.043 topics per GPU-second**, and **6.45 GPU-hours per thousand topics** at the sampled workload. Peak allocated memory is **16,887 MiB** and peak reserved memory is **18,416 MiB**. Local inference uses zero paid API calls.

Reconstruct the private token packet and the independently named workload using:

```bash
python scripts/study_anchor_prefix_reuse.py prepare --root "$reteco" \
  --tokenizer "$qwen8b" --work "$work" --workload-output "$work/workload.json.gz"
python scripts/audit_pinned_anchor.py infer --sample "$work/sample.private.json.gz" \
  --lock "$work/anchor-lock.json" --model "$qwen8b" --output "$work/anchor-live-result.json.gz"
python scripts/audit_pinned_anchor.py evaluate --sample "$work/sample.private.json.gz" \
  --lock "$work/anchor-lock.json" --archive results/analysis/anchor_reranker_qwen8b_dev100_20261125.json \
  --predictions "$work/anchor-live-result.json.gz" --output "$work/anchor-live-comparison.json.gz"
```

The packet file hash in the committed lock binds the exact staged gzip file. A newly generated gzip can have different container bytes. Verify that its decoded sample digest equals the published digest before using its new file hash in a local copy of the lock.
