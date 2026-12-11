# Verify the original pointwise rerankers

The maintained system uses Qwen3-Reranker-4B for two reference views and Qwen3-Reranker-8B for the 60-document pointwise list. The public 4B revision `22e683669bc0f0bd69640a1354a6d0aebcfeede5` supplies both exact weight shards from the original RTX 3090 reference-view benchmark. The 8B revision `77d193c791ed757ca307ee72715aa132723da912` is recorded in the original wide-list run. The two revisions share the same tokenizer and tokenizer configuration. Their public file lengths and SHA-256 values are recorded in the model inventory. [4B checkpoint](https://huggingface.co/Qwen/Qwen3-Reranker-4B/tree/22e683669bc0f0bd69640a1354a6d0aebcfeede5) · [8B checkpoint](https://huggingface.co/Qwen/Qwen3-Reranker-8B/tree/77d193c791ed757ca307ee72715aa132723da912) · [File inventory](../results/analysis/maintained_pointwise_checkpoint_lock_20261211.json)

## Frozen inputs

| Stage | Topics | Prompts | Nonpadding input tokens | Comparison |
| --- | ---: | ---: | ---: | --- |
| 4B temporal reference | 13 | 390 | 160,591 | Original full-view same-device benchmark |
| 4B dispersed reference | 13 | 390 | 186,305 | Original full-view same-device benchmark |
| 8B dispersed wide list | 26 | 1,560 | 886,977 | Original wide pointwise bank |

The 4B packet reuses the exact saved input IDs from the 13-query RTX 3090 benchmark. The 8B packet uses the same 13 consecutive-topic pairs as the Yuanbao audit. It preserves each 60-document order and reproduces the wide-stage input token count on every sampled topic. Corpus text is used locally to reconstruct the original excerpts. The queued GPU job only needs token IDs, document identifiers and archived logits. Relevant-document judgments play no role. [4B input lock](../results/analysis/pointwise_4b_input_lock_20261211.json) · [8B input lock](../results/analysis/pointwise_8b_input_lock_20261211.json) · [Historical hardware run](OFFICIAL_INFERENCE_COST_20261203.md#paired-hardware-test-for-the-two-4b-evidence-views)

The server restores the checkpoints in temporary memory-backed storage. Inference checks the full public inventory again, uses BF16 and left padding, and measures model load time, resident elapsed time, physical batches, actual and padded tokens and peak memory. The 4B uses the benchmark's batch of eight. The 8B uses batches of six, as in the recovered wide-shard procedure, keeping each 120-prompt same-domain sample together. Report logit drift and order agreement on the fixed candidate pool. The 8B archive includes multiple original execution schedules, so compare the observed ranks directly.

A compact Qwen3-Reranker-0.6B check exercised the replay and reporting path on one question, completing both 30-prompt views in eight forwards on the RTX 4060 Laptop.

## Original 4B replay completed

Both original 4B weight shards match their release fingerprints. The RTX 3090 replay reproduces **all 780 archived logits exactly**. The ordered top ten matches on **13/13** queries for both the temporal and dispersed views. The run reuses exact saved input token IDs and the original batch-eight shape. The independent check compares every new raw logit with the private archived logit bank and verifies both input fingerprints. [Verified raw replay and clocks](../results/analysis/maintained_pointwise_4b_replay_20261211.json)

| Per-view cost across 13 topics | Logical prompts | Batches | Visible / padded tokens | GPU seconds | Peak allocated MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Temporal | 390 | 52 | 160,591 / 181,126 | 26.97 | 8,251 |
| Dispersed | 390 | 52 | 186,305 / 238,246 | 35.41 | 8,408 |

Together the two views use **60 prompts**, **8 batched forwards** and **26,684 input tokens per query**, with **4.80 measured seconds per query**, **0.208 queries per GPU-second**, **1.33 GPU-hours per thousand**, and **11,764 MiB** peak reserved memory. Model setup takes 4.90 seconds. The run uses zero paid API calls.

## Original 8B shards verified

The complete five-shard Qwen3-Reranker-8B checkpoint passes the published file-size and SHA-256 checks. The verified manifest matches all ten required files, including 16,377,142,272 bytes across the model shards. It also records three official tokenizer assets. [Observed recovery manifest](../results/analysis/maintained_pointwise_8b_weights_verified_20261211.json) · [Expected checkpoint fingerprints](../results/analysis/maintained_pointwise_checkpoint_lock_20261211.json) · [Locked replay inputs](../results/analysis/pointwise_8b_input_lock_20261211.json)

The first 8B launch and the direct-reader confirmation acquired the same RTX 3090 during a slot transition. The 8B launch exited with a CUDA out-of-memory error before producing its comparison file. The retry starts on a separate RTX 3090 with the same verified checkpoint, token IDs, BF16 precision and batches of six. The 242-question reader continues on its original device.

## Original 8B replay completed

The retry reproduces **all 1,560 archived logits exactly**. All 26 topics preserve the complete ordering of their 60 candidates. The verifier rechecks the saved input fingerprints, independently recomputes all score differences and rankings, and reconstructs the batch padding counts from the saved input IDs. [Observed scores and hardware counters](../results/analysis/maintained_pointwise_8b_replay_20261211.json) · [Independent verification](../results/analysis/maintained_pointwise_8b_replay_verification_20261211.json)

The RTX 3090 processed 886,977 input tokens in 260 forwards (1,065,588 padded positions). Per question, this is **60 logical scores**, **10 forwards**, **34,115 input tokens** and **10.28 GPU seconds**. Throughput is **0.09725 questions/GPU-second**, equivalent to **2.86 GPU-hours per thousand** for this stage. Peak allocated and reserved memory are **16,649 MiB** and **19,194 MiB**. Setup takes 9.82 seconds. The replay uses local weights and zero paid API calls. The joined rehearsal now has the original live 8B inputs. [Shared-sample joined rehearsal](LIVE_CONSENSUS_CHAIN_20261211.md)

## Reproduction

The private paths below refer to the retained reference-clock input packet and the original maintained evidence manifest. Run preparation once per stage and use the matching verified model directory for inference.

```bash
python scripts/audit_pinned_pointwise_models.py prepare --variant 4b \
    --archive-dir results/analysis --checkpoint-lock "$checkpoint_lock" \
    --source "$reference_clock_packet" --output "$work/4b.private.json.gz" \
    --input-lock "$work/4b-lock.json"
python scripts/audit_pinned_pointwise_models.py prepare --variant 8b \
    --archive-dir results/analysis --checkpoint-lock "$checkpoint_lock" \
    --source "$original_manifest" --data-root "$data" --tokenizer "$pointwise_tokenizer" \
    --output "$work/8b.private.json.gz" --input-lock "$work/8b-lock.json"
python scripts/audit_pinned_pointwise_models.py infer --variant "$variant" \
    --checkpoint-lock "$checkpoint_lock" --model "$verified_checkpoint" \
    --source "$work/$variant.private.json.gz" --input-lock "$work/$variant-lock.json" \
    --output "$work/$variant-result.json"
```
