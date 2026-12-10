# Does a changed set of comparisons alter the replacement decision?

The [cross-device CE audit](FULL_CE_ROUTING_PRECISION_20261211.md) found seven changes in the membership of six proposed comparisons. Twenty-four topics could be evaluated with archived judge outputs. This follow-up uses the same 26 topics, fixed in that audit, and runs the pair judge itself. No relevance judgments enter sampling, prompt construction, or the comparisons below.

## Protocol registered before scoring

- Use the same 18 archived proposals and the 18 proposals produced by the local BF16 CE. Build both display orders with the original direct prompt and the original lexical 112-word passage selection. Preserve prior order within each topic and archive order across topics. Run both schedules at batch size 16 on a single device and one resident BF16 checkpoint. These are matched 26-topic batches. Historical execution batched 519 topics, so its physical batch boundaries need not match this sample.
- For the shorter schedule, judge only the BF16 CE's six selected comparisons in slot order. Compare its accepted pair or abstention against the full BF16 schedule. It consumes 12 prompts per question, compared with 36. Report actual padded and nonpadding tokens, physical forwards, resident scoring time, throughput, and peak allocated and reserved memory. The first schedule runs immediately after model load. Timings are single-pass profiles.
- Replay the archived six-pair decision. Keep every available archived judgment and use a live judgment for each pair missing from that bank. Complete both BF16 and FP32 replays this way. BF16 needs two fresh pairs, and FP32 needs two, including one shared with BF16. Where a missing FP32 pair is already in the live BF16 pool, use that score. Otherwise score it in the extra arm using the same prompt. Keep these archive-plus-live outcomes distinct from the two fully live BF16 decisions.
- The primary outcome is the exact pair identity or abstention, with presentation agreement and mean challenger probability over .5 unchanged. Report transitions from abstain to accept, accept to abstain, and a change of accepted pair. A shorter schedule that changes any decision in this sample remains a compute diagnostic. This protocol does not select a replacement policy by dev effectiveness.
- The reference model is Qwen3-4B-Instruct-2507 at revision `cdbee75f17c01a7cc42f958dc650907174af0554`. Check each official weight shard and tokenizer hash. The tokenizer must reproduce all 26 historical per-topic six-pair input token counts before any reference scoring. A smaller local checkpoint can verify software and explain its own measured cost. [Pinned model files](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/tree/cdbee75f17c01a7cc42f958dc650907174af0554)

## Reproduction

Prepare the input in an experiment directory with access to topics and the corpus. The private fixture contains the query text and passages. The public output can retain judgment probabilities, candidate identifiers and cost.

```bash
python scripts/audit_live_pair_routing.py prepare \
    --data-root "$data" \
    --precision results/analysis/full_ce_routing_precision_20261211.json \
    --archive results/replacement_v2/expanded3_fixed_dev.json \
    --ledger results/analysis/official_llm_path_cost_20261203.json \
    --output "$work/pair-routing.private.json"

python scripts/audit_live_pair_routing.py run \
    --fixture "$work/pair-routing.private.json" --model "$qwen_4b" \
    --pinned --output "$work/pair-routing-live.json"
```
