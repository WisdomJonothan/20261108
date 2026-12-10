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

## Input verification

The pinned 4B tokenizer reproduced the historical input counts on **26 of 26** questions. The six comparison pairs in both display orders total 312 prompts and **169,165 nonpadding tokens**, averaging 6,506 per question. This check completes without loading weights or running the model. `run --pinned --tokens-only` reproduces it from the same fixture and tokenizer files. [Fixture fingerprint and per-question counts](../results/analysis/live_pair_routing_tokens_20261211.json)

## Compact local execution

The matched local BF16 runs use Qwen2.5-1.5B-Instruct with the same checkpoint used in the [anchor schedule study](ANCHOR_PREFIX_REUSE_20261211.md). With the two full schedules, changing the CE proposal pool preserves 25 of 26 acceptance decisions. Holding the six selected pairs fixed and evaluating just those pairs preserves **24 of 26** decisions compared with extracting them from the 18-pair schedule. Both discrepancies occur in Law. One changes the accepted pair. The other changes abstention to acceptance. The full compact run on the historical candidate pool agrees with 11 of the 26 original 4B decisions. [Candidate-level confidence, decisions and clocks](../results/analysis/live_pair_routing_compact_20261211.json.gz)

| RTX 4060 Laptop resident run | All 18 pairs | Six selected pairs |
| --- | ---: | ---: |
| Logical prompts per question | 36 | 12 |
| Actual model forwards across 26 questions | 59 | 20 |
| Nonpadding tokens per question | 19,945 | 6,746 |
| Elapsed seconds per question | 15.93 | 6.49 |
| Questions per device-second | .0628 | .1541 |
| Device-hours per thousand at measured throughput | 4.424 | 1.803 |
| Peak allocated MiB | 4,274 | 4,246 |

These times cover the local single-pass scoring stage. The framework's peak reserved figure is 8,980 MiB for both arms. There were zero paid requests. The two observed decision changes establish sensitivity for this compact checkpoint and batch schedule.

## Pinned 4B server execution

The pinned Qwen3-4B-Instruct-2507 checkpoint runs on one RTX 3090 with all three weight hashes checked. The original-input arm reproduces **26/26** archived decisions. With the BF16 CE proposals, the six-pair schedule reproduces **26/26** decisions from the matched 18-pair schedule. Changing the CE proposal pool changes one Genealogy decision from acceptance to abstention in the fully live comparison. Combining the archived overlapping judgments with the new judgments gives the same change. The corresponding FP32 proposal replay switches one Health and Medical Sciences decision from abstention to acceptance. [Raw original-checkpoint results and costs](../results/analysis/live_pair_routing_4b_20261211.json.gz)

| RTX 3090 resident scoring on BF16 CE proposals | All 18 pairs | Six selected pairs |
| --- | ---: | ---: |
| Logical prompts per question | 36 | 12 |
| Actual model forwards across 26 questions | 59 | 20 |
| Nonpadding tokens per question | 19,189 | 6,494 |
| Elapsed seconds per question | 3.228 | 1.159 |
| Questions per device-second | .3097 | .8627 |
| Device-hours per thousand at measured throughput | .8968 | .3220 |
| Peak allocated MiB | 9,304 | 9,270 |

Both arms reach 15,424 MiB peak reserved. Checkpoint setup takes 4.52 seconds separately. The short schedule is **2.8× faster** at this stage with no paid requests. The established six-pair ranking policy uses the same two-order acceptance rule. This live verification covers the fixed topics and pair decisions.

## Early rejection under the fixed agreement rule

A candidate can replace a result only if the judge prefers it in both display orders. The three choice probabilities sum to one. If its probability in the first order is strictly below one third, another choice must rank above it and there is no need to see the second score to reject the pair. The full 519-topic archive contains the challenger probability in both orders, so the replay checks both schedules without new model calls or relevance judgments.

| First display order | Second prompts omitted | Share of the 6,228 pair-stage prompts | Identical accepted pair or abstention |
| --- | ---: | ---: | ---: |
| Incumbent first | 1,788 | 28.71% | 519/519 |
| Challenger first | 2,305 | 37.01% | 519/519 |

The counts are conservative because a value above one third can still lose to another choice. They cover the six retained pairs. Relative to all 432 logical LLM prompts in the six-pair path, the larger observed omission covers about 1.0%. Both schedules reuse the original probabilities. The staged implementation would introduce different batches and an additional scheduling pass, so its actual time and decision agreement need live measurement. [Source hash and per-topic counts](../results/analysis/pair_early_stop_replay_20261211.json)

```bash
python scripts/audit_live_pair_routing.py replay-early-stop \
    --archive results/replacement_v2/expanded3_fixed_dev.json \
    --output "$work/pair-early-stop.json"
```
