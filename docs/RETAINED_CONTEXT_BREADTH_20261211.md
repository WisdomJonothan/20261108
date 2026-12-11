# Trade depth for breadth at the same retained-context budget

Selecting the two retained documents by existing grades or lexical clause overlap failed to show a robust native advantage over the first two documents. A different use of the same budget is to keep a shorter representative extract from each retained document. Test how this changes the decision made by the same contribution prompt. [Two-document selection](RETAINED_CONTEXT_SELECTION_20261211.md) · [Original contribution prompt and scores](RETAINED_EVIDENCE_PAIR_20261211.md)

- Keep the same 351 RETECO TRAIN questions, four mean-rank offers, rank-eight incumbent, query, candidate excerpts and two presentation orders. Keep the pinned Qwen3-4B-Instruct-2507 checkpoint, BF16, batch eight, approval rule and replacement position. The original contribution run supplies the control. The only intended content change is how the retained context is assembled.
- Start from the best query-matched 112-word window in each of the nine retained documents. Divide the original two excerpts' tokenizer budget among the nine, redistributing unused capacity from short windows. Within each window select the contiguous span of the allocated length with greatest query-term evidence, weighted by inverse retained-document frequency. Break equal spans by their earlier start. Check the complete rendered prompts against the original length in all eight pair displays for a question and trim the longest allocations as needed. Each replacement prompt must fit within its original token count.
- Compare the new contribution prompt context with the archived two-document contribution run and the unchanged ranking. Report paired nDCG@10, step coverage, chosen exchanges, abstention, exact prompt lengths and actual model costs. Progression requires a positive point estimate against both references on both native reserves and a positive pooled shared-evidence interval against the original contribution policy. The native comparison uses no official dev judgments. A positive result would motivate a separately specified external transfer.

## Verified inputs

All **351** revised contexts contain extracts from all nine retained documents. The candidate pairs, queries and option excerpts match their originals. The same **2,808** judgment prompts total **2,904,477** input tokens, versus **2,905,221** for the original context, a difference of **0.026%**. Every new prompt fits within its corresponding original budget. [Frozen context layout](../results/analysis/retained_context_breadth_lock_20261211.json)

## Pinned 4B results

| Fixed rank-eight policy | TRAIN reserve 109 | TRAIN reserve 242 | Pooled 351 |
| --- | ---: | ---: | ---: |
| Keep original | .29703 | .27935 | .27339 |
| Two long excerpts | .29396 | .28223 | .27579 |
| Nine short excerpts | .29396 | .27888 | .27229 |

Showing excerpts from all nine retained documents changes pooled domain-macro nDCG@10 by **−.00350** compared with two excerpts (95% interval clustered by shared positive documents and query family, −.00924 to +.00053). The comparative point estimates on the two reserves are .00000 and −.00335. The wider view earns four beneficial and three harmful replacements, versus three beneficial and two harmful with two excerpts. It changes 34 lists versus 41 and both presentation orders abstain on 859 versus 882 candidate pairs. On the 328 questions with step labels, nine excerpts gain five steps and lose six, versus three gained and three lost with two excerpts. The equal-budget breadth policy falls short of the prespecified advancement criterion and remains a TRAIN experiment. [Frozen probabilities](../results/analysis/retained_context_breadth_pinned_predictions_20261211.json.gz) · [Rankings and intervals](../results/analysis/retained_context_breadth_results_20261211.json.gz) · [Step analysis](../results/analysis/retained_context_breadth_steps_20261211.json.gz)

Each question uses **8 logical prompts**, **1 batched forward**, and on average **8,275 input tokens**. The run takes **494.51 device-seconds**, plus 4.28 seconds of model loading, giving **1.409 seconds per query**, **0.710 queries per GPU-second**, and **0.391 GPU-hours per thousand queries**. Peak allocated and reserved memory are **9,250 MiB** and **15,456 MiB**, respectively. The two runs used separate physical RTX 3090 cards with the same checkpoint and software versions. The incremental experiment uses zero paid API calls. At GPU-hour price *p*, the measured inference cost is **0.391 × p** per thousand queries. [Per-domain clocks and token counts](../results/analysis/retained_context_breadth_results_20261211.json.gz)

## Reproduction

```bash
python scripts/audit_retained_context_breadth.py prepare --data-root "$data" \
    --source-lock results/analysis/retained_evidence_pair_lock_20261211.json \
    --source-fixture "$original_private_fixture" --tokenizer "$pinned_tokenizer" \
    --fixture "$work/breadth.private.json" --output "$work/breadth-lock.json"
python scripts/audit_retained_evidence_pair.py infer --arms contribution --batch 8 --pinned \
    --fixture "$work/breadth.private.json" --lock "$work/breadth-lock.json" \
    --model "$qwen_4b" --checkpoint "$work/breadth-cache" --output "$work/breadth-predictions.json"
python scripts/audit_retained_context_breadth.py score --data-root "$data" \
    --source-lock "$work/breadth-lock.json" --predictions "$work/breadth-predictions.json" \
    --baseline "$original_full_precision_json" --output "$work/breadth-results.json.gz"
python scripts/audit_retained_context_coverage.py --data-root "$data" \
    --lock "$work/breadth-lock.json" --scored "$work/breadth-results.json.gz" \
    --output "$work/breadth-steps.json.gz"
```
