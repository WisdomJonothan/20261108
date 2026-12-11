# Does visible retained evidence improve one-document decisions?

The four-offer experiment found different discovery effects in its two RETECO reserves. Its fixed rank-eight swap lost .00287 nDCG even when both existing scorers supported the edit. Freeze the mean-rank offers and test the missing decision directly with the original 4B reader. The earlier list-conditioned experiment combined scores from separately judged requirements. Here the same reader compares the proposed exchange while seeing a common pair of retained passages. [Four-offer experiment](RESERVE_EVIDENCE_SLOTS_20261211.md) · [Prior list-conditioned scoring](LIST_CONDITIONED_EVIDENCE_ADMISSION_20261128.md)

## Fixed comparison

- Use all 109 and 242 RETECO TRAIN reserve questions, exactly the four frozen mean-rank nominees per question, and the same original rank-eight incumbent. Retain the other nine results and their ranks. Read identical query-focused excerpts of the nominee and incumbent in both display orders. The context arms also read the same best query-matched excerpt from each of the original first two results. These two excerpts represent a fixed, partial view of the retained list. Cut queries and all excerpts at the same boundaries in every arm. Keep bodies, relevance judgments, and corpus ownership separate from the prompt instruction.
- Use three prompts with the same 4B checkpoint. The direct arm judges usefulness on the original query from the candidate pair. The contextual-relevance control attaches the two retained excerpts and keeps the direct comparison objective. The contribution arm receives exactly the same texts as the contextual control and asks which candidate contributes credible evidence beyond the retained excerpts, with ties or insufficient evidence mapped to abstention. Match pair calls, batch size and display orders. Measure differences in token length.
- Approve a nominee if it wins both orders with no exact tie and its mean challenger probability exceeds .5. Choose the approved nominee with highest mean probability, breaking ties by frozen offer order. Replace only rank eight. Abstain if none pass. Compare against the unchanged list and the archived two-ranker rank-eight policy. Report domain-macro nDCG, helpful and harmful exchanges, positive-document admission/removal, two-order agreement, and shared-evidence and topic-family intervals. Report full sample sizes and cite a distinct one-per-reserve local smoke check if used.
- The primary contrast is contribution versus contextual relevance. Advancement requires positive contribution-minus-context and contribution-minus-current on both full TRAIN reserves, and a shared-evidence lower interval above zero for the primary contrast on the pooled 351. Prompt selection and the score rule use no official dev data. Preserve rankings and probabilities before joining labels. Run a separate transfer using each independent corpus if the native comparison justifies evidence-budget expansion.

## Input checks and hardware smoke test

The lock contains **351 questions and 1,404 fixed pairs**. Each arm uses exactly **2,808** prompt evaluations. The pinned tokenizer yields 1,997,893 input tokens for direct, 2,913,645 for contextual relevance, and 2,905,221 for contribution. The two context arms use the same excerpts and differ by 24 tokens per question, about 0.29% of their inputs. The longest prompt contains 2,377 tokens. The two-question RTX 4060 Laptop fixture completes all 48 evaluations on the compact model. A separate synthetic abstention check reproduces the unchanged ranking and the archived rank-eight comparator. The completed RTX 3090 run matches each planned prompt and token total. [Public input lock](../results/analysis/retained_evidence_pair_lock_20261211.json) · [Token counts and smoke-test cost](../results/analysis/retained_evidence_pair_preflight_20261211.json)

## Pinned 4B results

| Fixed rank-eight policy | TRAIN reserve 109 | TRAIN reserve 242 | Pooled 351 |
| --- | ---: | ---: | ---: |
| Keep original | .29703 | .27935 | .27339 |
| Archived two-ranker rule | .29258 | .27684 | .27048 |
| Direct relevance | .29458 | .28077 | .27401 |
| Contextual relevance | .29592 | .27996 | .27379 |
| Contextual contribution | .29396 | .28223 | .27579 |

With the same two retained excerpts, asking for distinct evidence changes nDCG by **−.00196** [−.00527, .00000] on the 109 and **+.00228** [−.00023, +.00765] on the 242. On the pooled data, the change is **+.00200** [−.00067, +.00747] against contextual relevance and **+.00240** [−.00113, +.00777] against keeping the original. The five law queries contribute +.00228 to the pooled primary macro difference. Omitting law yields **−.00030**. The comparison fails the prespecified advancement criterion. [Frozen model probabilities and measured clocks](../results/analysis/retained_evidence_pair_pinned_predictions_20261211.json.gz) · [Exact rankings and shared-evidence intervals](../results/analysis/retained_evidence_pair_pinned_results_20261211.json.gz)

Under the contribution instruction, both display orders abstain on **882/1,404** pairs, compared with **411/1,404** for contextual relevance. The model lowers approved pairs from 98 to 58 and chosen replacements from 58 to 41. The contribution policy makes three beneficial and two harmful swaps, compared with six beneficial and three harmful swaps for contextual relevance. The direct policy changes 107 lists and makes seven beneficial and two harmful swaps. It gains six annotated steps and loses two. Each of the two contextual policies gains three and loses three. The study therefore identifies a strong change in abstention behavior and a mixed change in ranking and evidence coverage. A separate scorer reproduces all **1,053** live query-policy scores. [Step outcomes](../results/analysis/retained_evidence_context_live_20261211.json.gz)

| Measured RTX 3090 policy | Logical prompts / query | Batch forwards / query | Input tokens / query | Seconds / query | Queries / GPU-second | GPU-hours / 1,000 | Peak allocated MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Direct relevance | 8 | 1 | 5,692 | .988 | 1.012 | .274 | 9,040 |
| Contextual relevance | 8 | 1 | 8,301 | 1.416 | .706 | .393 | 9,252 |
| Contextual contribution | 8 | 1 | 8,277 | 1.412 | .708 | .392 | 9,250 |

The three arms take 1,339.59 resident device-seconds in total, with 4.72 seconds of separate model setup. The measured peak reservation is 17,276 MiB. These are incremental costs for the four fixed candidate comparisons, with zero paid API calls. At GPU-hour price *p*, per-thousand costs are the corresponding GPU-hour entries multiplied by *p*.

## Evidence available in two retained documents

On the **328** questions with step labels, the nine retained results cover **484** distinct query-step instances. The two documents used in the prompts cover **262** of those instances at document level, or **54.13%**. For each query, choose the best two of the nine with the step labels and the count reaches **481**, or **99.38%**. The bound credits support anywhere in a selected document. The visible excerpts can cover fewer steps. In the 1,312 frozen offers on these questions, 37 have labeled support absent from the first two documents. For eight of those offers, all this apparent added evidence is already present elsewhere in the nine. Relative to the original top ten, 28 individual offers can add a labeled step and 58 can remove one. This retrospective diagnostic uses no new model calls and holds the live experiment's context fixed. [Per-query support accounting](../results/analysis/retained_evidence_context_coverage_20261211.json.gz)

## Reproduction

The public lock contains question and document identifiers, hashes and the frozen comparison lists. Preparation reconstructs the private corpus excerpts. Passing `--smoke` selects one fixed question from each reserve by hashing its identifiers.

```bash
python scripts/audit_retained_evidence_pair.py prepare --data-root "$data" \
    --prior results/analysis/reserve_evidence_slots_predictions_20261211.json.gz \
    --fixture "$work/retained.private.json" --output "$work/retained-lock.json"
python scripts/audit_retained_evidence_pair.py infer --fixture "$work/retained.private.json" \
    --lock "$work/retained-lock.json" --model "$qwen_4b" --pinned --batch 8 \
    --checkpoint "$work/retained-checkpoints" --output "$work/retained-predictions.json"
python scripts/audit_retained_evidence_pair.py score --data-root "$data" \
    --lock "$work/retained-lock.json" --predictions "$work/retained-predictions.json" \
    --output "$work/retained-results.json.gz"
python scripts/audit_retained_context_coverage.py --data-root "$data" \
    --lock "$work/retained-lock.json" --scored "$work/retained-results.json.gz" \
    --output "$work/retained-step-results.json.gz"
```
