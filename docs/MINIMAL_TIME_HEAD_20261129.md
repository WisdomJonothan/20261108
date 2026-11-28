# Rank the first results with a minimal time-condition edit

The previous [question contrast](QUESTION_CONTRAST_HEAD_20261129.md) found a relative score change in eight of eleven reviewed BGE examples. Here the outcome is final rank on natural questions with the unchanged benchmark labels.

## Protocol fixed before scoring

Screen the 883 archived training questions for an interrogative containing an editable temporal relation. Review the literal question text before loading any retrieval outcomes or judgments for this experiment. Keep 41 questions with one before, after, or prior-to relation linking a named or interpretable event to a separate time reference. The released manifest specifies the question, interrogative index and its hash. It contains no revised relevance judgments. Use the selected sentence as a focus and swap the relation to its opposite, preserving the other words. A paraphrase changes the relation's surface form while keeping its meaning. The focus is one aspect of the target question and the full original question is scored as another reference. Use the same split and pointwise logits procedure as the archived Mixedbread experiments.

Freeze the current first four documents as the only choices. Keep the other six in order, and permit at most one swap with rank one. Use the same evidence prefix for every prompt, cutting it conservatively to fit the longest query and the interference note within 512 tokens. Cap the full question at the original first 192 tokens. Verify that the short views all pass without query truncation. The direct controls use the full or focused logits. The minimal-edit rule uses focused logit minus opposite-condition logit, and the paraphrase placebo uses focused logit minus same-meaning logit. Each policy adds the standardized signal to the standardized original rank discount over the four documents before deciding. The same action space and weight apply to all policies.

The distractor adds an explicitly unrelated archive maintenance date to each document. Its year is selected from four fixed dates using a hash of the document ID. Repeat the direct and opposite-condition scores on these passages. An additional policy keeps a swap only if its result is identical with and without the note. These extra arms test sensitivity to unrelated dates and require no relevance assumptions about those dates.

Hash the rankings before scoring with training qrels. Report selected-set and full-panel domain-macro nDCG@10, and gained and lost relevant first places. Require the minimal-edit rule to improve on the maintained order, focused scorer and paraphrase placebo in the pooled cohorts, in each of the 450, 242 and 191 selected subsets, and under each domain omission for transfer. These are reused training panels and a reviewed proof of concept. No official dev or test judgments enter the experiment.

Before rankings are inspected, also record two secondary policies that target tiny wording-sensitive responses. The scale control divides the change in margin by the larger of the focal-logit and contrast-logit standard deviations across the four documents. This avoids amplifying small responses to the unit variance of a much stronger focal signal. The paraphrase-adjusted policy further subtracts the absolute change in that same candidate-versus-incumbent margin under the synonymous edit. It uses that change as a per-comparison estimate of wording sensitivity and keeps the same scale and prior. These fixed policies share the main scorer's inputs and carry no fitted weight. They receive no separate transfer selection.

## Cross-model replay

After the fixed Mixedbread result, repeat the same six views, passages, candidate IDs, ranking rules, transfer criterion and evaluation with the local Qwen3-Reranker-0.6B checkpoint. Give both models the same recoded query text and the same evidence. Use Qwen's official instruction and yes-minus-no logits rather than saturated probabilities. This is a comparison across fixed scorers on the same 41 reviewed questions. It uses no new topic or label selection.

## Mixedbread outcome

| Rule | 41 selected topics, 10-domain macro | All 883 topics, 13-domain macro | First-place changes | Positive first places gained / lost |
| --- | ---: | ---: | ---: | ---: |
| Maintained rank | 0.36620 | 0.30827 | 0 | 0 / 0 |
| Direct full question | 0.38110 | 0.30920 | 8 | 1 / 2 |
| Direct focused question | 0.37022 | 0.30819 | 6 | 1 / 3 |
| Opposite time condition | 0.36120 | 0.30786 | 11 | 0 / 3 |
| Same-meaning edit | 0.37704 | 0.30892 | 7 | 1 / 4 |
| Direct focus with unrelated date | 0.37022 | 0.30819 | 6 | 1 / 3 |
| Opposite condition with unrelated date | 0.37456 | 0.30816 | 10 | 1 / 3 |
| Require the same contrast decision with the note | 0.36120 | 0.30786 | 8 | 0 / 3 |
| Opposite condition with controlled scale | 0.36476 | 0.30814 | 3 | 0 / 1 |
| Further adjust for synonymous wording | 0.36620 | 0.30827 | 1 | 0 / 0 |

The minimal time edit scores −0.00902 [−0.02123, +0.00319] versus direct focus and −0.01584 [−0.03966, +0.00827] versus the synonymous edit in the 41-topic subset. The full-question control has the highest point estimate. Its single helpful swap is on one of two workplace queries in the selected subset and has disproportionate weight in the ten-domain macro. The 883-topic effect for the full-question control is +0.00093.

The median standard deviation of the raw time contrast is 39.2% of the direct focused score's standard deviation across the same four documents. Scaling the difference to unit variance expands that smaller signal. Keeping the direct scale reduces swaps from 11 to 3. Factoring in synonymous edits reduces them to one, with the exact maintained nDCG on every query. The unrelated note changes the contrast winner on five selected queries. Agreement across the original and perturbed documents removes three swaps and retains all three observed harmful shifts.

In the conscription case (`politics/86870_982`), the question asks for a country other than Ukraine after World War II. The maintained first passage discusses several other countries. The promoted passage discusses Ukraine itself and scores higher on the after-minus-before contrast. The chronology signal is strong enough to promote a document that fails a second explicit condition. The case motivates checking the requested relation together with the entity and other constraints supported by the same passage. [MRAG](https://aclanthology.org/2025.findings-emnlp.167/) separately scores semantic and temporal relevance. The conscription error shows how the two signals can interact when promoting a document. The recently released [timeline-constrained retrieval work](https://arxiv.org/abs/2611.04343) uses known query events and compares ordered versus unconstrained sentence alignment. A comparable test for RETECO would apply the alignment to an identified clause and measure final ranking for natural multi-part questions.

On 19 of the 41 queries, positions two to four include a judged positive and rank one has none. Ideal swaps over the same four could add +0.17434 on the selected subset. The screen therefore has relevant alternatives despite its small size. Independent replay verifies every prompt's shared evidence, all rankings and nDCG, and that exactly nine evidence prefixes across eight queries were trimmed to the common budget. Mixedbread took 31.5 seconds to score 984 pairs. [Frozen ranks and raw logits](../results/analysis/minimal_time_head_883_20261129.json.gz)
## Qwen outcome

| Rule | 41 selected topics, 10-domain macro | All 883 topics, 13-domain macro | First-place changes | Positive first places gained / lost |
| --- | ---: | ---: | ---: | ---: |
| Maintained rank | 0.36620 | 0.30827 | 0 | 0 / 0 |
| Direct full question | 0.37977 | 0.30806 | 9 | 2 / 5 |
| Direct focused question | 0.37159 | 0.30831 | 7 | 2 / 3 |
| Opposite time condition | 0.38434 | 0.30813 | 15 | 1 / 3 |
| Same-meaning edit | 0.38118 | 0.30839 | 13 | 3 / 3 |
| Direct focus with unrelated date | 0.37629 | 0.30841 | 6 | 2 / 3 |
| Opposite condition with unrelated date | 0.39514 | 0.30833 | 14 | 2 / 3 |
| Require the same contrast decision with the note | 0.38578 | 0.30825 | 10 | 1 / 2 |
| Opposite condition with controlled scale | 0.36460 | 0.30816 | 1 | 0 / 1 |
| Further adjust for synonymous wording | 0.36620 | 0.30827 | 0 | 0 / 0 |

The Qwen time contrast gains +0.01814 over the maintained ranking on the selected set. It obtains the only positive edit on the sole genealogy topic, with a per-query gain of +0.22629. The effect is −0.00499 when genealogy is omitted and −0.00644 with equal weight per query. The matched selected-set time-versus-synonym contrast is +0.00317 [−0.01109, +0.01497]. The 883-topic result is −0.00014 relative to the maintained rank. The transfer criteria fail. Both scorers promote the same Ukraine passage for the conscription question.

The Qwen time contrast has a median standard deviation of 22.1% of the focal scores', and its note changes the winner on nine questions. The two bounded-scale methods reduce activity markedly for both scorers. The paraphrase adjustment leaves the original benchmark score on every query for both scorers. As a result, these counterfactual responses remain useful for diagnosing when a model changes its mind. To improve ranking, the case comparison points toward verifying what an evidence passage supports jointly, including the requested event, the temporal relation and any exclusions. The natural questions have official labels only for the original requests. Foil and note responses are perturbation diagnostics. The Qwen replay scores the same 984 pairs in 34.7 seconds. Independent replay verifies every ranking and score. [Qwen ranks, raw logits and matched comparisons](../results/analysis/minimal_time_head_qwen_883_20261129.json.gz)

## Reproduction

Build the three archived input caches as described in [the question-contrast replay](QUESTION_CONTRAST_HEAD_20261129.md#replay). Use the fixed [reviewed selection](../results/analysis/minimal_time_head_selection_20261129.json), pinned model paths, original training qrels and fresh output paths.

```text
python scripts/replay_minimal_time_head.py prepare --selection results/analysis/minimal_time_head_selection_20261129.json --bank inputs-450.json.gz inputs-242.json.gz inputs-191.json.gz --model models/mxbai-rerank-large-v1-98f6558 --score-inputs matched-inputs.json.gz --output fixed.json.gz
python scripts/eval_fifth_ranker.py score --inputs matched-inputs.json.gz --model models/mxbai-rerank-large-v1-98f6558 --batch-size 16 --output mixedbread.json.gz
python scripts/replay_minimal_time_head.py score-qwen --model models/qwen3-reranker-0.6b --query-tokenizer models/mxbai-rerank-large-v1-98f6558 --score-inputs matched-inputs.json.gz --output qwen.json.gz
python scripts/replay_minimal_time_head.py evaluate --fixed fixed.json.gz --scores mixedbread.json.gz --score-inputs matched-inputs.json.gz --data-root data/track1_tempo --output result.json.gz
```

Use the same evaluate command with the Qwen scores and a separate output path.
