# Rank the same evidence against competing questions

A near-topic passage can score well for a complex question and a different question about the same subject. The hypothesis is that choosing which question the evidence discriminates between supplies information about the first position. The intervention keeps the full candidate evidence fixed and changes which question it is asked to answer. The incremental signal is relative to a confusable question from the same corpus domain.

## Protocol fixed before grading

Use the three archived panels of 186, 155 and 109 for discovery. The four possible first places are already in the maintained ranks one to four. Preserve membership and all other positions except for one exchange with the first document. All distant and near question choices use only text. Build a TF-IDF word unigram and bigram index per domain on the question texts in the five archived training panels. For each target, identify same-domain questions from a different panel and a different source question ID. Pick the highest cosine match. The distant control picks from the lower half of similarities, matching the nearest question's word count as closely as possible. Identical text or no strictly different similarities leaves the direct decision in both contrast arms. Both controls use the same four candidate excerpts, originally selected for the target question, and the same frozen Mixedbread checkpoint and 512-token pair format. Use the cached first-192-token direct logits for the original full question.

For challenger $x$ and incumbent $h$, a comparison with foil $f$ uses the difference of two margins, $[s(q,x)-s(q,h)]-[s(f,x)-s(f,h)]$. An additive per-document logit offset cancels in this quantity. This cancellation need not hold for interactive changes in the scorer. Neither the near nor the distant question defines a relevance label for the candidate. Under each policy, choose the best head document using the standardized relevance signal plus the standardized current rank discount. Standardize each signal over the same four documents. The direct relevance signal is its target logit, and each contrast arm uses its target logit minus its foil logit. Keep the original first document if the adjusted score ties. Swap only positions one and the winner's current position.

Fingerprint the proposed rankings before loading training labels. Report domain-macro nDCG@10 and newly gained or lost positive first places. Require positive head-correction results over the maintained order, the direct scoring control and the equal-compute distant control on the pooled 450, under each domain omission, and on each of the three discovery panels. A passing near-foil policy receives one matched comparison on the 242 panel. Question texts from other panels may participate as foil inputs, with their relevance labels kept outside all policies. These archived groups have had previous project exposure. No official dev or test labels enter the experiment.

## Retrieval result on 450 training topics

| First-place rule | 13-domain macro nDCG@10 | Swaps | Relevant first places gained / lost |
| --- | ---: | ---: | ---: |
| Maintained ranking | 0.31347 | 0 | 0 / 0 |
| Direct score | 0.31267 | 112 | 19 / 16 |
| Nearby question | 0.31222 | 94 | 18 / 17 |
| Distant same-domain question | 0.31122 | 101 | 19 / 19 |

The near question improves over the budget-matched distant question by +0.00099 [−0.00350, +0.00547]. It loses −0.00046 against the direct control and −0.00125 against the maintained ranking. The near rule stops at the discovery stage. The near question changes the chosen first document relative to direct scoring on 99 topics. In 19 of these disagreements only the contrast-selected document is a judged positive. In 21 only the direct scorer selects a judged positive. The median TF-IDF similarities to the near and distant questions are 0.0497 and 0.0023. Six topics lack eligible foils. There are 444 active topics and 3,552 additional scored pairs, which take about 147 seconds of inference. [Frozen rankings, foil IDs and logits](../results/analysis/question_contrast_head_450_20261129.json.gz)

Changing the question can also change how much of an excerpt fits the token budget. On the 367 active topics where all four complete excerpts fit for all three questions, the maintained ranking scores 0.31432, direct scoring 0.31607, the near contrast 0.31524 and the distant contrast 0.31324. The near contrast again trails the direct scorer. [Full-excerpt sensitivity check](../results/analysis/question_contrast_head_visibility_20261129.json.gz)

An independent replay recalculates all output lists and nDCG values, checks that every result uses the same ten documents, and verifies top-one gains and losses. The replay finds 136 questions where a judged positive in positions two through four could replace a benchmark-zero first document. A label-assisted ideal swap among the same documents reaches 0.38888, a ceiling of +0.07541 from the maintained ranking.

## Controlled changes to the time condition

The nearby question control changes the subject and request to varying degrees. The prior [matched temporal questions](TEMPORAL_QUERY_CONTRAST_20261125.md) change only the requested time, with edited wording and document assignments reviewed ahead of that earlier scoring. Replaying their stored scores tests whether the two documented passages can be *assigned* to the two time questions even when one passage wins both independent rankings. The matched assignment wins if the sum of the two diagonal scores exceeds the sum of the off-diagonal scores. This is the same difference of margins used in the new ranking policy. Assignment has a different success criterion from independently choosing the right document for both questions. Count each pair once and retain ties and wrong assignments.

| Scorer on 11 reviewed source pairs | Both independent choices right | Correct paired assignment | Wrong paired assignment |
| --- | ---: | ---: | ---: |
| Token overlap | 0 | 0 (11 ties) | 0 |
| Base BGE | 2 | 8 | 3 |
| Task-fine-tuned BGE | 1 | 8 | 3 |
| Qwen3-Reranker-0.6B | 2 | 9 | 2 |
| Qwen3-4B Instruct, log odds | 10 | 11 | 0 |

For the Scottish birth-record question, the fine-tuned BGE prefers the civil-record document for both years. Its advantage over the parish-register passage is 1.269 logits for the 1840 question and 1.451 for the 1860 question. The model moves the relative score in the expected direction while preserving the same document at rank one. This provides a way to measure sensitivity that the final placement hides.

The [matched event-date grid](TEMPORAL_DATE_BINDING_20261127.md) pairs before/after variants for one target at a time. With both dates visible, Qwen3-0.6B makes 143 correct assignments out of 144 and base BGE makes 128. Removing the unrelated event's date yields 144 correct assignments for each scorer. Removing the target event's date produces 140 wrong assignments for Qwen3-0.6B and 139 for base BGE. The template families repeat across the grid. These controls show that a strong relative response can also follow the wrong event. [Paired assignments, including hidden-date controls](../results/analysis/question_contrast_temporal_assignment_20261129.json.gz)

[MenatQA](https://aclanthology.org/2023.findings-emnlp.100/) uses scope, order and counterfactual edits to test temporal QA. [Q-TIE](https://aclanthology.org/2026.emnlp-main.2611/) extracts a query's temporal interval and supplies it as a ranking signal. [UPR](https://aclanthology.org/2022.emnlp-main.249/) scores the likelihood of the target question conditioned on the passage. The direction here uses reranker score changes under a matched alternative condition to measure which relationship makes a passage win. A downstream trial should keep the event and task fixed, verify that the question edit switches only the named relation, and test that the ranking signal survives interference from an unrelated event date. Evaluation should use both paired choices on held-out evidence and final nDCG for the unchanged natural query. The archived controlled pairs are a diagnostic and the nearest-question replay is a failed ranking screen. Neither uses official dev or test judgments.

## Replay

Recreate the three pinned input caches for 450, 242 and 191 questions using the [fifth-ranker preparation](FIFTH_RANKER_20261127.md#replay). The 450 also need the pinned standard logits with its original first-192-token truncation. Use fresh output paths.

```text
python scripts/replay_question_contrast_head.py prepare --bank inputs-450.json.gz inputs-242.json.gz inputs-191.json.gz --panels initial-186 confirm-155 reserve-109 --score-inputs contrast-inputs.json.gz --output fixed.json.gz
python scripts/eval_fifth_ranker.py score --inputs contrast-inputs.json.gz --model models/mxbai-rerank-large-v1-98f6558 --batch-size 16 --output contrast-scores.json.gz
python scripts/replay_question_contrast_head.py evaluate --fixed fixed.json.gz --scores contrast-scores.json.gz --score-inputs contrast-inputs.json.gz --originals original-450-scores.json.gz --data-root data/track1_tempo --output result.json.gz
python scripts/replay_question_contrast_head.py visibility --report result.json.gz --target-inputs inputs-450.json.gz --score-inputs contrast-inputs.json.gz --model models/mxbai-rerank-large-v1-98f6558 --output visibility.json.gz
```

Use the assignment subcommand with the three source-pair score files (BGE, Qwen and Qwen 4B pointwise log odds) and both matched event-date score files listed in the paired assignment artifact.
