# Test whether the requested event owns the time in natural RETECO evidence

RETECO Track 1a ranks documents for a complete temporal information need. A relevant document can support a required period as part of the answer. A date from another event is a poor substitute. The task reports domain-macro nDCG@10 as its primary retrieval measure. [Official task definition](https://datascienceuibk.github.io/RETECO/task.html) · [Official evaluation page](https://datascienceuibk.github.io/RETECO/)

The earlier project grid swapped dates on fictional events and tested unrelated notes on eleven real pairs. Other replays removed individual years or changed a query's before/after wording. This study holds the word multiset of authentic candidate text fixed and asks whether the score change caused by reassigning its years disappears when the question's temporal restriction is removed. It uses a sentence-order control that preserves the original event–year assignments. The same conditional score is tested on existing candidate lists. Related work models query intervals, semantic and temporal match, and ordered events. Our intervention isolates sensitivity to event–time assignment while retaining the words and years already present. [Earlier binding grid](TEMPORAL_DATE_BINDING_20261127.md) · [Date masking](DATE_ONLY_MASKING_20261127.md) · [Time query edits](MINIMAL_TIME_HEAD_20261129.md) · [Q-TIE](https://aclanthology.org/2026.emnlp-main.2611/) · [MRAG](https://aclanthology.org/2025.findings-emnlp.167/) · [Timeline-constrained retrieval](https://arxiv.org/abs/2611.04343)

## Fixed experiment and controls

Use the 883 previously archived training topics and their maintained top ten. Allow a single swap with the first document among the original first four. Select questions using only original text. Require an interrogative clause with a single recoverable year bound or year range. Recognize before, after, by, since, during, in, between and from–to variants as described in the implementation. Use the interrogative as the scoped question and remove just its temporal phrase for the unrestricted control. Keep all other words. On each candidate, look for a sentence that overlaps with the query's non-temporal content terms and contains a single year. Select the strongest overlap before checking the year value. Require a second sentence with less lexical overlap and a year on the other side of the query's constraint. Pairs of mutually self-contained sentences support the clearest reading, a property independently checked on a score-blind audit. This lexical selector is a proxy for identifying the requested event.

The label-free inventory found only eight topics with usable authentic year pairs. Before model scoring or evaluation labels, add a fixed diagnostic fallback when the main sentence is present and no second authentic sentence qualifies. Append an explicitly unrelated catalog entry with a year on the opposite side of the bound. Choose the closest year that switches the calendar check. Apply the same two exchanges to this pair of sentences and report it separately from fully authentic pairs. This reassignment edits both positions. The previous natural-passage probe changed only the unrelated note and preserved the target event's original date. [Earlier note control](TEMPORAL_DATE_BINDING_20261127.md#verified-source-passages)

Score the unpermuted excerpt, an excerpt with the two years exchanged, and an excerpt with the two complete sentences exchanged. Both edits keep the same word multiset. Whole-sentence exchange preserves the local time assignment. Score each under the scoped and unrestricted versions of the same interrogative. A within-document window is clipped once before generating all variants. Use original source text without any catalog note in the full-question scorer. Exclude an edit from a checkpoint's comparison if any of its six prompts would truncate one of the two selected sentences. Save token counts, the rank digest and the edit provenance. Keep qrels outside candidate assembly and scoring.

The conditional date contrast subtracts the unrestricted score difference from the scoped score difference. Apply the same arithmetic to the sentence-order control. This removes score sensitivity shared by the scoped and unrestricted prompts. Compare the sign of each signal against the direction expected from the selected target year. The automated direction is a heuristic on the broad set. Report the separately reviewed natural evidence subset for claims about which event owns the year.

In the ranking replay, keep the same four candidates, fixed rank prior, original full-question score, and edit budget. The direct control uses the full-question score. Each treatment adds its scoped year contrast, conditional year contrast, or conditional sentence-order contrast only for eligible excerpts. Divide corrections by the full-score spread over the four candidates and bound their absolute contribution to one standardized score unit. Use an explicit-year rule as a score-free structural control on the same span pairs. Measure unchanged-query domain-macro nDCG@10 against original training judgments, on the covered subset and all 883 topics. The full result retains ineligible topics. Examine relevant gains and harms and leave-one-domain-out changes. Timing counts actual evaluation passes, which include the matched controls. No tuning on official dev or test questions.

## Score-blind audit of the question's time phrase

Freeze one reviewer pass on the exact matches before reading model logits or qrels. Distinguish the period the answer must address, a tentative or counterfactual date premise the answer can verify, background context, and unresolved extraction. A period requested by the query can also be answered by a supported negative inference. For instance, the later establishment of a state can be evidence for whether it already existed at a stated date. A match to the selected calendar year alone cannot establish what the document entails.

For the follow-up screening experiment, show the original question and bracketed phrase to a frozen local Qwen2.5 1.5B Instruct checkpoint. Rotate the four answer labels and report the mean-logit classification and the cases assigned `scope` in all rotations. Permit the same conditional reranking correction only on those unanimous cases. If the gate closes, use the original experiment's direct-scoring control. Keep the two rerankers, spans, and final head-swap decision unchanged. A manual-scope gate evaluates the same decision with the reviewed question role as a privileged reference. Roles and article edits are exploratory diagnostics on these specific questions. The review uses the original question and the marked words before opening new model scores or qrels.

## Question copied into retrieved text

Some initially selected year spans contained an interrogative lifted from the input itself. This follow-up fixes a text-only rule before obtaining new model scores or comparing relevance. Among the original first four, find a sentence ending in a question mark with at least eight contiguous words from the original query that cover at least 60% of the sentence's words. Mask the matching span and pass the same shared excerpt and original full question to the same two scorers. The length control masks the nearest non-overlapping span with the same word count and without any shared eight-word sequence. Both use the same marker. Preserve the candidate set and use the same single swap with the first result. Calibration and the bounded correction match the date contrast. Questions without usable pairs keep the maintained order. Report nDCG against direct scoring and equal-length masking, as well as raw score changes on judged positives and benchmark zeros. This diagnostic grew out of the previous inspection and is evaluated separately.

## The date-layer tests on the maintained retrieval lists

The query parser activates on 49 of the 883 questions. Twenty-three have an eligible edit among the first four. Mixedbread scores 10 naturally occurring date pairs and 34 with the catalog control. Qwen scores 9 and 34 because one natural edit exceeds its 512-token budget. Both scorers preserve the selected sentences in all six compared prompts. Five edits from three queries meet the manual event-link criterion. Three of those edits come from one tree-felling question, with two closely related passages.

| Score for the first-place decision | Mixedbread, all 883 | Qwen, all 883 | Mixedbread, 23 eligible | Qwen, 23 eligible |
| --- | ---: | ---: | ---: | ---: |
| Maintained order | 0.30827 | 0.30827 | 0.40612 | 0.40612 |
| Direct full question | 0.30856 | 0.30845 | 0.41821 | 0.41435 |
| Direct plus scoped date contrast | 0.30863 | 0.30845 | 0.42090 | 0.41435 |
| Direct plus conditional date contrast | 0.30863 | 0.30845 | 0.42090 | 0.41435 |
| Direct plus conditional position control | 0.30856 | 0.30845 | 0.41821 | 0.41435 |
| Direct plus rule based on the selected year | 0.30856 | 0.30845 | 0.41821 | 0.41435 |

The conditional contrast adds **+0.000075** [0.00000, 0.000224] to Mixedbread over direct scoring and ties direct scoring query by query for Qwen. The sole gain over the stronger direct control is `history/69379_356`, the orange lily assault question. The selected date is 1688, the date of a separate event in a passage about the Order, while the question concerns an 1845 assault. The contrast promotes a useful background document on that query. The mechanism is consistent with finding useful context and the selected date does not describe the target assault. The extra gain vanishes after omitting History. The score-level parity of the scoped and conditional variants leaves the additional unrestricted passes without a demonstrated ranking benefit. [Mixedbread ranks and scores](../results/analysis/temporal_binding_mixedbread_20261129.json.gz) · [Qwen ranks and scores](../results/analysis/temporal_binding_qwen_20261129.json.gz)

| Direction agrees with the selected calendar interpretation | Mixedbread, scoped / conditional | Qwen, scoped / conditional |
| --- | ---: | ---: |
| Lexically selected edits | 23/44 · 28/44 | 27/43 · 26/43 |
| Naturally occurring pairs | 5/10 · 7/10 | 5/9 · 6/9 |
| Reviewed clear event-time links | 5/5 · 5/5 | 5/5 · 4/5 with one tie |

The event-aligned probe demonstrates the expected preference in those checked texts. The lexical selection admits many other cases. The conditional whole-sentence control also agrees with the heuristic on 24/44 Mixedbread and 20/43 Qwen edits. Score changes across the broad lexical population have both scope-related and input-position explanations. These are same-query perturbation results. Synthetic variants never receive official relevance labels.

## What the year is doing in the question

Of the 49 parsed questions, the review associates **33** marked phrases with the requested scope, **9** with a premise or claim that the answer can test, **5** with background, and **2** with ambiguous extraction. The v1.1 judgments give concrete reasons to preserve material outside a literal date match. In `hsm/18263_670`, the question presupposes that Becquerel discovered radioactivity in 1886 and a judged relevant document explains his experiments in 1896. Becquerel's lecture confirms that chronology. In `history/65653_514`, the matched 1934 date belongs to the example federal law. The question asks about whether federal law applied before Hawaii's admission to the Union. [Score-blind review](../results/analysis/temporal_role_review_20261129.json) · [Becquerel's Nobel lecture](https://www.nobelprize.org/uploads/2018/06/becquerel-lecture.pdf)

The local four-choice classifier agrees with the review on 30/49 questions, below the 33/49 accuracy of always assigning the majority role. It classifies seven of the nine premise cases as scope. Balanced recall is 0.2273. Only four questions receive unanimous `scope` decisions over the label rotations, including one reviewed premise. On Mixedbread, this rejects the one added positive date-contrast edit and returns the direct control's nDCG. The reviewed scope gate preserves that edit and ties the unhindered contrast on both scorers. [Role decisions, model scores and rank effects](../results/analysis/temporal_query_roles_20261129.json.gz)

The current first four allow a beneficial swap on **266 of 883** questions, worth an ideal **+0.07517** if labels choose the swap. The edit trigger reaches **8** of those opportunities with an all-query ideal gain of **+0.00132**. Restricting it to the reviewed scope cases leaves **+0.00068**. This measures the coverage of the rule under the existing candidate set, not the size of the temporal reasoning problem. A competition method needs to handle relative events, uncertain dates, and reasoning from a documented date to a negative answer, as well as direct date matching.

## Measured cost of the year and role experiments

Model-stage measurements use a laptop RTX 4060. One input is a scored query–document sequence or a role prompt, and multiple inputs can share a GPU forward. Peak memory is allocated PyTorch memory. These timings include tokenization and synchronized forwards. Model load, retrieval, and offline text construction are separate. The controls add passes used for evaluation. The table uses activated topics as its denominator. At an illustrative USD 1 per GPU-hour, the last column also gives the incremental dollar cost per 1,000 such topics. API charges are zero.

| Stage | Topics | Inputs / GPU forwards per topic | Input tokens/topic | Seconds/topic | Peak MiB | Topics/s | GPU-hours/1,000 active topics |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Mixedbread date contrasts | 23 | 15.48 / 4.83 | 3,892 | 0.846 | 1,129 | 1.18 | 0.2350 |
| Qwen3 0.6B date contrasts | 23 | 15.22 / 4.74 | 5,102 | 0.662 | 1,320 | 1.51 | 0.1838 |
| Qwen2.5 1.5B query role | 49 | 4.00 / 1.00 | 1,772 | 0.374 | 3,981 | 2.67 | 0.1040 |

## Result of the question-copy control

The matched rule activates on 44 questions across eight domains and edits 45 original candidates. One candidate is judged relevant and 44 are benchmark zeros. The quoted copy is a property of the text and can appear alongside an answer. We report the run metric and the raw score response separately.

| Bounded head change, equal domains | Mixedbread, 883 / 44 | Qwen, 883 / 44 |
| --- | ---: | ---: |
| Maintained order | 0.30827 / 0.26131 | 0.30827 / 0.26131 |
| Direct full question | 0.30899 / 0.27092 | 0.30827 / 0.26131 |
| Mask copied question | 0.30926 / 0.27481 | 0.30889 / 0.27910 |
| Mask same-length nearby span | 0.30926 / 0.27481 | 0.30827 / 0.26131 |

Mixedbread gains +0.000264 [0.00000, 0.000686] over direct scoring; the two affected query scores also improve under the neighboring mask. Qwen gains +0.000626 [0.00000, 0.001877] over both controls from the single Bitcoin key-prefix query `123252_15`. Removing Bitcoin makes the effect zero. The affected passage repeats the question and also contains an answer. The perturbation improves which judged document is first under this scorer. Among the 44 benchmark-zero edits, masking the copied words changes Qwen logits by −1.890 on average, compared with −0.068 for the same-length nearby mask. Mixedbread changes −0.544 and −0.284. This is a measurable score response to copying under the matched perturbation, with limited final rank changes in the sampled lists. [Mixedbread results](../results/analysis/question_echo_mixedbread_20261129.json.gz) · [Qwen results](../results/analysis/question_echo_qwen_20261129.json.gz)

| Model stage on the 44 active topics | Inputs / forwards per topic | Tokens/topic | Seconds/topic | Peak MiB | Topics/s | GPU-hours/1,000 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Mixedbread copy controls | 6.05 / 2.02 | 2,055 | 0.379 | 1,130 | 2.64 | 0.1052 |
| Qwen copy controls | 6.05 / 2.02 | 2,345 | 0.290 | 1,242 | 3.44 | 0.0806 |

## Implications for the RETECO system paper

The new evidence distinguishes a period necessary to the answer, a date the answer is asked to verify, and a date the source simply repeats or uses for context. These have different implications for the same candidate. The experiment also distinguishes a reranker's sensitivity to an edited time from a correct promotion on the original question. The main training-side gain in the year test comes from an auxiliary historical context passage, and the copied-question control improves only three query–scorer outcomes beyond direct scoring. The promising method question is how to verify the event and temporal relation supported by a candidate while retaining direct disconfirmation and useful contextual evidence. Relative temporal anchors offer a broader target than the process used here, which activates only on literal year bounds.

## Reproduction

Build the three native input caches from the previously archived fifth-ranker preparation. All five panels and original ten-document rankings are included. Run the scoring stages with the local checkpoints and new output paths. The scoring commands read only original query and candidate text. Evaluation uses official train qrels. [Native cache preparation](FIFTH_RANKER_20261127.md)

```text
python scripts/replay_temporal_binding.py prepare --inputs inputs-450.json.gz inputs-242.json.gz inputs-191.json.gz --output fixed.json.gz
python scripts/replay_temporal_binding.py score --prepared fixed.json.gz --kind mixedbread --model models/mxbai-rerank-large-v1-98f6558 --output mixedbread.json.gz
python scripts/replay_temporal_binding.py evaluate --prepared fixed.json.gz --scores mixedbread.json.gz --review results/analysis/temporal_role_review_20261129.json --data data/track1_tempo --output mixedbread-results.json.gz
python scripts/replay_query_temporal_roles.py score --prepared fixed.json.gz --inputs inputs-450.json.gz inputs-242.json.gz inputs-191.json.gz --model models/qwen --output role-logits.json.gz
python scripts/replay_query_temporal_roles.py evaluate --prepared fixed.json.gz --roles role-logits.json.gz --review results/analysis/temporal_role_review_20261129.json --ranks mixedbread-results.json.gz qwen-results.json.gz --data data/track1_tempo --output role-results.json.gz
python scripts/replay_question_echo.py score --inputs inputs-450.json.gz inputs-242.json.gz inputs-191.json.gz --kind mixedbread --model models/mxbai-rerank-large-v1-98f6558 --output echo-scores.json.gz
python scripts/replay_question_echo.py evaluate --scores echo-scores.json.gz --data data/track1_tempo --output echo-results.json.gz
```

Repeat date scoring, evaluation and the copy replay with `--kind qwen` and the Qwen3-Reranker-0.6B checkpoint. The automatic role run used the local Qwen2.5-1.5B Instruct path named `qwen`. The original edited text is reconstructed from the offsets and its hash, and is absent from the published score files.
