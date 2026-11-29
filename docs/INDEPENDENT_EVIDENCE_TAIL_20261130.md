# Independent evidence scores for a rank-ten exchange

An earlier RETECO replay found that the best of nine retained documents could absorb almost all of a candidate's advantage on an inferred requirement. On the separate VitaminC source-choice diagnostic, judging each source independently made evidence selection more stable across presentation layouts. This replay tests the resulting edit on the actual RETECO candidate lists. It also checks where the ability to recognize an unseen requirement stops being useful for nDCG@10. [Earlier RETECO replay](LIST_CONDITIONED_EVIDENCE_ADMISSION_20261128.md) · [Independent VitaminC diagnostic](REVISION_EVIDENCE_AND_PRESENTATION_20261130.md)

The three disjoint panels come from the official training side. The 450-question panel fits the exchange model, with the target question's entire domain excluded. The 242- and 191-question panels were used in earlier work and serve here as fixed assessments of the newly registered rule. The 450 and 242 use the original four-ranker union. The 191 paired the original ten with the union of three frozen earlier contrastive admission lists. The candidate IDs, existing order and first nine ranks are fixed. Each method can make at most one exchange and includes questions without a candidate in the panel score. Official development remains the reference for the competition system at **0.40674**. [Original protocol](https://github.com/WisdomJonothan/20261108/blob/9cea6b8320971e2b0e921eb3841c05a40543f3f1/docs/TAIL_PROOF_PROTOCOL_20261130.md) · [Reserve correction and secondary control registered before grading](https://github.com/WisdomJonothan/20261108/blob/825e74dbf6580d7ae00d91fa4c92cdd05b8e6944/docs/TAIL_PROOF_RESERVE_AMENDMENT_20261130.md) · [Official evaluation](https://datascienceuibk.github.io/RETECO/evaluation.html)

The scoring bank uses frozen Qwen3-Reranker-0.6B and one excerpt per input. A direct comparison uses the margin from the full question. The learned arms share the same full-question margin difference and archived shortlist vote difference. Their extra signal is the mean difference on literal requests, the change in the maximum evidence score after allowing the head to satisfy each request, or the literal difference attenuated by a calibrated head score. The calibration uses the empirical distribution of the best retained scores on fitting queries with zero judged relevant documents in the first nine. A retained maximum attenuates the evidence signal only above the 90th percentile of that reference distribution. The fitted target is the exact nDCG change for each possible exchange. Within a domain, each question gets equal weight before dividing by its number of proposals. Ridge regularization is fixed at 10 after scaling the input features. All methods use the same candidate pool and bank of scores. [Qwen model and prompt template](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B)

Work on xQuAD and joint passage ranking already establishes the value of novelty and set coverage for diversification and multi-answer retrieval. Here the retained list and possible actions are fixed. The intervention measures how uncertainty about coverage of a single request changes a document-relevance decision, with the marginal nDCG contribution and remaining candidate supply measured separately. [xQuAD](https://eprints.gla.ac.uk/44363/) · [Joint Passage Ranking](https://aclanthology.org/2021.emnlp-main.560/)

## Ranking results

| Domain-macro nDCG@10 | Fitting 450, leave-one-domain-out | Assessment 242, 13 domains | Assessment 191, 8 domains |
| --- | ---: | ---: | ---: |
| Maintained rank | 0.31347 | 0.27935 | 0.28212 |
| Raw whole-question margin | 0.31241 | 0.27880 | 0.28108 |
| Learned whole-question margin and vote count | 0.31213 | 0.27840 | 0.27977 |
| Add literal requirement scores | 0.31154 | 0.27924 | 0.27977 |
| Adjust those scores by the highest retained evidence score | 0.31190 | 0.27841 | 0.27893 |
| Adjust those scores by the calibrated retained maximum | 0.31184 | 0.27957 | 0.27920 |
| Ideal single exchange at rank ten | 0.32608 | 0.29208 | 0.28985 |

The calibrated exchange changes nDCG by **+0.00023** [−0.00252, +0.00313] and **−0.00292** [−0.00637, +0.00021] against the maintained rank. The incremental changes against the matched literal requirements arm are +0.00033 [−0.00100, +0.00204] and −0.00057 [−0.00170, 0.00000]. The preregistered transfer gate fails. The calibrated rule exchanges 123 and 190 documents. Its beneficial and harmful counts are 9 versus 8 and 3 versus 8. The corresponding gains and losses of annotated steps are 4 versus 4 and 4 versus 6. All confidence intervals resample queries within domains at fixed equal domain weights. The vendored organizer scorer independently reproduces every archived baseline and the panel means of all run arms and oracles.

Of 49 beneficial opportunities across the two assessments, 17 have a positive isolated evidence difference. Of 81 harmful opportunities, 17 also have a positive isolated evidence difference. Allowing the best retained result to satisfy the request suppresses all 34 differences. The empirical calibration restores both sets of 17. This explains why restoring candidate evidence scores by itself gives little help with the exchange decision. The empirical calibration uses the absence of a judged relevant head document as a reference. The official step diagnostic below uses annotations for the exact requirement.

## Score available through larger edits

| qrel oracle on the same lists | Fitting 450 | Assessment 242 | Assessment 191 |
| --- | ---: | ---: | ---: |
| One exchange at rank ten | 0.32608 | 0.29208 | 0.28985 |
| One exchange in the best slot | 0.35562 | 0.31998 | 0.30791 |
| Reorder the maintained ten documents | 0.47295 | 0.41396 | 0.42047 |
| Rank every available candidate | 0.50540 | 0.45186 | 0.44271 |

Rank-ten access permits at most +0.01274 and +0.00773 on the two assessments. Reordering the same ten permits +0.13461 and +0.13835. Those values account for 78% and 86% of the gap from the maintained rank to ideal ordering of the whole archived union. Higher-ranked document placement deserves priority over another rank-ten admission rule. The remaining membership gap is +0.03791 and +0.02225 after optimal ordering of the initial ten. These are exact qrel-conditioned ceilings for the archived IDs.

## Document visibility at a fixed token budget

The original cap leaves zero excerpt tokens visible in **508 of 11,867** full-question prompts and 51 of 21,262 focused prompts. The registered secondary check crops the full question on 94 topics using the first and last 192 question tokens and leaves the input limit and evidence scores fixed. This eliminates all 508 empty full-question document views with the same 1,299 rescores. Across those affected inputs, the amount of visible source text increases from 73,193 to 205,215 tokens out of 309,201. Total tokens in the resulting merged bank change from 12,366,720 to 12,343,284.

The budget change shifts the calibrated result by −0.00009 [−0.00028, 0.00000] on the 242 and −0.00028 [−0.00170, +0.00085] on the 191. The primary conclusion survives the added source visibility. This fixed head-and-tail crop also removes middle query text, so its outcome evaluates that joint budget policy.

## Step-conditioned diagnostic

The 57 uncovered official steps across 49 questions all have a supporting outside candidate with a possible positive rank-ten nDCG change. The first two rows use the existing scoring bank. In the three authored-step arms, the step text is given to the judge as a diagnostic. The last two arms select content from the same 112-word windows using either the original question or the exact step's terms. Each number counts steps. The final column requires the same correct candidate to beat both the tenth result and the first nine.

| Scoring input | Best offer supports the step | Supporting winner beats rank ten | Supporting winner beats all ten |
| --- | ---: | ---: | ---: |
| Existing whole question | 17 | 12 | 1 |
| Existing closest literal request | 24 | 17 | 2 |
| Authored step with archived excerpts | 23 | 20 | 9 |
| Authored step with whole-question-selected window | 25 | 20 | 7 |
| Authored step with step-selected window | 24 | 20 | 7 |

The exact step instruction improves the correct candidate's relative score against the retained top ten on the archived excerpts. Among 20 supporting winners that beat rank ten, 11 still score below or tie the maximum in the protected first nine. The ranked head has no documented supporter of the chosen step by construction. The one-window comparison gives the same 20 successful comparisons against rank ten whichever text selects the excerpt. Together, these tests locate a difficulty at separating specific evidence from the strong retained documents' scores, even given the intended requirement.

## Throughput and cost

| Successful scoring stage | Unique questions | Model inputs per question | Prompt tokens per question | Amortized seconds per question | Inputs per second | Peak allocated MiB | GPU-hours per thousand questions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Main shared score bank | 883 | 37.52 | 14,005 | 1.780 | 21.08 | 3,307 | 0.471 |
| Whole-question budget sensitivity | 94 | 13.82 | 8,540 | 1.283 | 10.77 | 3,307 | 0.346 |
| Authored step window diagnostic | 49 | 48.00 | 12,575 | 1.121 | 42.83 | 1,716 | 0.299 |

The RTX 4060 Laptop GPU used FP16, a 24-input batch and a 640-token limit. The main score bank processes 33,129 document inputs in 1,381 forward batches, with 12,366,720 prompt tokens and zero generated tokens. It processes 0.562 questions per second at the batch workload. It uses 3,307 MiB peak allocated and 4,862 MiB peak reserved. The per-question latency amortizes tokenization and scoring across the workload. Loading the model takes 33.0 seconds across the two successful main passes. The four learned rules take 1.18 seconds in total to apply to the 883 cached questions after fitting. Measured scoring costs cover the successful runs. An initial pass was stopped after allocator caching caused a slowdown, and inactive caches were reclaimed in the subsequent runs. The step diagnostic timing covers its three scoring layouts and uses the 49 distinct source questions as the denominator.

## Reproduction

Use the three archived `fifth-ranker-{450,242,191}-inputs-20261127.json.gz` files as described in the [fifth-ranker evaluation](FIFTH_RANKER_20261127.md). The archive SHA-256 values are in the protocol. The SHA-256 of the local Qwen3-Reranker-0.6B weight file is 27cd75a405b9c1b46b59abfd88aaa209e6fed2a1972cde9b70e7659537c5e65b. Use the official training data directory. The published summary includes frozen input and ranking fingerprints, timing, arm-by-domain differences and aggregate step outcomes. [Aggregate result](../results/analysis/independent_evidence_tail_20261130.json)

~~~sh
python scripts/replay_independent_evidence_tail.py score --archive-dir tmp --checkpoint models/qwen3-reranker-0.6b --pilot-only --output first-two-scores.json.gz
python scripts/replay_independent_evidence_tail.py score --archive-dir tmp --checkpoint models/qwen3-reranker-0.6b --base-scores first-two-scores.json.gz --reserve-offers tmp/contrast-admission-191-inputs-20261128.json.gz --output independent-scores.json.gz
python scripts/replay_independent_evidence_tail.py rank --scores independent-scores.json.gz --data data/track1_tempo --output independent-ranks.json.gz
python scripts/replay_independent_evidence_tail.py grade --ranks independent-ranks.json.gz --data data/track1_tempo --output independent-primary.json
python scripts/verify_tail_replay.py --ranks independent-ranks.json.gz --summary independent-primary.json --data data/track1_tempo
python scripts/balance_tail_prompt_budget.py --archive-dir tmp --reserve-offers tmp/contrast-admission-191-inputs-20261128.json.gz --checkpoint models/qwen3-reranker-0.6b --scores independent-scores.json.gz --output balanced-scores.json.gz
python scripts/replay_independent_evidence_tail.py rank --scores balanced-scores.json.gz --data data/track1_tempo --output balanced-ranks.json.gz
python scripts/replay_independent_evidence_tail.py grade --ranks balanced-ranks.json.gz --reference-ranks independent-ranks.json.gz --data data/track1_tempo --output independent-budget.json
python scripts/verify_tail_replay.py --ranks balanced-ranks.json.gz --summary independent-budget.json --data data/track1_tempo
python scripts/audit_tail_evidence_windows.py --archive-dir tmp --reserve-offers tmp/contrast-admission-191-inputs-20261128.json.gz --checkpoint models/qwen3-reranker-0.6b --scores independent-scores.json.gz --ranks independent-ranks.json.gz --data data/track1_tempo --output independent-steps.json
~~~
