# Compare newcomers and shared candidates at a five-document reading budget

Freeze the earlier slot-RRF ten in best-source order, the same 100 candidates and rank ten as the only eligible victim. A newcomer is present only in the alternate-query pool. A shared candidate was also retrievable using the original query. Only outsiders can enter. The reference slate takes four newcomers where possible. The mixed slate takes two newcomers and two shared outsiders. Within each provenance, nominate by alternating the archived cross-encoder rank and best retrieval rank starting with the cross-encoder, skipping duplicates. Honor the requested counts when available and fill shortfalls from the other provenance in the same order. Count the shortfalls. Four challengers and the one original incumbent are read in both policies on every query. This controls total reads while testing whether earlier plans searched too narrow a pool of possible entrants.

Reuse BGE rank as the cached decision baseline. Use the separately pinned Yuanbao-Reranker-0.6B for one new independent relevance read of each selected document, using the complete query and the existing dispersed 112-word excerpt selector. Use the same instruction and text for both shortlists. The shared physical scoring job deduplicates identical query–document inputs. Report the logical five inputs per policy and the actual calls, tokens, synchronized scoring seconds, wall time, batches, and peak allocated and reserved memory.

An input-length preflight found a BRIGHT robotics question whose query alone occupies 7,227 tokens. Use the checkpoint's native context and score any input longer than 4,096 tokens by itself. Ordinary batches retain their sequence order and size except where a long input has been separated. The completed original batches are reusable under their verified scorer hash. This adjustment preserves the same full query and selected excerpts, and was made before inspecting reader logits or ranking results.

For each shortlist compare choosing a challenger by the highest existing BGE rank or the highest new score. At fixed edits, use the same questions as the previous displacement policy and always replace rank ten. At allocated edits, compare the best challenger to that incumbent using the log-rank gap for BGE or the yes-minus-no score gap for Yuanbao. Spend the previous policy's number of edits in each domain. Also calculate the label-guided gain at exactly that quota for each slate and for all outsiders. Freeze the slate before any annotation joins, and all scored decisions before grading. Keep the 1,022 native TRAIN and 1,384 independent BRIGHT queries separate, including the previously recorded overlap sensitivity on the fixed-mask BRIGHT comparison. Both evaluation rosters have research exposure. Official dev and test stay outside the study.

The primary model comparison is the allocated Yuanbao arm against allocated BGE on the identical mixed slate. Advance only if native improvement reaches +.002 with a positive lower shared-support bound and independent BRIGHT improves over both its matched BGE policy and original ten. Compare mixed versus newcomer-only using the same reader and the ideal matched-budget limits. Report the discounted contributions of relevant entrants and displaced incumbents by provenance, including harm from equal-count mandatory edits.

The native half may be published once all thirteen native domains and their decisions are frozen. The independent run continues with the same immutable candidate and decision rules, even if the native gate fails. The final merge verifies the native replay against the separate output.

After predictions are frozen, audit steps on native queries with positive step annotations. Hold the first nine documents fixed and count which steps the last-place document uniquely supplies. Report newly covered and lost steps and equal-domain coverage. These secondary measures use the organizer's released step judgments.

On the frozen slates, compute the best fixed-quota nDCG gain among replacements that preserve every annotated step uniquely supported by the incumbent. Treat a query with no such released step as unrestricted for this diagnostic. Record queries on the historical fixed mask with no feasible step-preserving candidate. Step labels are used exclusively for the two coverage diagnostics.

## Frozen slate and step-retention limits

| Panel | Queries with a useful newcomer-priority candidate | Queries with a useful mixed-slate candidate | Newcomer-priority oracle with reallocation | Mixed oracle with reallocation | All 90 outsiders with reallocation |
| --- | ---: | ---: | ---: | ---: | ---: |
| RETECO TRAIN 1,022 | 47 | 134 | +.00563 | +.01372 | +.04113 |
| Independent BRIGHT 1,384 | 41 | 121 | +.00299 | +.00961 | +.04026 |

These gains are above the unchanged ten at exactly the archived domain edit budgets, 264 native and 355 independent. With the original edited questions fixed, the mixed-slate effects are **+.00297** and **+.00171**. The larger values with reallocation identify the available candidates and the choice of questions as separate parts of the opportunity. Every shortlist contains four outsiders. One native newcomer-priority list uses a shared outsider because only three newcomers are available. The two logical five-document lists share the incumbent and normally two challengers. Their union contains 7,153 native and 9,688 independent query–document inputs.

The ideal equal-budget ranking gains on RETECO are identical when every existing uniquely covered step must be preserved. The archived fixed mask includes **four** questions with no safe replacement, even among all 90 outsiders. Reallocating the edits in the same domains makes the full quota feasible and preserves the relevance optimum. This establishes compatibility of the two objectives in these fixed pools under label-guided selection. Actual reader outcomes are evaluated separately.

[Frozen slate manifest](../results/analysis/cutoff_provenance_reader_lock_20261212.json.gz) · [Equal-quota nDCG limits](../results/analysis/cutoff_provenance_reader_oracle_20261212.json.gz) · [Step-preserving limits](../results/analysis/cutoff_provenance_reader_step_oracle_20261212.json.gz)

## Measured results on all thirteen native domains

| Slate and decision | BGE nDCG@10 | Yuanbao nDCG@10 | Yuanbao relevant entries / losses |
| --- | ---: | ---: | ---: |
| Newcomer-priority, fixed queries | .23607 | .23607 | 9 / 9 |
| Mixed sources, fixed queries | .23560 | .23583 | 12 / 9 |
| Newcomer-priority, reallocated queries | .23707 | .23551 | 9 / 6 |
| Mixed sources, reallocated queries | .23764 | .23756 | 26 / 9 |

Relative to newcomer priority, the mixed roster improves reallocated Yuanbao nDCG@10 by **+.00205**, with shared-support 95% interval **[+.00056, +.00381]**. The minimum point gain after omitting a domain is **+.00162**. With mixed candidates held fixed, Yuanbao changes nDCG@10 by **−.00007 [−.00250, +.00216]** against BGE. Its three additional labeled entrants raise the discounted entry contribution by **.00087**. A different set of nine lost documents raises the discounted loss by **.00094**, with the largest differences in Workplace and Politics. Against the unchanged ten, mixed Yuanbao gives **+.00138 [−.00076, +.00345]**. This is evidence for the choice of candidates in the reallocation setting. The primary reader comparison misses the registered criterion. BRIGHT is scored with the frozen method separately.

Among the **957** native topics with released positive step judgments, mixed Yuanbao adds **25** and loses **7** previously covered steps, increasing equal-domain step coverage by **.00638**. Mixed BGE adds **13** and loses **8**. The extra steps accompany higher discounted entries and a comparable primary nDCG score. The released step audit only counts steps supported by the chosen top ten. An independent implementation reproduced all **9,198** per-query nDCG scores using pytrec_eval.

At the same edit quota, mixed versus newcomer-priority Yuanbao increases equal-domain coverage by **+.00647** [+.00138, +.01268]. Mixed Yuanbao versus mixed BGE increases coverage by **+.00282** [−.00395, +.00978]. Of the 25 newly covered steps in the mixed Yuanbao arm, 23 come from documents the original retriever already had in its hundred candidates and two from newcomers. This distinguishes evidence already available to the ranker from evidence recovered by expanding retrieval. [Shared-support coverage intervals](../results/analysis/cutoff_provenance_reader_native_step_uncertainty_20261212.json.gz)

The native measurement used **7,153** deduplicated model inputs, **4,411,555** prompt tokens, and **304** batches. Synchronized scoring took **1,047.96 seconds**, **1.025 seconds per native query**, or **.975 queries per scoring second**. The physical input union averages **7.00 calls and 4,317 tokens per question**. The two separate logical policies each use five calls and average **3,099** or **3,069** tokens. Peak CUDA allocation was **4.03 GiB** and peak CUDA reservation was **8.74 GiB** on Windows. The native physical comparison took **.285 scoring hours per thousand questions**, with zero API charges and zero generated tokens. The reserved counter can exceed the card's dedicated memory under Windows GPU memory management. The stage clocks include tokenization and synchronized forwards.

[Native score bank](../results/analysis/cutoff_provenance_reader_native_measurement_20261212.json.gz) · [Native frozen predictions](../results/analysis/cutoff_provenance_reader_native_predictions_20261212.json.gz) · [Native outcomes, step coverage and paired intervals](../results/analysis/cutoff_provenance_reader_native_results_20261212.json.gz)

## Input padding with the same full text

Re-tokenizing the complete frozen workload verifies **16,841** inputs and **9,067,100** nonpadding tokens. The token totals and batch counts agree exactly with all completed domain checkpoints. With the current contiguous schedule, the inputs occupy **16,026,514** padded token positions. Grouping the same inputs by length within each domain at the same batch cap, while keeping the 23 exceptional long inputs in their own batches, uses **9,451,075** padded positions, **41.03%** fewer. History alone goes from **4,533,918** to **2,480,988** padded positions. Robotics goes from **1,128,223** to **621,192**. The full text, document IDs, model and valid token counts remain identical in these two schedules.

These figures describe the input shapes from a **74.79-second CPU audit**. The original GPU attempt used contiguous order. Before interpreting the projection as a speedup, compare actual latency, logits and selected rank-ten swaps on identical inputs. A change in batch shape can change low-level numerical outputs. [Padding by domain](../results/analysis/cutoff_provenance_reader_padding_20261212.json.gz)

The contiguous reader subsequently exited while processing Robotics. We retain the 1,022 native and 423 independent scores written before that exit. For unfinished domains, the recovery runner keeps the full inputs, weights, and scoring instruction and groups prompts by length with a 6,144 padded-token batch budget. A long prompt above 4,096 tokens receives its own batch. It writes a checkpoint after every batch and restores the original query–document order before ranking. The local volume filled during recovery, so the verified staging files were relocated to another volume. The final restart also releases unused CUDA cache when reservation exceeds 4 GiB. It reuses prior batch checkpoints only when their scorer code, model and exact token batch match. Candidate slates and evaluation rules were frozen before these changes. Costs for completed output will be reported by scoring schedule. The unfinished earlier attempts consumed compute outside that ledger.

## Reproduction

Use the native and BRIGHT archives from the earlier displacement experiment. The private fixture directory receives only the corpus records needed for the two slates. Its hash and the hashes of the staged corpus files bind the local inputs. BRIGHT judging uses the same original Parquet release and PyArrow-compatible environment as the displacement experiment.

~~~bash
python scripts/score_cutoff_provenance_reader.py freeze \
  --native-source results/analysis/source_rank_fusion_confirmation_predictions_20261212.json.gz \
  --bright-source results/analysis/bright_source_rank_fusion_predictions_20261212.json.gz \
  --previous results/analysis/novel_admission_calibration_predictions_20261212.json.gz \
  --native-work "$SOURCE_RANK_WORK" --bright-work "$BRIGHT_WORK" --native-data "$RETECO_DATA" \
  --fixture "$WORK/reading.private.json.gz" --output "$WORK/slates.json.gz"
python scripts/score_cutoff_provenance_reader.py measure --lock "$WORK/slates.json.gz" \
  --fixture "$WORK/reading.private.json.gz" --model "$YUANBAO" \
  --checkpoint "$WORK/checkpoints" --output "$WORK/measured.json.gz"
python scripts/eval_cutoff_provenance_reader.py freeze --lock "$WORK/slates.json.gz" \
  --measured "$WORK/measured.json.gz" --output "$WORK/predictions.json.gz"
python scripts/eval_cutoff_provenance_reader.py score --source "$WORK/predictions.json.gz" \
  --archive results/analysis --native-data "$RETECO_DATA" --bright-work "$BRIGHT_WORK" \
  --output "$WORK/results.json.gz"
~~~

The recovery command uses the same fixture and completed-domain checkpoint directory.

~~~bash
python scripts/resume_cutoff_provenance_reader.py --lock "$WORK/slates.json.gz" \
  --fixture "$WORK/reading.private.json.gz" --model "$YUANBAO" \
  --checkpoint "$WORK/checkpoints" --output "$WORK/measured.json.gz" --max-padded-tokens 6144
python scripts/verify_cutoff_provenance_reader.py --archive results/analysis \
  --native-data "$RETECO_DATA" --bright-work "$BRIGHT_WORK" --lock "$WORK/slates.json.gz" \
  --measured "$WORK/measured.json.gz" --predictions "$WORK/predictions.json.gz" --result "$WORK/results.json.gz" \
  --native results/analysis/cutoff_provenance_reader_native_results_20261212.json.gz --padding "$WORK/padding.json.gz"
~~~

The two oracle stages take the public slate manifest as their source. Run them with fresh output paths.

~~~bash
python scripts/eval_cutoff_provenance_reader.py oracle --source "$WORK/slates.json.gz" \
  --archive results/analysis --native-data "$RETECO_DATA" --bright-work "$BRIGHT_WORK" \
  --output "$WORK/oracle.json.gz"
python scripts/eval_cutoff_provenance_reader.py step-oracle --source "$WORK/slates.json.gz" \
  --native-data "$RETECO_DATA" --output "$WORK/step-oracle.json.gz"
python scripts/audit_cutoff_reader_padding.py --fixture "$WORK/reading.private.json.gz" \
  --lock "$WORK/slates.json.gz" --tokenizer "$YUANBAO/tokenizer.json" \
  --output "$WORK/padding.json.gz"
~~~
