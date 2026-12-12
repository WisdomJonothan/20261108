# Retrieve with the organizer's query-side temporal guidance

The published test format includes query-side time anchors, temporal signals, and a retrieval plan stripped of its document links. This TRAIN-side pilot tests whether search for weakly represented plan actions adds relevant evidence at the same candidate budget. [Official guidance format](https://datascienceuibk.github.io/RETECO/data.html#formats) · [Participation rules](https://datascienceuibk.github.io/RETECO/participate.html#rules) · [Earlier model-generated query views](TEMPORAL_QUERY_VIEWS_20261125.md)

## Results on all 1,211 official TRAIN queries

Each domain has equal weight. Ideal nDCG@10 puts the labeled positives already in each pool at the top. It measures the opportunity available to a reranker.

| Fill the last 20 candidate slots with | Recall@100 | Change in recall | Paired shared-support 95% interval | Ideal nDCG@10 |
| --- | ---: | ---: | --- | ---: |
| Original query | .60018 | — | — | .65399 |
| One query with all guidance | .62219 | +.02201 | [+.00731, +.03863] | .67367 |
| RRF over action lists | .61116 | +.01098 | [−.00225, +.02552] | .66354 |
| Round-robin action lists | .61776 | +.01758 | [+.00483, +.03173] | .66971 |
| Least represented action | .61530 | +.01512 | [+.00258, +.02928] | .66790 |

Flattened guidance recovered the most labeled documents. It reduced the domain-macro share of queries with zero judged positives in the pool from **17.86%** to **16.69%**. The least represented action rule found the most distinct labeled steps beyond the protected 80, at **.10456** per query versus **.10235** for flattened guidance and **.05751** for the original. It finished **.00689** Recall@100 below flattened guidance, with a shared-support interval of **[−.01771, +.00282]**, and missed the registered advancement criterion. These figures measure candidate retrieval on TRAIN. The comparison establishes a cheap candidate-generation baseline for a fixed-budget end-to-end reranking test.

The RTX 4060 processed **6,422** logical encoder inputs across **207** batches and **2,105,389** input tokens for the five-arm comparison. Per query that is **5.30** inputs and **1,739** tokens. Encoding and exact search took **38.01** seconds total, or **0.0314** seconds per query and **31.86** queries per second. Total wall time including loading and checks was **121.55** seconds, or **0.1004** seconds per query. Peak reserved memory was **1.86 GiB**, device time was **0.00872 GPU-hours per thousand queries**, and paid API calls and generated tokens were zero. The measured cost covers the comparison with all action views. A single flattened-guidance arm only needs the original and flattened inputs.

The candidate pools were committed before opening the judgments. A separate calculation verified all **6,055** recall and ideal-nDCG pairs, 100 unique candidates in each pool and identical first 80 documents across all arms. The lowest per-domain mean overlap with the archived original-query top 100 was **99.96%**. [Frozen pools](../results/analysis/official_query_guidance_predictions_20261212.json.gz) · [Metrics, intervals and cost](../results/analysis/official_query_guidance_results_20261212.json.gz)

## Registered comparison

- Use all 1,211 queries in the 13 official TRAIN domains. Encode the unmodified whole question, one flattened guidance input, and one input per retrieval-plan action. Guidance views contain the action text, time cues and original question. All views use the archived BGE-base-en-v1.5 checkpoint, instruction, document vectors and 512-token limit. Check that the original query reproduces the corresponding archived candidate run. The inference loader reads the plan's action text and two query-side time fields.
- Keep the original 80 leading documents and fill 20 positions from the original tail, flattened guidance, RRF60 over action lists, round-robin action lists, or the primary policy. For each action, calculate how much reciprocal-rank mass its ranked documents already contribute to the selected set. Pick the next unused document from the action with the least represented mass and update every action it serves. Tie by original action order. All search views have depth 200 and all candidate pools contain exactly 100 distinct documents.
- Freeze all candidate sets before scoring the TRAIN judgments. Report domain-macro Recall@100, ideal nDCG@10, positive additions and departures, and new annotated steps beyond the common 80. Use shared-support paired intervals. Advance the primary rule to a BGE reranking comparison if recall improves by at least +.010, the paired lower bound is positive, and it beats the other guidance arms. Record separately the vetted candidate opportunity and any subsequent applied ranking gain. Official dev and hidden test stay outside this comparison.
- Record encoder and search time, logical input counts, tokens, throughput and peak memory. The representations come from the existing official-corpus index. The pilot adds zero generated tokens and zero paid API calls. The release preserves predicted IDs and input fingerprints.

```bash
python scripts/retrieve_official_query_guidance.py predict --root "$RETECO" \
  --output "$WORK/query-guidance-predictions.json.gz"
python scripts/retrieve_official_query_guidance.py score --data-root "$DATA_ROOT" \
  --predictions "$WORK/query-guidance-predictions.json.gz" --output "$WORK/query-guidance-results.json.gz"
```


## Fixed-budget reranking follow-up

Use the existing 183-topic support-disjoint TRAIN roster and all five frozen candidate pools above. The recall outcomes on these topics were included in the earlier all-TRAIN trial. This is the first effectiveness comparison from fixed model scores on these pools. The original query text and all candidate identities are pinned before inference.

Use the original zero-shot BGE reranker v2-m3 whose weights are pinned in the protocol, with the full query capped at 256 tokenizer tokens and the first 250 document tokens. Each arm spends exactly 100 model inputs per question. Actual input token counts may differ by document. Run the deduplicated union once so a shared query-document pair gets exactly one physical score across all arms. The logical arm budgets and physical union timing are reported separately. Read no labels before freezing the predictions.

Primary contrast is the nDCG@10 change from the flattened guidance pool versus the original pool under raw CE ordering. Give both arms all 100 positions. Measure the same contrast with fixed equal RRF over the pool order and CE order as a sensitivity check; report all five arms under both rankings. Use domain-macro metrics and paired shared-support intervals. Advance the flattened-guidance candidate generator if the primary contrast is at least +.005, its paired lower bound exceeds zero, and omitting any one domain leaves a gain. Report how many new labeled candidates actually enter the top ten, along with the discounted admission, departure and retained-order contributions.

The retained candidate lists are the same inputs used for the recall comparisons, and the questions come from official TRAIN. The original organizer dev and hidden test are reserved for their own evaluation. The winner of this fixed-model follow-up would still need a matched run with the actual competition reranker before changing the submitted configuration. [183-topic roster](SUPPORT_DISJOINT_WIDTH_20261212.md) · [Fixed-budget input lock](../results/analysis/official_query_guidance_reranking_lock_20261212.json.gz)

```bash
python scripts/eval_query_guidance_reranking.py prepare \
  --retrieval results/analysis/official_query_guidance_predictions_20261212.json.gz \
  --panel results/analysis/evidence_reading_width_183_lock_20261212.json.gz \
  --data-root "$DATA_ROOT" --inputs "$WORK/inputs.private.json.gz" --lock "$WORK/lock.json.gz"
python scripts/score_query_fusion_ce.py --inputs "$WORK/inputs.private.json.gz" \
  --data-root "$DATA_ROOT" --model "$PINNED_BGE_RERANKER" --stream-domains \
  --single-window-full-query --gpu-fraction 0.50 --checkpoint "$WORK/checkpoint.private.json.gz" \
  --output "$WORK/measurements.private.json.gz"
python scripts/eval_query_guidance_reranking.py predict --lock "$WORK/lock.json.gz" \
  --measurement "$WORK/measurements.private.json.gz" --output "$WORK/predictions.json.gz"
python scripts/eval_query_guidance_reranking.py score --data-root "$DATA_ROOT" \
  --predictions "$WORK/predictions.json.gz" --output "$WORK/results.json.gz"
```

### Reranking results on 183 TRAIN questions

| Last 20 candidate slots | CE nDCG@10 | Equal RRF nDCG@10 |
| --- | ---: | ---: |
| Original raw-query tail | .20796 | .23094 |
| Flattened guidance | .20917 | .23100 |
| Action RRF | .20674 | .23031 |
| Round-robin actions | .20679 | .23175 |
| Least represented action | .20679 | .23105 |

On these same questions, flattened guidance raised Recall@100 from **.63795 to .65731** and ideal nDCG@10 from **.68827 to .70671**. It added **13** judged positives to the candidate pool and displaced **4**. Under CE-only ranking, **2 of the 13** new positives reached the top ten. Total top-ten membership changes were **3** positive entrants and **2** positive departures, with nDCG contributions **+.00360**, **−.00116** and **−.00123** from admissions, departures and moves of retained positives respectively. The primary effect was **+.00121**, with shared-support 95% interval **[−.00257, +.00627]**. It missed the reranking advancement criterion.

In equal RRF, none of the 13 new positives reached the top ten. Their forced slots inherit a weak first-stage vote. In the two conversions above, the two relevant documents were fourth and sixth by CE. Their candidate slots were 86 and 82. Equal RRF moved them to ranks 25 and 26 respectively. Holding the other scores constant, they would need first-stage ranks at most 36 and 26 to beat the current tenth entry. This localizes two losses to stage fusion after the reader recovered the documents. For the remaining eleven new positives, rank by CE was 16 or lower. These traces distinguish weak evidence scoring from score suppression at the fusion boundary on the same inputs.

The RTX 4060 processed **22,580** model inputs in **776** batches and **7,983,717** input tokens. The complete union cost **322.04** seconds in the scoring loop including batch preparation and **496.99** seconds end to end. Per query this is **123.39** unique calls, **43,627** input tokens, **1.76** seconds in the scoring loop and **2.72** seconds end to end, or **.568** and **.368** queries per second respectively. Peak allocated and reserved memory were **1.42** and **2.29 GiB** respectively. The union scoring phase cost **.489 GPU-hours per thousand questions**, with zero paid API calls. Each logical arm used 100 inputs per query. The original and flattened pools averaged **35,197** and **35,357** tokens per query. The physical union was timed as a single run.

Rankings were committed before reading the held-out relevance file. Verification checked the 100-document budgets, subsets of the final top ten and exact reconstruction of all eight paired nDCG changes from the movement terms. This is a zero-shot single-window BGE reranker on the frozen TRAIN roster. [Frozen rankings and cost](../results/analysis/official_query_guidance_reranking_predictions_20261212.json.gz) · [Per-query scores, movements and intervals](../results/analysis/official_query_guidance_reranking_results_20261212.json.gz)

## Matched prompt components

The flattened retrieval pilot places plan actions and time cues before the raw question. An encoder input has a hard limit, so changes in document ranks can also arise from changes in what query text survives truncation. Fix the exact question tokens for all five new views. Keep up to 256 question tokens, up to 176 plan tokens and up to 64 time-cue tokens with the pinned encoder and instruction. Embed the question alone, question with cues, question with plan, question with plan and cues, and the same combined token sequence with hints moved ahead of the question. The last two views share the same tokens and differ in order only.

Run all 1,211 official TRAIN topics. Hold the original first 80 candidate IDs, fill the last 20 slots from each full-corpus BGE search, and archive the previous original and flattened pools as fixed references. Match the corpus, index, encoder revision, search depth and candidate count. Save the predicted candidate IDs before joining relevance or step labels. Retain each new view’s original search ranks for documents in any candidate pool. This permits following a candidate from its rank in the source list to its rank after the protected prefix.

The primary contrast is Recall@100 for adding time cues to a query that already has the plan. Predefine a meaningful cue increment as at least +.005 with a positive paired shared-support 95% lower bound. Also report the independent cue and plan contributions, their interaction, and the paired effect of shifting hints in front of the identical query. Compare all arms on macro recall, ideal nDCG, no-positive pools, and step coverage. These are retrieval diagnostics on the existing TRAIN questions, with no tuning on the organizer dev or test.

```bash
python scripts/eval_query_guidance_factorial.py predict --root "$RETECO" \
  --original results/analysis/official_query_guidance_predictions_20261212.json.gz \
  --output "$WORK/component-predictions.json.gz"
python scripts/eval_query_guidance_factorial.py score --data-root "$DATA_ROOT" \
  --predictions "$WORK/component-predictions.json.gz" --output "$WORK/component-results.json.gz"
```

### Component results on 1,211 TRAIN questions

| Input view | Recall@100 | Ideal nDCG@10 |
| --- | ---: | ---: |
| Original raw query and original candidate pool | .60018 | .65399 |
| Earlier flattened guidance | .62219 | .67367 |
| Matched question only | .59410 | .64828 |
| Matched question with time cues | .60091 | .65437 |
| Matched question with plan | .60990 | .66268 |
| Matched question with plan and cues after it | .61014 | .66316 |
| Identical combined tokens with hints first | .62035 | .67260 |

Adding time cues when the plan is present changed recall by **+.00024**, with shared-support 95% interval **[−.00899, +.00746]**, below the registered gate. On their own the plan and time cues changed recall by **+.01580** and **+.00681**, with shared-support intervals **[+.00387, +.02822]** and **[+.00178, +.01228]** respectively. These are secondary contrasts. Their simultaneous intervals both include zero. Moving the exact same combined tokens in front of the query changed recall by **+.01021 [−.00206, +.02490]**. The strongest point estimate among the matched-text views used the plan and cue block in front. The comparison isolates a small incremental cue effect when retrieval actions are already supplied and separately estimates the effect of moving guidance earlier.

Prior work has demonstrated reasoning-guided query embedding and retrieval over enriched subqueries on BRIGHT. The component test here measures incremental temporal information with the original question tokens held fixed. The matched reranking comparison then measures whether the extra candidates reach the top ten. [RITE](https://arxiv.org/abs/2509.00276) · [ReDI](https://arxiv.org/abs/2509.06544)

The five newly encoded views took **6,055** encoder inputs and **1,628,136** tokens across **195** batches. Average cost was **5** logical inputs and **1,344** tokens per query. Encoding and search took **29.25** seconds, or **.0242 seconds/query** and **41.40 queries/second**. End-to-end time was **105.26** seconds, or **.0869 seconds/query**. Peak reserved memory was **1.97 GiB** on the RTX 4060. Device phase cost was **.00671 GPU-hours per thousand queries** with zero generated tokens and paid API calls. Independent scoring reproduced all **8,477** recall values and matched the 80 protected positions and 100-document budget in every arm. [Frozen candidate sets and source ranks](../results/analysis/official_query_guidance_factorial_predictions_20261212.json.gz) · [Component results and cost](../results/analysis/official_query_guidance_factorial_results_20261212.json.gz)


The source-rank follow-up freezes the protected-prefix candidate set and tests the ranking effect of restoring the native vote for new candidates supported by the reranker. Its held-out fold weights, controls and advancement rule are specified before the new judgments are opened. [Source-rank fusion experiment](SOURCE_RANK_FUSION_20261212.md)

## Match the reading window to the guidance that retrieved a document

On the three 1,022-query out-of-fold TRAIN banks, hold the existing original and protected-prefix candidate pools, all cross-encoder weights, the full-question scoring text, and the subsequent fusion rules fixed. Only documents unique to the guidance pool can change their excerpt. The baseline reads the first 250 model tokens, as before. The ordinary text control reads the 250-token window with the greatest distinct whole-question term overlap. The hypothesis arm favors the window best aligned with an individual organizer retrieval-plan action, using squared distinct overlap divided by action term count, then ordinary query overlap and earliest position as tie breakers. All selectors use the same grid of 192-token starts and include one end-aligned full window. Empty action lists fall back to the question-based selector. The selector uses only the query and plan-action text. It does not use the evidence labels or a separate temporal cue feature. Identical excerpts at the same offset share their score. Every logical variant uses one excerpt for each of the same 100 documents.

The primary comparison is action-selected versus question-selected excerpts by domain-macro CE-only nDCG@10 with a paired shared-support interval. The head-window comparison quantifies the benefit of opening other parts of the same document. Slot-based and best-source RRF distinguish wins in the reader from wins in the final top ten. Report novel positives in the unchanged pool and in each top ten, plus changes among incumbents. This is a new reading intervention on previously evaluated TRAIN questions. Start an independent confirmation only if the point estimate exceeds +.005, the shared-support 95% lower bound is positive, and no single-domain exclusion overturns the gain. Report original logical budget and incremental inference costs separately.

As a fixed-score mechanism audit, make each novel document the CE winner in turn while preserving all other CE comparisons. Freeze the candidates that reach the final top ten under each fusion rule. This measures reachability through one document's evidence score with every other score fixed. The subsequent label join counts how many judged positives are reachable. It is a conditional audit and does not give the ceiling if many CE comparisons move together.

```bash
SOURCE=results/analysis/source_rank_fusion_confirmation_predictions_20261212.json.gz
RETRIEVAL=results/analysis/official_query_guidance_predictions_20261212.json.gz
python scripts/eval_guidance_candidate_windows.py predict --source "$SOURCE" --retrieval "$RETRIEVAL" \
  --work "$SOURCE_RANK_WORK" --snapshots "$CROSSFIT_WORK" --model "$PINNED_BGE_RERANKER" \
  --data-root "$DATA_ROOT" --output "$WORK/window-predictions.json.gz"
python scripts/eval_guidance_candidate_windows.py visibility --source "$SOURCE" \
  --work "$SOURCE_RANK_WORK" --output "$WORK/promotion-predictions.json.gz"
python scripts/eval_guidance_candidate_windows.py score --data-root "$DATA_ROOT" \
  --predictions "$WORK/window-predictions.json.gz" --visibility "$WORK/promotion-predictions.json.gz" \
  --output "$WORK/window-results.json.gz"
```

Apply the same single-candidate promotion diagnostic to the independent BRIGHT 1,384-query frozen original/adapted 100-document pools and the 1,377-query overlap sensitivity. Use its own archived CE scores and benchmark judgments. The transfer concerns fusion's response to a high reader rank. It uses BRIGHT's existing query-adaptation candidates, without the organizer action-window intervention.

### Independent BRIGHT promotion results

Across the twelve BRIGHT collections, 19,534 query-document pairs occur only in the adapted 100-document pool. Giving each of these candidates CE rank one individually makes **23** eligible for the top ten with slot RRF and **4,263** eligible with best-source RRF. Among the **124** judged positives in those new candidates, the counts are **0** and **17** respectively. With actual scores, CE alone returns **19** of those positives, slot RRF returns **0**, and best-source RRF returns **3**. Removing the seven previously flagged question overlaps leaves all positive counts unchanged. This reproduces the slot-based admission problem under a different benchmark and candidate generator. It also shows how much opportunity a single new CE score has under either fusion rule.

The audit replays archived rankings, with zero additional model calls, tokens, GPU time, or paid API charges. [Frozen BRIGHT promotion predictions](../results/analysis/bright_novel_ce_promotion_predictions_20261212.json.gz) · [Independent BRIGHT judgments and overlap sensitivity](../results/analysis/bright_novel_ce_promotion_results_20261212.json.gz)

### Matched-window results on 1,022 TRAIN questions

| Novel-document excerpt selector | CE nDCG@10 | Slot RRF nDCG@10 | Best-source RRF nDCG@10 | Novel positives in CE / slot RRF / best-source RRF |
| --- | ---: | ---: | ---: | ---: |
| First 250 tokens | .20985 | .23002 | .23905 | 15 / 0 / 5 |
| Whole-query term overlap | .20911 | .22990 | .23875 | 18 / 0 / 7 |
| Retrieval-plan action overlap | .20895 | .23004 | .23901 | 18 / 0 / 7 |

The registered CE-only contrast between action and whole-query selection is **−.00015** with a shared-support 95% interval of **[−.00147, +.00077]**. Both alternative windows help the CE return three more novel positives than the first-window control. Overall CE nDCG@10 declines slightly with either because gain also depends on position and on which prior documents leave. With an action window, best-source RRF nDCG@10 changes by **−.00004** versus the first-window baseline and yields two more novel positives. The action and ordinary query select different offsets on **2,721** candidate pairs. The primary comparison misses the progression criterion.

The 100-document guidance pools contain **15,540** novel query-document pairs, including **131** labeled positives. A novel document is given CE rank one individually while the other CE comparisons stay fixed. With slot RRF, **9** pairs can reach the final ten and **1** of these is a labeled positive. With best-source RRF the numbers are **4,024** and **49**. In actual rankings, both new window rules return zero novel positives after slot RRF and seven after best-source RRF. This separates the positive evidence found by the reader from the admission constraint imposed by the fusion input. The forced promotions measure conditional reachability and the readout uses actual nDCG@10.

Each method spends one window on each of 100 candidates, about **36,980** input tokens per query. The matched comparison reuses baseline scores and deduplicates exact excerpt offsets, so the physical rerun costs **5,869** extra inputs, **2,557,816** extra tokens, and **991** additional batches on the RTX 4060 Laptop GPU. This is **5.74** inputs, **2,503** tokens, and **0.0962** scoring seconds per question at **10.39 questions/second**. End-to-end wall time is **346.89 seconds**, or **.3394 seconds per question**. Peak allocated/reserved memory is **1.29/1.97 GiB**. The scoring phase costs **.02673 GPU-hours per thousand queries**, with zero generated tokens and zero paid API calls.

An independent implementation verified all **15,540** native promotion cases, the three 100-document window budgets, **9,198** per-query nDCG values, and exact movement decompositions. [Frozen matched-window rankings and cost](../results/analysis/guidance_candidate_window_predictions_20261212.json.gz) · [Frozen native promotion cases](../results/analysis/guidance_novel_ce_promotion_predictions_20261212.json.gz) · [Native judgments and paired intervals](../results/analysis/guidance_candidate_window_results_20261212.json.gz)
