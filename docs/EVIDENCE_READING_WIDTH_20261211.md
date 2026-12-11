# How much can a wider evidence reader recover on the same shortlist?

The previous 351-question RETECO TRAIN audit added .10024 to the judged one-admission ceiling by widening the eligible evidence set from the existing fourteen reads to the preserved sixty-candidate shortlist. The gain came from known relevant documents already in the shortlist. Reallocating two of the original fourteen reads on two other TRAIN splits gave small changes in observed nDCG. This experiment tests the next boundary with the same scoring model and explicit reading costs. [Candidate ceiling](PROMOTION_CANDIDATE_SCOPE_20261211.md) · [Fixed-budget comparison](GRADE_BUDGET_REALLOCATION_20261211.md)

## Frozen protocol

- Begin with the same 109 official TRAIN reserve questions, spanning history (60), hsm (23), politics (23) and genealogy (3). Macro-average these four domains equally. Preserve the original ordered fourteen assessed documents, the original upstream and pointwise votes, and the archived final ranking. Append the remaining documents in their original order within `wide60`. Read the original question and document text with the same dispersed excerpt selector and instruction as the archived grader. The same query IDs also serve as paired units for the intervals. The disjoint 242-question confirmation covers 13 domains. Official dev and test stay outside the experiment.
- Use Qwen3-4B-Instruct-2507 at revision `cdbee75f17c01a7cc42f958dc650907174af0554`, BF16, left padding, batch eight, and at most 80 generated tokens. First score all sixty with direct ordinal ratings. Then score the original fourteen and all sixty using the archived sequence of direct rating, generation and post-generation rating. Score the fourteen separately to measure narrow cost and to check whether batch shape changes the matched fourteen scores or decisions. Infer once at width sixty and replay the nested fourteen and thirty prefixes from those same scores to hold all shared measurements fixed.
- For each width, sort evidence votes by standardized ordinal score plus standardized logarithmic position prior. Standardize on the original fourteen in every arm, with the original positions unchanged. Keep each vote at ten items. Keep the original two other votes, RRF offset 60 and verified head check for three-pass scoring. The direct-only arm applies the same RRF structure with identical direct ratings in both evidence votes and omits the quote-dependent head check. Compare within each scoring mode. Record evidence votes on their own as a diagnostic for consensus effects.
- The primary comparison is the matched three-pass sixty versus fourteen under fixed scaling. Report domain-macro nDCG@10, positive admissions and departures, nDCG attributable to admissions, departures and retained positions, the judged oracle and evidence-step changes. Also report the paired comparison to the separately run fourteen, the archived run, the thirty prefix and the direct-only counterparts. Freeze rankings and document scores before reading qrels. Report paired 95% intervals clustered by shared positive document or query family. Require a point gain of at least +.010 in the primary comparison with a positive lower bound before attempting the locked 242-question confirmation. Use the same grading settings on the confirmation. Independent datasets have their own frozen candidates and evaluations.
- Separately time synchronized, resumed per-domain inference segments to obtain average seconds per question, throughput and GPU-hours per thousand for actual live widths. Count individual model decisions and their unpadded input tokens, and preserve peak allocated and reserved GPU memory. Nested rankings replayed at width thirty have model-call and token counts from the corresponding prefixes. The separate full and fourteen executions give the measured time and memory comparisons. The locally hosted models have zero per-request API charges.

## Evidence flow diagnostics frozen during inference

For each newly read document outside the corresponding fourteen-document final ten, follow every judged positive through the evidence votes and final membership. The first state is exposure through the wider read. The second is appearance in either evidence ballot. The final state is inclusion in the fused top ten. Record the two input votes separately since they can also admit a document. Track annotated steps absent from the fourteen-document final ten through the same document groups. These are exact counts within the tested candidates. They distinguish a grade that never generated a vote from a vote that fusion did not retain.

As a secondary same-cost check for three-pass scoring, combine the wide reasoned ballot with the narrow verified ballot, and cross their depths the other way. Reuse all sixty grades in both crossed arms, including the identical final head rule, and leave both original upstream votes unchanged. This checks whether preserving one of the original evidence ballots keeps stronger incumbents while the other expresses the widened read. The primary comparison and advancement threshold remain those above.

## Reproduction

Use the archived shortlist and official TRAIN inputs to recreate the private inference packet and public candidate lock. Set `DATA_ROOT`, `WORK` and `MODEL` to the corpus, a fresh working directory and the verified local checkpoint directory `Qwen3-4B-Instruct-2507-cdbee75`. Select an appropriate inference accelerator for the three scoring runs.

```bash
python scripts/audit_evidence_reading_width.py prepare --archive-dir results/analysis \
  --data-root "$DATA_ROOT" --work "$WORK" --panel reserve-109 --output "$WORK.lock.json.gz"

python scripts/eval_evidence_reasoner.py score --manifest "$WORK/width-60.json" \
  --data-root "$WORK/corpus" --model "$MODEL" --batch-size 8 --max-new-tokens 80 \
  --track-cost --direct-only --checkpoint "$WORK/direct-60" --output "$WORK/direct-60.json"

for width in 14 60; do
  python scripts/eval_evidence_reasoner.py score --manifest "$WORK/width-$width.json" \
    --data-root "$WORK/corpus" --model "$MODEL" --batch-size 8 --max-new-tokens 80 \
    --track-cost --checkpoint "$WORK/reasoned-$width" --output "$WORK/reasoned-$width.json"
done

python scripts/audit_evidence_reading_width.py predict --lock "$WORK.lock.json.gz" \
  --full "$WORK/reasoned-60.json" --narrow "$WORK/reasoned-14.json" --output "$WORK/predictions.json.gz"
python scripts/audit_evidence_reading_width.py evaluate --data-root "$DATA_ROOT" \
  --predictions "$WORK/predictions.json.gz" --output "$WORK/results.json.gz"
```

For the direct-only comparison, replace the full measurements with `direct-60.json` and omit the narrow measurements in `predict`. The code retains the document-grade values and ranked document IDs without publishing query or document text. [109-question candidate lock](../results/analysis/evidence_reading_width_109_lock_20261211.json.gz) · [242-question confirmation candidate lock](../results/analysis/evidence_reading_width_242_lock_20261211.json.gz)

## Direct grades on the 109-question reserve

The pinned 4B completed all 6,540 direct document grades. The physical run reads sixty documents per question. The fourteen- and thirty-document comparisons use exact prefixes of the same measured grade bank and the same calibration statistics. Result macro-averages the four domains within this TRAIN reserve equally. The archived three-pass pipeline on these questions scores .29703. The following paired effects compare direct-rating configurations.

| Candidates read | Final consensus nDCG@10 | Ideal nDCG@10 from the read set | Previously unread judged positives available → on an evidence ballot → in the final ten |
| ---: | ---: | ---: | --- |
| 14 | .28516 | .51377 | Reference |
| 30 | .28958 | .58655 | 36 → 5 → 3 |
| 60 | .28630 | .64073 | 82 → 7 → 3 |

Reading thirty instead of fourteen adds **+.00442** [+.00103, +.00931]. Four judged positives enter and none depart. Two newly covered steps appear in the resulting top ten. The sixty-versus-fourteen change is **+.00115** [−.00587, +.00767]. Compared with thirty, sixty adds no further judged positives to the final ten and loses two. Both intervals cluster by shared positive document or query family. The thirty-document contrast is secondary. The primary three-pass comparison and the crossed evidence ballots use the pending generated evidence scores.

The larger read set contains 42 previously uncovered evidence-step instances across the reserve. Six are supported by a newly read document in an evidence ballot, and one makes it to the final ten via a newly read document. The count of seven nominated judged positives includes four which fusion leaves out. The grade-plus-position ballots leave the other 75 judged positives unselected. In total, four judged positives enter the final ten relative to the fourteen-document final ranking. Three of those positives come from the newly read set. This locates the largest measured loss at the step from reading to ballot selection. The ballot combines ordinal grades with a position prior, so the count reflects their joint decision. [Frozen direct grades and rankings](../results/analysis/evidence_reading_width_109_direct_predictions_20261211.json.gz) · [Paired effectiveness and evidence paths](../results/analysis/evidence_reading_width_109_direct_results_20261211.json.gz)

The RTX 3090 run averages **60 logical judgments** in **7.51 forward batches**, **40,750 input tokens**, **16.01 inference seconds per question**, and **0.06245 questions per GPU-second**. Peak allocated and reserved memory are **8,925 and 14,334 MiB**. The synchronized inference workload is **4.45 GPU hours per thousand questions**. Multiply this figure by the GPU-hour rate to estimate compute cost. Paid API cost is zero. The fourteen- and thirty-document prefixes contain 9,532 and 20,289 average input tokens, respectively. The wall-clock and memory measurements describe the live sixty-document schedule. [Measured clocks and counters](../results/analysis/evidence_reading_width_109_direct_results_20261211.json.gz)

## Three-pass timing at fourteen documents

The separate fourteen-document execution has finished all 109 questions and 1,526 document assessments. Its output matches the server SHA-256 and the locked document IDs and order on every question. It averages **42 logical evaluations** and **29,445 input tokens** per question. Synchronized inference takes **22.87 seconds per question**, or **0.04372 questions per GPU-second** and **6.35 GPU hours per thousand questions**. Peak allocation is **10,802 MiB** and peak reservation is **16,808 MiB**. In the same hardware comparison, collecting citations on fourteen documents takes 1.43 times the inference time of direct grading on sixty. Paid API cost is zero. The sixty-document three-pass run has started. The ranking comparison is scored after both widths finish and the predictions are frozen. [Hardware ledger and fingerprints](../results/analysis/evidence_reading_width_109_reasoned_14_cost_20261211.json)

## Shared direct grades in the two physical schedules

The fourteen-document three-pass run starts every batch with the same direct ordinal grading operation as the sixty-document direct-only run. For the 1,526 shared query-document pairs, both physical runs use the same pinned reader, excerpts and per-document direct input lengths. The extra documents change the composition of many batches. Reconstruct each ordered batch from the locked manifests and compare only the direct-grade field for the common fourteen documents.

| Ordered batch membership | Shared document judgments | Changed direct grades | Mean absolute change |
| --- | ---: | ---: | ---: |
| Identical | 224 | 0 | .00000 |
| Different | 1,302 | 718 | .01998 |

With both rankings restricted to those same fourteen grades and the same upstream ballots, the evidence ballot order changes on **38/109** questions, the fused top-ten order on **29/109**, and fused membership on **11/109**. The comparison uses no relevance labels. It quantifies a source of variation when comparing two physical schedules and motivates the registered same-bank fourteen-versus-sixty primary comparison. The independently timed fourteen-document run remains a separate hardware measurement. New model calls, input tokens, GPU time and API cost are zero. [Matched batches, grades and ranks](../results/analysis/evidence_width_shared_direct_grades_20261211.json.gz)

After freezing those rankings, scoring the official TRAIN judgments gives **.28403** for the separately run fourteen and **.28516** for the fourteen-document prefix of the sixty-document run, a paired difference of **−.00113** [−.00352, +.00059]. Nine topics change nDCG, with a maximum absolute change of .17724. The mean difference is on the scale of the registered direct sixty-versus-fourteen point estimate (+.00115). The observed effect concerns the full scoring schedules with shared candidates. [Paired effectiveness audit](../results/analysis/evidence_width_shared_direct_effectiveness_20261211.json.gz)

Prior inference work traces output variation under changing batch shapes and limited precision. Here the same issue reaches a retrieval pipeline through ordinal grading, then changes which documents cross the final cutoff. The matched-prefix protocol controls this source of variation in the reading-width intervention. [Yuan et al., NeurIPS 2025](https://proceedings.neurips.cc/paper_files/paper/2025/hash/f80094a824ba5912d4a2de169c404a40-Abstract-Conference.html) · [Zhao et al., CoRun](https://arxiv.org/abs/2608.14376)

```bash
python scripts/audit_evidence_width_batch_context.py --work "$WORK" \
  --lock results/analysis/evidence_reading_width_109_lock_20261211.json.gz \
  --direct-predictions results/analysis/evidence_reading_width_109_direct_predictions_20261211.json.gz \
  --narrow-timing results/analysis/evidence_reading_width_109_reasoned_14_cost_20261211.json \
  --output "$WORK/shared-direct-grades.json.gz"

python scripts/score_evidence_width_batch_context.py --frozen "$WORK/shared-direct-grades.json.gz" \
  --data-root "$DATA_ROOT" --output "$WORK/shared-direct-effectiveness.json.gz"
```

## Completed 109-query three-pass comparison

The original pinned 4B finishes all 6,540 wide document assessments. The ranked fourteen- and thirty-document prefixes come from that same run. The separate fourteen-document run supplies a physical timing comparison. The table uses four-domain macro nDCG@10, with every question retained.

| Scoring configuration | Final nDCG@10 | Ideal nDCG@10 from the read set | Added relevant documents visible → nominated → returned |
| --- | ---: | ---: | --- |
| Archived system on this reserve | .29703 | — | — |
| 14, three-pass prefix | .29578 | .51377 | Reference |
| 30, three-pass prefix | .29670 | .58655 | 36 → 10 → 4 |
| 60, three-pass physical run | .29650 | .64073 | 82 → 10 → 4 |

The registered sixty-versus-fourteen contrast gains **+.00072** [−.00401, +.00503]. The thirty-versus-fourteen change is **+.00093** [−.00375, +.00512], and the sixty-versus-thirty change is **−.00020** [−.00074, +.00023]. Both wider settings return the same four newly read judged positives. The reader nominates two of the **46** positives beyond document thirty. Both stay outside the final ten. In the primary contrast, four judged positives enter and four leave. The discounted membership term is **−.00036**, the retained-positive order term is **+.00108**, and step coverage gains one and loses two annotated steps. The preregistered criterion for a wider three-pass confirmation fails. [Frozen ranks and document grades](../results/analysis/evidence_reading_width_109_three_pass_predictions_20261211.json.gz) · [Scores and evidence paths](../results/analysis/evidence_reading_width_109_three_pass_results_20261211.json.gz)

Using the wide reasoned ballot and narrow verified ballot scores .29727, a change of **+.00149** [−.00030, +.00395] versus the fourteen-document prefix. The reciprocal configuration scores .29686. Relative to the separately run fourteen, the sixty-document result changes **+.00109** [−.00746, +.00944]. These paired controls keep the same model and upstream rankings. An independent discount calculation reproduces all 1,417 query-policy scores.

| Physical inference setting on RTX 3090 | Logical calls / question | Input tokens / question | Inference seconds / question | Questions / GPU second | Peak allocated / reserved (MiB) | GPU hours / 1,000 questions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 14, three pass | 42 | 29,445 | 22.87 | .04372 | 10,802 / 16,808 | 6.35 |
| 60, three pass | 180 | 125,393 | 92.00 | .01087 | 11,050 / 17,198 | 25.56 |

The three-pass sixty-document inference takes 10,028.10 synchronized seconds and 819 document batches across 109 questions. The thirty-document prefix accounts for 90 logical calls and 62,522 input tokens per query within that archive. The scope comparison uses the original models on RETECO TRAIN. It records four times the measured inference work for a small observed ranking change and separates that result from the 4B-versus-8B direct reader experiment. Paid API calls are zero. [Matched model comparison](MATCHED_WIDE_READER_MODELS_20261211.md)

## Additional 242-question analysis

The second physical run recorded all three stages. Replaying 60 versus 14 under the same scoring bank gives **+.01267** [+.00790, +.01906] across the 13 domains. Omitting the one-query IOTA domain gives **+.00577**. This secondary analysis follows the failed width gate on the 109-topic discovery. [Measured reading, admissions, and costs](READING_CONFIRMATION_20261212.md#wider-reading-brings-additional-positives-into-the-final-ranking)
