# Confirmation of matched evidence removal on RETECO History

The frozen rule did not pass its confirmation test. The primary contrast against direct verification is −0.00170, with a source-resampling 95% interval of [−0.00591, +0.00249]. The upper endpoint is below the preregistered practical gain of +0.005. The experiment used the original Track 1a question, original candidates and a single possible edit at rank one. [Protocol locked before relevance scoring](RETECO_EVIDENCE_CONFIRMATION_PROTOCOL_20261129.md) · [Scoring artifacts](../results/analysis/reteco_evidence_confirmation_20261129.json.gz)

## Freeze and population

Commit `21701f552ca2d26ca85dd88a7a4da4c27b5f755f` publishes the protocol, ID exclusions, candidate lists, checkpoint hashes and implementation digest. The preparation stage locked 163 questions from 163 distinct source groups. The frozen inference output has rank SHA-256 `2ee12f3835beb8cf97c4633e23dbec790e135ed57113dcaa6a21a8f166c5678e`. The evaluation stage checks the original protocol and prediction digests before loading the relevance judgments. This confirmation uses a subset of the public History training release. Its questions were held out of the identified archived model-selection panels and the prior temporal feature screen for this comparison. [Immutable lock](https://github.com/WisdomJonothan/20261108/commit/21701f552ca2d26ca85dd88a7a4da4c27b5f755f)

Exclusions affect the population. Of the 163 retained questions, 20 contain a standalone four-digit year and 68 contain at least one of before, after, prior to, until, since, during or throughout. Of the 398 excluded questions, 236 and 220 meet these text indicators, respectively. Median cleaned query length is about 116 versus 150 whitespace words using tag-stripped text. The retained topics emphasize period contextualization and origins or evolution in the organizers' guidance. The results describe this History subset. These characteristics are descriptive and were calculated after locking the cohort.

| Fixed policy | History nDCG@10 | Topics whose first result changes |
| --- | ---: | ---: |
| Dense plus original zero-shot BGE | 0.32921 | 0 |
| Standard instruction | 0.33054 | 28 |
| Direct verification | 0.32785 | 30 |
| Raw selected-span removal | 0.32930 | 30 |
| Matched removal | 0.32615 | 30 |
| Reverse-sign placebo | 0.33123 | 28 |

The two preregistered paired tests give the same Holm-adjusted Monte Carlo p-value of 0.50987. Against direct verification, matched removal helps one query and harms four. Against raw removal it helps zero and harms three, with a matched-minus-raw mean of −0.00315 [−0.00818, 0.00000]. An independent audit enumerates the exact signs of those five and three nonzero differences. The unadjusted p-values are 0.50 and 0.25, with Holm-adjusted values of 0.50 for both. The worst single-source omission gives −0.00311 against direct. The reverse-sign arm stays a placebo in this report. No policy is selected using its observed rank in the table.

Holding the same four candidates, a label-guided rank-one swap can improve **65 of the 163** questions, with an nDCG gain of **+0.09003** from the starting system. This establishes room within the permitted act of reranking the head. On the 360 documents with a matched pair of deletions, the mean correction is 1.277 logits for 80 judged positives and 1.355 for 280 benchmark zeros. Both groups often score higher when the matched neighboring text is removed instead of the selected span. In this setting, the deletion signal produces a measurable model response and gives weak separation by judged relevance. At rank three, average annotated step coverage is 0.33228 for the starting system, direct control and matched removal across the 158 annotated questions.

## Cost on the local RTX 4060

Sequence and GPU forward counts use actual batches across topics. The measured model-stage seconds include batch tokenization for the selector, device transfer and synchronized forwards. CPU corpus selection and packing took 9.68 and 1.36 seconds, respectively. Loading both models took 19.09 seconds. The original retrieval and BGE ranking come from the frozen archive. At an illustrative USD 1 per GPU-hour, the final column also gives the incremental dollar cost per 1,000 questions. No API was used.

| Model-stage policy | Inputs/question | GPU forwards/question | Input tokens/question | Seconds/question | Peak MiB | Questions/s | GPU-hours/1,000 questions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Direct verification | 4.00 | 0.34 | 1,576 | 0.151 | 1,356 | 6.61 | 0.0420 |
| Matched removal including selector | 33.52 | 1.49 | 7,300 | 0.361 | 1,356 | 2.77 | 0.1003 |
| Entire experiment including standard control | 37.52 | 1.83 | 8,733 | 0.499 | 1,356 | 2.01 | 0.1385 |

The treatments compare 360 pairs of equal-width token deletions. Each deletion arm scores exactly 134,774 input tokens in 30 GPU forwards. Individual stage totals and window offsets are in the evaluated archive. Peak memory includes both loaded checkpoints during the measured experiment. [Full results and telemetry](../results/analysis/reteco_evidence_confirmation_20261129.json.gz)

## Consequence for the research claim

The confirmation rules out the proposed practical gain within this setup under the registered analysis. It narrows the paper claim to what the experiments measure. A reranker can react when an apparently useful passage is removed, while its response provides little help choosing which document to put first. This complements the preceding event–date experiments, where a score's response to a changed year sometimes coincided with useful background. A future test can score actual statements about the requested event and period, including valid refutations, with spans that independent raters can verify. The 163 question IDs are now part of the exposed study record. A new confirmatory claim needs a new holdout or the organizer-held evaluation. [Earlier temporal attribution results](TEMPORAL_BINDING_REPLAY_20261129.md)

## Reproduction

The stable data and checkpoint digests are in the [pre-label manifest](../results/analysis/reteco_evidence_confirmation_lock_20261129.json.gz). Build the fifth-ranker input archives using the existing [preparation recipe](FIFTH_RANKER_20261127.md). For the older feature-screen IDs, the original local `temporal_pairs_history_train.jsonl` or a JSONL file with one `qid` per recorded `exclusions.prior_feature_screen` entry give identical exclusions. Prepare and score original text before running evaluation. Use new output paths.

To regrade the published predictions from an existing Windows checkout, export the exact locked protocol bytes first. This preserves the file digest when Git converts line ends in the working tree.

```text
python -c "from pathlib import Path; import subprocess; Path('protocol.locked.md').write_bytes(subprocess.check_output(['git','show','21701f552ca2d26ca85dd88a7a4da4c27b5f755f:docs/RETECO_EVIDENCE_CONFIRMATION_PROTOCOL_20261129.md']))"
python scripts/eval_locked_evidence_confirmation.py evaluate --protocol protocol.locked.md --scores results/analysis/reteco_evidence_confirmation_20261129.json.gz --data data/track1_tempo --output regraded.json.gz
```

```text
python scripts/eval_locked_evidence_confirmation.py prepare --protocol docs/RETECO_EVIDENCE_CONFIRMATION_PROTOCOL_20261129.md --data data/track1_tempo --dense runs/dense_mxbai_history_train.trec --ce runs/rerank_mxbai_history_train.trec --archived-inputs inputs-450.json.gz inputs-242.json.gz inputs-191.json.gz --prior-dates results/analysis/event_date_window_history_20261127.json.gz --prior-manual results/analysis/temporal_minimal_pairs_manifest_20261125.json --prior-feature-table history-feature-ids.jsonl --output prepared.json.gz
python scripts/eval_locked_evidence_confirmation.py score --protocol docs/RETECO_EVIDENCE_CONFIRMATION_PROTOCOL_20261129.md --prepared prepared.json.gz --selector models/ms-marco-MiniLM-L-6-v2 --verifier models/qwen3-reranker-0.6b --output frozen-predictions.json.gz
python scripts/eval_locked_evidence_confirmation.py evaluate --protocol docs/RETECO_EVIDENCE_CONFIRMATION_PROTOCOL_20261129.md --scores frozen-predictions.json.gz --data data/track1_tempo --output evaluated.json.gz
```
