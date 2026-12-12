# Transfer the evidence-reading width experiment to two independent benchmarks

MultiHop-RAG supplies English news questions with known supporting articles. MuSiQue supplies connected multihop questions with annotated supporting paragraphs. Use the previously reserved 42 temporal MultiHop-RAG questions and 192 MuSiQue questions to test the same evidence reader and fusion intervention as on RETECO. These are retrieval experiments on the existing frozen external candidate pools. The questions and judgments have appeared in earlier transfer studies. [MultiHop-RAG source](https://arxiv.org/abs/2401.15391) · [MuSiQue source](https://aclanthology.org/2022.tacl-1.31/) · [Prior external retrieval pools](EXTERNAL_HEAD_TRANSFER_20261211.md)

## Frozen design

- Start from the existing shared hundred-document pools with dense, zero-shot fused and RETECO-tuned fused rankings. Keep the tuned and zero-shot top tens as the two fixed upstream ballots. Include both in the sixty-document shortlist and fill the remaining slots in original dense order. Order the sixty by their original dense ranks. Keep the tuned top ten at the beginning of the reader's list. Add two alternatives from each half of the sixty by the maintained per-tier selection rule, with the negated ranks of the two frozen fused lists as its pointwise signals. Append the remaining documents in dense order. Freeze the ordered document IDs and prompt hashes before inference. Use the corpus and question manifests identified by the earlier independent benchmark lock.
- Score all sixty using the same pinned Qwen3-4B-Instruct-2507 revision and prompts, dispersed excerpts, batch size eight, BF16, and all three scoring stages. Replay the 14, 30 and 60 prefixes from the same bank with the original position term and the same common-14 normalization. Use the maintained reasoned and verified votes, RRF60 and the original verified head rule. The fixed zero-shot fused top ten supplies the second upstream vote and the top-five condition for the head rule on both external corpora. The frozen tuned top ten provides a direct effectiveness reference. All depth arms use the same upstream inputs.
- Evaluate each dataset with its own evidence labels. Use mean nDCG@10 on temporal MultiHop-RAG and equal hop-stratum nDCG@10 on MuSiQue, matching the established project splits. Report evidence recall, all-support success, admitted and dropped judged positives, retained position change and qrel-informed candidate headroom. Quantify paired shared-positive-document intervals. Freeze each ranking result before loading judgments for this comparison and verify the original label join against the established benchmark artifacts.
- The primary contrast is sixty versus fourteen within each dataset. Check separately whether each change is at least +.005 with a positive paired 95% lower bound and exceeds the tuned-only reference. Report thirty, the deeper incremental read and the two tuned-only contrasts as secondary. Keep the settings and thresholds fixed across datasets. Neither result enters the official RETECO dev or test metric or any competition training inputs.
- Capture physical GPU time, input tokens, model calls, peak allocated and reserved memory, throughput and GPU-hours per thousand questions. Shorter prefixes reuse the recorded scores. Physical timing is measured on the full schedule. Paid API calls are zero. A separate server job waits for one idle device with sufficient free memory, and runs the temporal news questions first.

## Input checks and server queue

The frozen news input has 42 queries, 471 distinct articles and 2,520 query-document assessments. The MuSiQue input has 192 queries, 6,570 distinct paragraphs and 11,520 assessments. The maximum prompt prefix lengths are 641 and 687 tokens, respectively, before generation. Each of the five private input files passed the server-side hash check. The MultiHop-RAG job acquired an idle RTX 3090 and finished three-pass scoring with the pinned checkpoint. The MuSiQue job loaded the same checkpoint and began inference in the same queue. All archived candidate lists reproduce exactly. Two synthetic grading exports validate the complete 14/30/60 prediction paths and rankings without opening the external relevance judgments. [Locked news input](../results/analysis/external_evidence_width_multihop_news_lock_20261212.json.gz) · [Locked MuSiQue input](../results/analysis/external_evidence_width_musique_lock_20261212.json.gz)

## MultiHop-RAG temporal news results

The 42-query comparison uses the same two upstream rankings and the same 60-document score bank for all reading depths.

| Evidence reading depth | nDCG@10 | Top-ten evidence recall | All-support success | Candidate ideal nDCG@10 |
| --- | ---: | ---: | ---: | ---: |
| Tuned upstream ranking alone | .75513 | .87302 | .66667 | — |
| 14 articles | .77152 | .87302 | .66667 | .93130 |
| 30 articles | .77227 | .87302 | .66667 | .98883 |
| 60 articles | .77227 | .87302 | .66667 | .99441 |

Reading 60 instead of 14 moved nDCG@10 by **+.00076**, with a paired shared-support 95% interval of **[.00000, +.00153]**. This missed the registered **+.005** advancement threshold. Reading 60 instead of 30 changed no per-query nDCG@10. The reading pool held more labeled evidence at 60, while top-ten evidence recall and all-support success stayed flat. This reproduces the distinction between reading an article and getting the article into the final result within an independent corpus.

The full three-stage schedule on one RTX 3090 used **180** logical judgments and **93,977** prompt tokens per query in **31.66 GPU seconds**, or **.03158** queries per GPU-second. The run had **315** physical batches, with peak **8.65 GiB** allocated and **9.93 GiB** reserved. Cost was **8.80 GPU-hours per thousand queries** and zero paid API calls. The shorter results replay the same score bank. The MuSiQue results appear below. [Frozen rankings](../results/analysis/external_evidence_width_multihop_news_predictions_20261212.json.gz) · [Scores and measured costs](../results/analysis/external_evidence_width_multihop_news_results_20261212.json.gz)

## Reproduction

Freeze and score each completed corpus in its own packet. The second command verifies the frozen rankings before opening the corresponding original benchmark judgments. The resulting report carries its own dataset identity, paired metrics, and timing ledger.

```bash
python scripts/score_reading_confirmations.py freeze-external \
  --lock "$WORK.lock.json.gz" --measurement "$WORK/reasoned-60.json" --output "$WORK/frozen"
python scripts/score_reading_confirmations.py score-external --lock "$WORK.lock.json.gz" \
  --frozen "$WORK/frozen" --archive-dir results/analysis --external "$EXTERNAL_LABEL_ROOT" \
  --output "$WORK/scored"
```

The individual materialization, inference and scoring commands are also available below.

```bash
python scripts/eval_external_evidence_width.py prepare --dataset "$DATASET" \
  --archive-dir results/analysis --queries "$RESERVED_QUERIES" --corpus "$CORPUS" \
  --work "$WORK" --output "$WORK.lock.json.gz"
python scripts/eval_evidence_reasoner.py score --manifest "$WORK/width-60.json" \
  --data-root "$WORK/corpus" --model "$PINNED_4B" --batch-size 8 --max-new-tokens 80 \
  --track-cost --checkpoint "$WORK/checkpoint-60" --output "$WORK/reasoned-60.json"
python scripts/eval_external_evidence_width.py predict --lock "$WORK.lock.json.gz" \
  --measurement "$WORK/reasoned-60.json" --output "$WORK/predictions.json.gz"
python scripts/eval_external_evidence_width.py score --lock "$WORK.lock.json.gz" \
  --archive-dir results/analysis --external "$EXTERNAL_LABEL_ROOT" \
  --predictions "$WORK/predictions.json.gz" --output "$WORK/results.json.gz"
```


## MuSiQue results on all 192 questions

Scores average the hop strata equally within this independent task.

| Evidence policy | nDCG@10 | Top-ten evidence recall | All-support success | Candidate ideal nDCG@10 |
| --- | ---: | ---: | ---: | ---: |
| Tuned upstream ranking alone | .68863 | .70833 | .36979 | — |
| Read 14 | .66967 | .72049 | .38542 | .81148 |
| Read 30 | .67057 | .72483 | .39583 | .84716 |
| Read 60 | .67211 | .72917 | .40625 | .86086 |

Reading 60 instead of 14 raises nDCG@10 by **+.00244 [−.00153, +.00701]**. Relative to the tuned upstream list, reading 60 yields **3.65 percentage points** more all-support successes and **.01652 lower nDCG@10**. This is a measured trade-off between retrieving a complete evidence set and its discounted document order. The preregistered advancement gate fails.

The measured 60-document Qwen3-4B run on one RTX 3090 used **180** logical judgments and **53,517** input tokens per query, across **1,440** batches. It used **27.81 GPU seconds/query**, or **.03596 queries/GPU-second**, with **8.72 GiB** peak allocated memory and **10.09 GiB** reserved. This is **7.72 GPU-hours per thousand queries**, with zero API charges. The narrower replays average **13,076** and **27,098** input tokens respectively with no additional model run. [Frozen predictions](../results/analysis/reading_width_musique_20261212/frozen/predictions.json.gz) · [Independent judgment join and measured costs](../results/analysis/reading_width_musique_20261212/scored/results.json.gz)
