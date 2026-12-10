# Can a reranker use two disjoint source spans together?

Our window-order ablation retained the independent BGE logits. It tested whether knowing their positions helps, while each forward still read a single span. Here the model can read two parts of the same document together. Previous work aggregates passage representations or learns a joint document interaction module. We test a specific intervention on the fixed RETECO reranker. Removing one span at a time while keeping the other span in exactly the same token positions lets us measure whether the two-span score adds value beyond the stronger constituent. [Previous matched window order experiment](ORDERED_WINDOW_EVIDENCE_20261210.md) · [PARADE](https://doi.org/10.1145/3600088) · [Gao and Callan, SIGIR 2022](https://doi.org/10.1145/3477495.3531860)

Use the original fixed mxbai top hundred, the existing equal-z dense/BGE ranking and the original title query. For each of the first 20 documents, choose the archived winning BGE window and its highest-scoring disjoint counterpart. Windows are 250 BGE tokens with stride 192, so their indices must differ by at least two. Skip a document if there is no disjoint counterpart. Apply the intervention on questions with at least two eligible documents. Retain all questions in the benchmark denominators and preserve the positions of all ineligible documents. Put the two spans in their original source order. No span selection uses labels.

Run the same checkpoint on four views of one packed sequence. In the full view it sees both spans. In the next two views it sees only the first or only the second, with the other span masked in attention. The fourth masks both document spans. Query tokens, separator tokens, input IDs, absolute token positions, batch sequence lengths and classification head are identical. Each view masks text from attention and keeps the tensor shape. Confirm the canonical per-window input lengths before packing. As a mask check, change the IDs under a mask to other nonpadding IDs and compare the classifier value. A document's four scores give the joint score `J`, strongest constituent `max(A,B)` and interaction `J-A-B+E`, where `E` is the score with both spans masked. The interaction subtracts the two main score changes on this logit scale. It is an intervention within the reranker, with no annotation that both spans contain supporting evidence.

Primary comparison is joint score versus strongest constituent. Each adds its z-normalized signal to the z-normalized original fusion on the identical eligible documents, and only permutes their original positions. Another arm adds half of the normalized joint score and half of the normalized interaction. Compare with the original ranking and with a zero-new-inference control using the archived standalone winning logit for the same eligible documents. Archive the ordered positions of both windows and exact score/rank predictions before grading. Report how many documents cross the top-ten boundary, which judged positives are kept or displaced, and whether the interaction signal adds value relative to joint scoring.

On RETECO use all 1,211 official TRAIN questions and their support-disjoint out-of-fold BGE checkpoints. On independent MultiHop-RAG use all 42 existing English temporal queries and their original frozen full RETECO BGE checkpoint. Both use archived original retrieval pools. As an additional prospective replication, use BRIGHT's original candidate sets, checkpoint and independent labels after the native and temporal scoring banks are frozen. For promotion require a native joint gain of at least .005 over the original fusion and a shared-evidence paired 95% interval above zero against the strongest constituent. All held-out and independent ranking metrics use their benchmark-specific cohorts and labels. Official dev and test stay outside the experiment. Report new model inputs, physical batches, visible and processed token slots, elapsed GPU time, throughput, peaks and equivalent GPU hours per thousand questions for each view budget.

Before grading native predictions, register a secondary evidence comparison on the existing 1,121-question step inventory and the subset of 584 questions that require multiple distinct documents. Use each official step's released support documents to determine whether it appears anywhere in the top ten. Compare coverage, all-step completion, and supported steps entering or leaving the ranking. Use the original full set of labeled steps as the denominator. Measure joint against the original and strongest-constituent rankings with the same domain and shared-evidence grouping as document nDCG. This tests preservation of retrieved evidence roles at the document level. [Native step and minimum-document inventory](NATIVE_MINIMUM_EVIDENCE_INVENTORY_20261203.md)

## Input coverage and independent time-news outcome

The input check reproduced the original candidate orders and canonical window lengths. It locked 6,365 eligible documents on 1,071 of the 1,211 native queries in 235.21 seconds. The other 140 queries keep their original ranking. This retains all 13 domains in subsequent evaluation. On the English temporal MultiHop-RAG sample all 42 queries have 20 eligible documents, for 840 packed inputs per mask. Their exact span identities and private sequence hashes were committed before scoring. The news predictions and native inputs were frozen in `177276c` before opening the independent relevance judgments. [Native inputs](../results/analysis/native_span_joint_interaction_20261211_inputs.json.gz) · [Temporal news inputs](../results/analysis/multihop_news_span_joint_interaction_20261211_inputs.json.gz) · [Temporal news predictions and model weights](../results/analysis/multihop_news_span_joint_interaction_20261211_ranking.json.gz)

| 42 English temporal news questions | nDCG@10 |
| --- | ---: |
| Original dense/BGE fusion | .75513 |
| Extra archived max weight, no new inference | .76494 |
| Strongest constituent with fixed packed positions | .75258 |
| Joint score | **.76698** |
| Joint score plus interaction | .73934 |

The joint score changes nDCG by +.01185 against the original [95% shared-source interval −.00271, +.04175], by +.01439 against the matched strongest constituent [−.01280, +.04944], and by +.00203 against extra archived max weight [−.02141, +.04436]. Joint scoring admits or displaces a top-ten document on 31 questions. Net changes in judged membership contribute +.00671 and shifts among retained positives contribute +.00513. Adding the raw interaction lowers the point estimate by .02764 relative to the joint score [−.07579, +.02872]. The sample has 20 shared-support components. `pytrec_eval` independently checks all 210 scores. [Per-query outcomes and paired intervals](../results/analysis/multihop_news_span_joint_interaction_20261211_results.json.gz)

Joint scoring brings three judged positives into the top ten against the strongest constituent, with no judged positives leaving that head. Against the original fusion three enter and one leaves. On question `2367`, the relevant early account of the FTX trial pairs an opening span about the criminal proceedings with a later span explaining the underlying balance-sheet and collateral story. Under the held-token intervention, the two single-span logits were −.615 and −.624, and the joint logit was +.642. Joint ranking puts the article at rank nine, while the strongest-constituent and extra-archived-max controls place it outside the top ten. The account is one of the sources for a two-date comparison. The case shows which article and scores changed, with the remaining comparison still dependent on other retrieved material. [Window identities and all four logits](../results/analysis/multihop_news_span_joint_interaction_20261211_inputs.json.gz) · [Complete rankings](../results/analysis/multihop_news_span_joint_interaction_20261211_ranking.json.gz)

On the RTX 4060 Laptop GPU, the mask check changed all hidden text IDs in its test batch and reproduced the original scores exactly. CPU input preparation for the independent cohort took 14.81 seconds, and checkpoint loading took 15.87 seconds. GPU scoring and transfers are included in the measured resident times. Forward batches group consecutive documents, so per-query timing is throughput accounting across 42 questions. Peak allocated and reserved memory across the four-view execution was 1,205 and 1,402 MiB. Output generation and paid model requests were zero. [Actual per-view clocks and token counters](../results/analysis/multihop_news_span_joint_interaction_20261211_ranking.json.gz)

| Incremental model budget per query | Joint only | Two constituent views | Four views |
| --- | ---: | ---: | ---: |
| Scoring inputs / batches | 20 / 2.5 | 40 / 5 | 80 / 10 |
| Visible input tokens | 11,505 | 13,059 | 26,118 |
| Padded token slots evaluated | 11,602 | 23,205 | 46,409 |
| Mean device stage seconds | .391 | .783 | 1.566 |
| Questions per device-second | 2.556 | 1.277 | .638 |
| GPU-hours per 1,000 questions | .109 | .218 | .435 |

At device rate *p* per hour, the model-stage costs per thousand questions are .109 × *p*, .218 × *p* and .435 × *p* for the three budgets. The original two-encoder fusion still has its documented index and score costs. The four-view budget is necessary to calculate the registered interaction.

## Native out-of-fold outcome

All three support-disjoint BGE checkpoints scored their prescribed inputs. The complete 1,211-query predictions were locked in `9663671` before they were graded. The public input ledger independently verifies all 6,055 resulting top tens for position containment and all twelve checkpoint/view token and batch counters. `pytrec_eval` reproduces all 6,055 scores. [Locked native rankings](../results/analysis/native_span_joint_interaction_20261211_ranking.json.gz) · [Native results, counts and intervals](../results/analysis/native_span_joint_interaction_20261211_results.json.gz)

| Policy | Native nDCG@10 | Step coverage, 1,121 questions | Step coverage, 584 multi-document questions |
| --- | ---: | ---: | ---: |
| Original dense/BGE fusion | .27169 | 52.34% | 46.66% |
| Extra archived max weight | .27174 | 51.98% | 46.22% |
| Strongest constituent | .27197 | 52.19% | 46.27% |
| Joint score | .27118 | 51.50% | 45.61% |
| Joint score plus interaction | .27383 | 52.09% | 46.26% |

The primary contrast, joint versus strongest constituent, is −.00079 [95% shared-evidence interval −.00379, +.00227]. Joint versus original is −.00051 [−.01050, +.00587]. Compared with the strongest constituent, the top ten changes on 262 questions, admits 15 judged positives and loses 21. Relative to the original, 29 relevant documents enter and 29 leave. The membership changes account for −.00339 nDCG, partly offset by +.00288 from repositioning retained positives. Adding the interaction to joint scores recovers .00265 [−.00297, +.01044]. Its gain of .00214 [−.00424, +.01046] over the original is a secondary comparison. The registered joint policy falls below its promotion gate.

Across the 1,121 step-annotated questions, joint scoring brings back 15 released steps and drops 23 relative to the strongest constituent. Domain-macro step coverage falls by .69 percentage points [−1.33, −.15] and all-step completion falls by .77 points [−1.52, −.11]. For the 584 questions that need multiple articles, coverage falls by .66 points [−1.63, −.02]. The joint document scorer can change which article wins without preserving the combination of articles required by a question. The metric-decomposition and annotated-step outcomes provide separate observations of this tradeoff. [Per-query step additions, losses and group results](../results/analysis/native_span_joint_interaction_20261211_results.json.gz)

The native run used RTX 4060 Laptop GPU and FP16. The maximum per-checkpoint allocated and reserved memory across all views was 1,204 and 1,390 MiB, respectively. The masked-token check was exact on all three checkpoint test batches. Loading the checkpoints took 58.08 seconds in total; the scoring process took 540.65 seconds. The 476.91 seconds of timed transfers and scoring include all four views and zero generated tokens or paid API calls. [Native resource ledger](../results/analysis/native_span_joint_interaction_20261211_ranking.json.gz)

| Incremental native model budget per query | Joint only | Two constituent views | Four views |
| --- | ---: | ---: | ---: |
| Scoring inputs / batches | 5.26 / .66 | 10.51 / 1.31 | 21.02 / 2.63 |
| Visible input tokens | 2,566 | 2,686 | 5,372 |
| Padded token slots evaluated | 2,766 | 5,531 | 11,062 |
| Mean device stage seconds | .099 | .197 | .394 |
| Questions per device-second | 10.14 | 5.08 | 2.54 |
| GPU-hours per 1,000 questions | .0274 | .0547 | .1094 |

## Independent BRIGHT replication

BRIGHT has 6,225 packed document inputs across 818 active questions and 1,384 total questions. Its scoring run uses BRIGHT's original candidate pool and the frozen full RETECO checkpoint. Its predictions were frozen in `c0ed026` before scoring. `pytrec_eval` matches all 6,920 document-ranking scores, and the public input ledger independently checks position containment and all four view counters. [Input ledger](../results/analysis/bright_span_joint_interaction_20261211_inputs.json.gz) · [Locked rankings and per-view clocks](../results/analysis/bright_span_joint_interaction_20261211_ranking.json.gz) · [BRIGHT results and paired intervals](../results/analysis/bright_span_joint_interaction_20261211_results.json.gz)

| Policy | Collection-macro nDCG@10 | Excluding seven known query overlaps |
| --- | ---: | ---: |
| Original dense/BGE fusion | .16732 | .16769 |
| Extra archived max weight | .16391 | .16429 |
| Strongest constituent | .16467 | .16505 |
| Joint score | .16699 | .16711 |
| Joint score plus interaction | .16465 | .16501 |

Joint versus strongest constituent gives +.00232 [.00005, +.00471] with all 1,384 questions, and +.00206 [−.00010, +.00443] after excluding known overlaps. Relative to the original system, it changes nDCG by −.00033 [−.00235, +.00178]. Its effect on original top-ten membership admits 24 judged positives and displaces 33. Against the strongest constituent the corresponding counts are 27 and 21. Using both spans together recovers most of the drop from separately scored spans on BRIGHT. The original fusion retains a small point advantage. Adding the interaction loses .00234 relative to the joint score [−.00461, −.00021].

The BRIGHT run uses RTX 4060 Laptop GPU, FP16 and zero paid requests or generated tokens. The altered hidden tokens produce the same logits in the mask check. The four-view run takes 704.31 process seconds, with 684.23 seconds of timed scoring and transfers and 15.89 seconds of checkpoint load. The maximum allocated/reserved memory is 1,228/1,380 MiB. [Resource ledger](../results/analysis/bright_span_joint_interaction_20261211_ranking.json.gz)

| Incremental BRIGHT model budget per query | Joint only | Two constituent views | Four views |
| --- | ---: | ---: | ---: |
| Scoring inputs / batches | 4.50 / .56 | 9.00 / 1.13 | 17.99 / 2.25 |
| Visible input tokens | 2,839 | 3,679 | 7,359 |
| Padded token slots evaluated | 3,153 | 6,307 | 12,614 |
| Mean device stage seconds | .124 | .247 | .494 |
| Questions per device-second | 8.08 | 4.04 | 2.02 |
| GPU-hours per 1,000 questions | .0344 | .0687 | .1373 |

Across the three evaluations, joint reading can improve use of a fixed span pair relative to the strongest constituent. For RETECO, the base ranking better preserves the labeled evidence roles that together answer a question. The same inputs and held token positions make the constituent comparison reproducible, and the three original baselines show how much of that comparison transfers to a strong system. The competition configuration retains its original dense/BGE policy at this stage.

```bash
python scripts/study_span_joint_interaction.py prepare native --root "$reteco_root"
python scripts/study_span_joint_interaction.py score native --root "$reteco_root"
python scripts/study_span_joint_interaction.py grade native --root "$reteco_root"
```

The code also accepts `multihop_news` and `bright`. Scoring saves each completed checkpoint's predictions atomically. Grading uses the `pytrec_eval_terrier` distribution for the independent score check and the frozen training-side step inventory for native evidence coverage.
