# How QASPER retrieval changes as candidate pools grow

The same questions, embeddings, checkpoints and text evidence produced a dynamic-minus-frozen nDCG@10 difference of +.01169 inside the provided paper and −.00360 in the full collection. Those endpoints change both the number of competitors and their composition. This follow-up changes each in a nested candidate experiment with the original 1,451 questions and 416 papers. The original endpoints are already known. The intermediate predictions and the matched comparisons below are new. [Endpoint comparison and scoring protocol](COMPETITIVE_RETRIEVAL_MARGIN_20261205.md)

Each pool keeps every paragraph of the source paper. Add exactly 32, 128, 512, 2,048 or 8,192 unique outside paragraphs using two orders. For a reproducible broad sample, order the global deduplicated paragraph IDs by SHA-256 with seed `20261205`, then skip IDs in the source paper. For the topical order, normalize the mean frozen paragraph embedding of each paper and rank the other papers by cosine to the source paper centroid. Append their paragraphs in source order, skipping duplicates and any source-paper ID, and stop at the same budgets. The latter procedure does not use the individual question, query encoder variant or relevance labels to choose competitors. Both orders are fixed for all questions from a particular paper. Report candidate sizes and mean outside-paragraph cosine to the source paper centroid as a check on how the intervention changes the set.

Use the same frozen mxbai and original 13 dynamic RETECO checkpoints as the endpoint comparison. Search once per checkpoint and candidate pool. Average metrics across the 13 dynamic checkpoints at the question level. The primary comparison is the difference in dynamic-minus-frozen nDCG@10 between the two competitor orders at exactly 512 added paragraphs, paired over papers. The full curve is secondary and includes the original-paper and global endpoints. Report the fraction of the top ten drawn from the original paper and source evidence completion. For each checkpoint and question, fix the text reference that scores highest in the source-only pool, breaking ties by annotation order. Decompose its nDCG change into evidence entering or leaving the top ten and position changes for evidence that stays in the top ten. The main metric still finds the best reference separately at each size. Keep all absent evidence in the denominator. This decomposition credits a judged text hash wherever that same text occurs. Candidate texts outside the source paper have no added relevance judgments.

Frozen ranks will include the legal candidates by construction, a hash of the new pool definitions, checkpoint and input hashes, timing and an endpoint replay. Retain all seven pool sizes and both candidate orders. Report CPU scoring and ranking time, and reuse the published encoding costs for the complete workload. This is an independent candidate-range diagnostic using frozen RETECO models and prior QASPER encodings.

## Results

These are 1,310 QASPER questions with at least one text evidence reference. The 13 RETECO checkpoints supply the dynamic column. Their predictions were frozen in `d5d5c5c` before this scoring.

![QASPER adaptation gain and source-paper retention as the candidate pool grows](../results/analysis/qasper_candidate_growth_20261205.svg)

Shading gives pointwise 95% intervals resampled by paper. The dotted line indicates the pre-specified comparison at 512 added paragraphs. The horizontal axis shows the tested pool sizes in order.

| Extra paragraphs | Broad frozen | Broad dynamic | Broad gain | Topical frozen | Topical dynamic | Topical gain |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | .49498 | .50667 | +.01169 | .49498 | .50667 | +.01169 |
| 32 | .42898 | .43481 | +.00583 | .42824 | .43802 | +.00977 |
| 128 | .36805 | .36606 | −.00198 | .34041 | .35024 | +.00983 |
| **512** | **.30109** | **.29613** | **−.00496** | **.25888** | **.26003** | **+.00115** |
| 2,048 | .23620 | .23000 | −.00620 | .19579 | .19125 | −.00453 |
| 8,192 | .18021 | .17398 | −.00624 | .15822 | .15485 | −.00337 |
| All outside paragraphs | .14859 | .14499 | −.00360 | .14859 | .14499 | −.00360 |

With 512 added paragraphs, topical selection raises outside paragraph similarity to the source-paper centroid from .71952 to .76769. The frozen encoder retains 41.71% of its top ten from the source paper under broad sampling and 31.70% under topical selection. At this matched size, the dynamic model retains **.00611** more relative nDCG gain in the topical pool [95% paper-cluster interval .00118, .01120]. Both models have lower absolute scores and lower evidence completion in the topical pool. The dynamic model finds at least one complete reference on 40.84% of broad results and 36.60% of topical results. [Frozen ranks and pool hashes](../results/analysis/qasper_candidate_growth_lock_20261205.json) · [All questions and paired results](../results/analysis/qasper_candidate_growth_results_20261205.json.gz)

For the reference fixed at its source-only choice, changes in top-ten membership account for .14631 and .17531 nDCG loss for the frozen encoder in the broad and topical 512 additions. Moving retained evidence accounts for a further .04897 and .06230. The dynamic model loses .16044 and .18270 through membership and .05165 and .06537 through moving retained documents. At full scope, removal and admission of evidence in the head contribute −.31009 for frozen mxbai and −.32906 for the dynamic model. These measures quantify how independent candidate selection changes the transfer result at the same size.

All 20,314 global query-model lists match the original published output. The original-paper lists agree in 20,308 cases and the aggregate endpoint metrics match at five decimal places. A full-sort replay on 32 fixed random questions across every intermediate pool and model reproduces 4,479 of 4,480 orders exactly, with a score difference below 1e-6 for the remaining order. CPU scoring and selection across the frozen model and 13 checkpoints took 94.73 seconds including startup and hashing, with 0.79 seconds for projection, 19.88 for inner products and 32.63 for candidate selection. There were zero added encoder calls or tokens. Initial encoding used one query call, 20.26 tokens and 56.32 milliseconds per question. [Replay and compute ledger](../results/analysis/qasper_candidate_growth_lock_20261205.json) · [Initial encoding](QASPER_INDEPENDENT_TRANSFER_20261203.md)
