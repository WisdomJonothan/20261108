# Link the requested event to its temporal condition in the original passage

The excerpt audit found 37 useful candidates that the original direct reader passed over while both types of annotated string were in the same section. This experiment tests a positive evidence criterion for those decisions. Ask whether one sentence or explicitly connected sentences establish a requested event and its required time, order, interval, or duration. A parallel instruction verifies the link to the required entity or version with the same underlying factual-support criterion. Both use identical archived question and passage strings, the same Qwen3-Reranker-0.6B checkpoint, one binary forward per document and both eligible challengers in the frozen top three. The two instruction arms each add three calls per query. The earlier broad support reader provides a third comparison at the same call count, with its separately measured costs.

The primary contrast is explicit temporal linkage versus the equally costly positive entity linkage arm at exact equal within-domain edit counts. Each policy adds only its own one-dimensional candidate–incumbent log-odds gap to the five archived features. Apply the previous regularization and train on the opposite support-disjoint official TRAIN panel, with a whole-domain-exclusion sensitivity. The pooled native fit transfers to the independent MuSiQue and MultiHop-RAG temporal-news panels. Freeze the ranking decisions before evaluation. Advance the temporal arm only if the change versus entity linkage is positive on both native panels and gains at least +.002 in one panel with positive paired lower bound, and if it beats the archived action policy in that panel. This is an experiment on reused evaluation panels with fixed hypotheses. A favorable result requires a separate confirmation. Official dev and hidden test remain outside the experiment.

Report edits, first-place corrections and losses, nDCG@10, paired uncertainty, and physical inference costs. As a post hoc localization, count useful candidates selected under each policy in the previously frozen visible, recoverable, and unannotated strata. This localization never supplies features to the ranking policy. Prompt wording describes which evidence the binary verifier should use. It does not elicit a quotation as output.

Related work provides different implementations of explicit temporal matching. Q-TIE maps query constraints to intervals, and Eirew et al. fit ordered query events to a document timeline. MRAG ranks fine-grained evidence with semantic and temporal scores. This test isolates whether a positive temporal instruction adds information to an existing ranking decision at a fixed edit quota. The archival scope and equal-cost entity control are central to that comparison. [Q-TIE](https://aclanthology.org/2026.emnlp-main.2611/) · [Timeline-constrained retrieval](https://arxiv.org/abs/2611.04343) · [MRAG](https://aclanthology.org/2025.findings-emnlp.167/)

## Reproduction

```bash
python scripts/score_head_relation_binding.py --fixture "$HEAD_FIXTURE" --lock "$HEAD_LOCK" \
  --model "$QWEN3_RERANKER_06B" --checkpoint "$WORK/checkpoints" --output "$WORK/measured.json.gz"
python scripts/eval_head_relation_binding.py freeze --pair-scores "$PAIR_PREDICTIONS" \
  --prior-gate "$HEAD_QUERY_GATE" --prior-action "$EXPANDED_ACTIONS" --measured "$WORK/measured.json.gz" \
  --broad "$HEAD_CONFLICT_MEASUREMENT" --archive results/analysis --data-root "$RETECO_DATA" \
  --output "$WORK/predictions.json.gz"
python scripts/eval_head_relation_binding.py score --predictions "$WORK/predictions.json.gz" \
  --archive results/analysis --data-root "$RETECO_DATA" --external "$INDEPENDENT_DATA" \
  --visibility-audit results/analysis/head_excerpt_geometry_results_20261212.json.gz \
  --output "$WORK/results.json.gz"
```

## Results at the same text and edit budgets

| Panel | Unchanged order | Archived action | Broad support | Entity linkage | Temporal linkage | Temporal minus entity, shared-support 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RETECO TRAIN 183 | .33591 | .33578 | .33526 | .33350 | .33450 | +.00100 [−.00442, +.00676] |
| RETECO TRAIN 242 | .27935 | .30438 | .29708 | .29881 | .28805 | −.01077 [−.01398, −.00732] |
| Independent MuSiQue 192 | .66967 | .68720 | .65844 | .65697 | .65459 | −.00238 [−.01134, +.00574] |
| Independent temporal news 42 | .77152 | .75883 | .71992 | .71262 | .71262 | .00000 [.00000, .00000] |

The panels use **79, 115, 44, and 20 edits** in every action arm. Temporal linkage has **10/9**, **26/16**, **8/19**, and **4/13** correct/harmful first-place moves. The archived action has **14/11**, **24/16**, **19/5**, and **6/8**, respectively. In the 242-question panel the temporal policy finds two extra correct first places and still lowers domain-macro nDCG@10 by **.01633** against the archive. The single IOTA topic explains the sign of the temporal–entity contrast. Omitting IOTA gives **+.00094** vs entity and **−.00508** vs the archive. With target domains excluded from fitting, temporal minus entity is **+.00115** and **−.00001**, with both paired intervals crossing zero. The arm misses the advancement criterion.

### Where the policies disagree

| Panel | Useful and jointly visible in the exact original section | Selected by the archive | Selected with temporal linkage | Correct raw temporal comparisons with a relevant challenger | Correct raw temporal comparisons with a relevant incumbent |
| --- | ---: | ---: | ---: | ---: | ---: |
| RETECO TRAIN 183 | 17 | 5 | 3 | 25 / 49 | 39 / 70 |
| RETECO TRAIN 242 | 34 | 10 | 11 | 22 / 73 | 47 / 99 |
| Independent MuSiQue | — | — | — | 40 / 56 | 156 / 179 |
| Independent temporal news | — | — | — | 6 / 14 | 32 / 36 |

Each raw comparison uses the sign of the candidate–incumbent support gap on one pair with different binary judgments. A tie receives half credit. On MuSiQue, temporal and broad support each distinguish **196 of 235** pairs, yet the temporal policy chooses 21 new queries to edit at the same total budget. Editing those queries contributes **−.01599** relative to the archive. Abandoning the 21 old edits contributes **−.01339**. Choosing a different challenger on four queries that both policies edit contributes **−.00324**. Temporal news has a different pattern. The largest observed component, **−.03523**, comes from choosing a different challenger on six questions that both policies edit. These terms partition the observed difference and sum to it within each dataset. Pair accuracy evaluates measured comparisons. The edit decision also requires deciding which mistakes deserve the budget.

### Physical cost and checks

| Role | Calls/query | Prompt tokens/query | Scoring seconds/query | Queries/scoring second | Peak allocated GiB | GPU hours/1,000 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Broad support (previous measurement) | 3 | 1,302.22 | .1847 | 5.41 | 1.81 | .0513 |
| Entity linkage | 3 | 1,440.22 | .1964 | 5.09 | 1.83 | .0546 |
| Temporal linkage | 3 | 1,440.22 | .1981 | 5.05 | 1.83 | .0550 |

The two new arms used **3,954** physical decisions and **1,898,212** input tokens, with per-domain token counts and batch counts exactly equal. Inference took **259.97** synchronized GPU seconds and **277.82** seconds end to end on the RTX 4060 Laptop. Maximum reserved memory was **2.45 GiB**. The largest input used 1,512 tokens and no inputs were truncated. The two arms issued zero generated tokens and zero paid API calls. For a device priced at p per GPU hour, a run with the temporal arm alone adds about 0.0550p per 1,000 queries to the archived ranking stages.

An independent replay compared the old and new document rosters, edit caps, and token counts, exactly reproduced the archived broad-support decisions and scores, and checked that source-selection and candidate-selection contributions sum to each reported nDCG@10 difference. The 242-topic domain sensitivity and the large transfer gap favor separating the decision to open a query for a rank change from the decision between its candidates before adding another temporal prompt. The maintained official dev configuration remains at .40674.

[Measured logit bank](../results/analysis/head_relation_binding_measurement_20261212.json.gz) · [Frozen decisions](../results/analysis/head_relation_binding_predictions_20261212.json.gz) · [Results, uncertainties, and cost](../results/analysis/head_relation_binding_results_20261212.json.gz)
