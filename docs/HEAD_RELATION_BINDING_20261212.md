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
