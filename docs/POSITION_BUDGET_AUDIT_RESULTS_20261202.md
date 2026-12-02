# Query-budget numerical audit results, 2026-12-02

All 41 deterministic questions have identical real tokens across five arms. No relevance judgments were read; the primary backbone protocol remains frozen.

Default512/default2048 mean cosine: 0.9996203; cumulative-position control: 0.9997006. Mean gap reduction is 21.15%, below the registered 50% criterion; controlled minimum cosine 0.9993818 is below 0.99999. Position normalization alone therefore explains only part of the measured width sensitivity in this BF16/SDPA execution. Fixed-width position shift also changes vectors (mean cosine 0.9996500). These are numerical measurements, not ranking gains or a novel method.

The 433-question production comparison has 375 identical-token questions and 58 changed-token questions. Analyze these strata separately if interpreting the secondary query-budget ranking control. Do not change primary vectors based on this check.

Cost: 205 model inputs, 55 forward batches, 40320 real input tokens, 230912 padded tokens, zero generated tokens. Neural time 20.421s, driver 24.479s, loading 3.835s on RTX3090; peak allocated 3742.6 MiB. No paid API calls. This five-arm audit is not a deployable per-question latency benchmark.

Prior work and the original criterion are linked in POSITION_BUDGET_AUDIT_PROTOCOL_20261202.md. Full per-arm costs and vector comparisons are in results/analysis/position_budget_audit_20261202.json.
