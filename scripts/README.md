# Script entry points

Use commands from [REPRODUCE.md](../docs/REPRODUCE.md) with the matching
protocol, data and checkpoint. This directory retains experiment-specific
scripts so old reports remain reproducible.

| Task | Entry points |
| --- | --- |
| Check headline numbers | `check_claims.py` |
| Dense retrieval / index reuse | `run_dense_generic.py` |
| Original CE training | `train_ce.py`; its registered fusion comparison uses `train_ce_fusion.py` |
| Windowed reranking | `run_chunk_rerank.py` |
| Score fusion | `fuse_scores.py` |
| Frozen submission wrapper | `make_submission.py` |
| Query-only adapter training | `train_step_query_adapter.py` |
| Matched official training coverage | `prepare_query_coverage.py`, `train_query_coverage.py`, `replay_query_coverage.py` |
| Independent fixed-adapter encoding | `encode_fixed_query_adapters.py` |
| Coverage-study CE preparation / cost audit | `prepare_query_coverage_ce.py`, `audit_query_coverage_cost.py` |
| Rebuild latest report and figures | `build_query_coverage_report.py` |
| Rebuild document navigation | `build_repository_index.py` |
| Inventory duplicates and Markdown targets | `audit_repository_files.py` |
| Compile the frozen paper source | `md2tex.py` |

The eight older scripts synchronized on 2026-12-01 are retained for their
original studies: `build_constraint_response_pilot.py`,
`score_constraint_response_pilot.py`, `revise_constraint_response_pilot.py`,
`prepare_teacher_pilot.py`, `audit_qwen_samepool.py`,
`audit_fusion100_statistics.py`, `audit_candidate_oracles.py`, and
`analyze_trainval_alpha_stability.py`. Some use local paths and write outputs
at module execution time. They were syntax-checked during synchronization;
this maintenance work does not rerun their experiments or revise their claims.

The data-preparation and scoring commands are connected to the relevant
[protocol/result documents](../docs/README.md). A script without a direct
README invocation can still be an imported helper or a historical replay;
use the file audit and its original experiment before consolidating paths.
