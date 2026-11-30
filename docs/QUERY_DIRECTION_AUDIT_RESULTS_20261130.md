# Query-update direction and radius: complete mechanism audit

This audit separates learned update direction from conservative update size. It follows the registered five-way protection study and uses its already-assessed native and external cohorts. It is an explicitly exploratory intervention. [Protocol](QUERY_DIRECTION_AUDIT_PROTOCOL_20261130.md) · [Original primary study](EVIDENCE_PRESERVING_QUERY_RESULTS_20261130.md)

For each query, construct the unit tangent from the frozen vector toward the ordinary pooled vector. For every guarded model, retain its exact per-query cosine displacement but substitute the pooled tangent direction. All four guards are tested. There are no fitted coefficients, selected radii, additional labels or checkpoint changes. The four new vector banks and full-corpus rankings are frozen before grading.

## Intervention and invariants

| Matched-radius counterfactual | Mean cosine displacement | Maximum radius error |
| --- | --- | --- |
| kl_guard_radius_e8 | 0.05721358 | 4.67e-09 |
| positive_guard_radius_e8 | 0.05229908 | 4.70e-09 |
| step_guard_radius_e8 | 0.04957546 | 5.71e-09 |
| embedding_guard_radius_e8 | 0.00217080 | 5.47e-09 |

All query vectors have unit norm within 1e-6. The six original arms reproduce every original score on every panel and metric exactly. The 450/242 panels cover thirteen domains and the historical 191 covers eight; external aggregation retains three MuSiQue hop strata and one temporal-news group. Document spaces, corpora and query manifests stay fixed.

## Complete first-stage results

| Arm | 242 nDCG | 242 R@100 | 191 nDCG | 191 R@100 | MuSiQue nDCG | MuSiQue R@100 | News nDCG | News R@100 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| frozen | 0.201090 | 0.617989 | 0.214054 | 0.639273 | 0.503884 | 0.812500 | 0.679154 | 0.984375 |
| pooled_e8 | 0.237070 | 0.609451 | 0.231844 | 0.660468 | 0.501684 | 0.780382 | 0.693945 | 0.968750 |
| kl_guard_e8 | 0.237019 | 0.624143 | 0.234502 | 0.659913 | 0.514552 | 0.797743 | 0.695110 | 0.968750 |
| positive_guard_e8 | 0.235853 | 0.629443 | 0.230161 | 0.663782 | 0.511626 | 0.791667 | 0.703810 | 0.968750 |
| step_guard_e8 | 0.234004 | 0.624315 | 0.230827 | 0.662385 | 0.513852 | 0.800347 | 0.700518 | 0.968750 |
| embedding_guard_e8 | 0.211956 | 0.621129 | 0.222548 | 0.650963 | 0.503788 | 0.812500 | 0.689255 | 0.984375 |
| kl_guard_radius_e8 | 0.236707 | 0.617820 | 0.230974 | 0.659913 | 0.506533 | 0.800347 | 0.696086 | 0.968750 |
| positive_guard_radius_e8 | 0.236077 | 0.625746 | 0.235409 | 0.662413 | 0.503905 | 0.782986 | 0.699121 | 0.968750 |
| step_guard_radius_e8 | 0.235337 | 0.625746 | 0.233365 | 0.662413 | 0.505329 | 0.785590 | 0.699456 | 0.968750 |
| embedding_guard_radius_e8 | 0.217134 | 0.625243 | 0.221144 | 0.651704 | 0.503600 | 0.812500 | 0.683953 | 0.984375 |

## Guarded direction minus matched-radius pooled direction

| Panel | Protection target | nDCG difference [95% CI] | Recall@100 difference [95% CI] |
| --- | --- | --- | --- |
| 242 | kl_guard | +0.000311 [-0.001552, +0.002356] | +0.006324 [-0.004293, +0.023139] |
| 242 | positive_guard | -0.000223 [-0.003577, +0.002831] | +0.003697 [-0.004293, +0.014297] |
| 242 | step_guard | -0.001333 [-0.005437, +0.002327] | -0.001431 [-0.004808, +0.000515] |
| 242 | embedding_guard | -0.005178 [-0.012100, +0.000445] | -0.004115 [-0.011292, +0.001648] |
| 191 | kl_guard | +0.003528 [-0.000142, +0.008041] | +0.000000 [-0.006250, +0.006250] |
| 191 | positive_guard | -0.005248 [-0.013629, +0.001427] | +0.001369 [-0.005833, +0.009405] |
| 191 | step_guard | -0.002538 [-0.010956, +0.004073] | -0.000028 [-0.007222, +0.006944] |
| 191 | embedding_guard | +0.001405 [-0.003028, +0.005779] | -0.000741 [-0.006204, +0.004171] |
| musique | kl_guard | +0.008018 [-0.001313, +0.017957] | -0.002604 [-0.007812, +0.000000] |
| musique | positive_guard | +0.007720 [+0.001159, +0.015372] | +0.008681 [-0.002604, +0.024306] |
| musique | step_guard | +0.008523 [+0.000177, +0.018310] | +0.014757 [+0.000000, +0.032118] |
| musique | embedding_guard | +0.000187 [-0.005269, +0.005907] | +0.000000 [-0.010417, +0.010417] |
| multihop_news | kl_guard | -0.000976 [-0.018465, +0.011159] | +0.000000 [+0.000000, +0.000000] |
| multihop_news | positive_guard | +0.004689 [+0.000809, +0.010215] | +0.000000 [+0.000000, +0.000000] |
| multihop_news | step_guard | +0.001061 [-0.013397, +0.011832] | +0.000000 [+0.000000, +0.000000] |
| multihop_news | embedding_guard | +0.005303 [-0.002173, +0.018520] | +0.000000 [+0.000000, +0.000000] |

On native panels the aggregate-positive guard changes Recall@100 by +0.00370 and +0.00137 relative to its radius-matched counterfactual; the intervals span zero. Its nDCG changes are -0.00022 and -0.00525. Much of the native recall recovery is reproduced by reducing the unregularized displacement.

On MuSiQue, the positive guard adds +0.00772 nDCG over its matched-radius direction [0.00116, 0.01537]. On temporal news it adds +0.00469 [0.00081, 0.01021], with unchanged Recall@100. Thus the evaluated external ranking gains contain a direction effect beyond update magnitude. The step guard also has a positive MuSiQue nDCG contrast; its native and temporal-news contrasts are mixed. Every target is retained in the table, including KL and embedding preservation.

These results give an observed separation of roles: conservative movement helps retain native evidence availability, while the direction learned under positive-set protection improves the evaluated external head ranking. The native direction effect remains small and mixed. The original step-versus-positive promotion gate stays failed. This intervention adds mechanism evidence to the measured primary outcomes; it is separate from new-data confirmation and from official competition evaluation.

## Actual and recomputed diagnostic cost

Constructing all four vector banks takes 0.908 seconds inside the measured preparation driver. The audit adds zero query-encoder forwards because it reuses cached outputs. Searching all ten arms takes 3.538 measured vector-search seconds on the RTX 4060 Laptop GPU; corpus-file setup and transfer take another 45.196 recorded setup seconds. Rank serialization, process startup and grading are separate CPU work.

Recomputing one matched-radius diagnostic uses three query encodings: frozen, pooled and the corresponding guarded model. A deployed guarded model still uses one. The table below sums the actual corresponding encoder profiles on the same 1,011 questions; it does not describe a one-input retrieval method.

| Diagnostic | Query inputs/query | Tokens/query | Recomputed encode s/query | Encode GPU h/1,000 | Sequential peak MiB |
| --- | --- | --- | --- | --- | --- |
| kl_guard radius diagnostic | 3 | 732.2 | 0.02778 | 0.00772 | 946.6 |
| positive_guard radius diagnostic | 3 | 732.2 | 0.02863 | 0.00795 | 946.6 |
| step_guard radius diagnostic | 3 | 732.2 | 0.02923 | 0.00812 | 946.6 |
| embedding_guard radius diagnostic | 3 | 732.2 | 0.02889 | 0.00802 | 946.6 |

Encoding uses the RTX 3090; search uses the RTX 4060 Laptop GPU. Generated tokens and API charges are zero. Hardware-hour monetary conversion uses each GPU’s actual rate. The complete public JSON preserves per-corpus search times, peaks, all five outcome metrics, every contrast, the fixed vector hashes, and the source-model profiles.

## Artifacts

Public result: `results/analysis/query_direction_radius_20261130.json`. Vector construction: `scripts/prepare_query_direction_audit.py`. Ranking and assessment: `scripts/eval_step_query_adapter.py`. The rank SHA is `0921e48be6eea0848a8d081c05a623d6252582423e5f16d806a93e73a4e5e7e2`. The complete original neural checkpoints and derived vector banks remain locally retained. The current official-dev reference remains 0.40674178096988606.

