# Fixed-document query adaptation: first-stage results and budget curve

The study changes only the query encoder while retaining every original document vector. It measures first-stage retrieval against the complete original corpora. Official dev remains at the maintained 0.40674178096988606 reference; the component scores below are separate from that system score. [Two-epoch protocol](STEP_QUERY_ADAPTER_PROTOCOL_20261130.md) · [Budget protocol](QUERY_BUDGET_PROTOCOL_20261130.md)

The original 450 fitting questions define 128-document groups containing all official positives and fixed dense hard negatives. Rank-eight updates train only query/value projections in the final four encoder blocks, with 131,072 trainable parameters. Whole-domain exclusion is reused for native evaluation; full-450 fits transfer to independent data. Mean-positive, pooled-positive and step-group objectives use identical inputs, optimization and initialization. The matched frozen encoder uses the same BF16 query inference and 512-token input.

Aggregation averages the observed domain means. The 450 and 242 native panels cover thirteen domains; the historical 191 panel covers eight domains. MuSiQue averages its three equally weighted hop strata; temporal news has one registered query type. These component panels are distinct from the official thirteen-domain dev score. Step coverage is evaluated on questions with available step annotations. All reported 95% intervals use source-cluster resampling within the fixed observed domains or strata.

## Initial two-epoch comparison

| Objective | 242 nDCG | 242 R@100 | 191 nDCG | 191 R@100 | MuSiQue nDCG | MuSiQue R@100 | News nDCG | News R@100 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| frozen | 0.201090 | 0.617989 | 0.214054 | 0.639273 | 0.472810 | 0.768229 | 0.781085 | 1.000000 |
| mean | 0.204298 | 0.621130 | 0.216582 | 0.645037 | 0.478827 | 0.768229 | 0.776331 | 1.000000 |
| pooled | 0.204306 | 0.621130 | 0.216707 | 0.645037 | 0.479034 | 0.768229 | 0.776918 | 1.000000 |
| steps | 0.203767 | 0.621130 | 0.216031 | 0.645037 | 0.477056 | 0.765625 | 0.776331 | 1.000000 |

Pooled versus frozen on 242: nDCG@10 +0.003217 [+0.001225, +0.005601]; Recall@100 +0.003142 [+0.000062, +0.008379].

Pooled versus frozen on 191: nDCG@10 +0.002654 [-0.001525, +0.006606]; Recall@100 +0.005764 [+0.000000, +0.015347].

The pooled objective gives small positive native changes. Step grouping gives exactly equal Recall@100 to pooled training on both native held panels, so the registered step-specific advancement gate fails. The first external block is the same new 96+32 population used in the projection study, with retrieval scores kept separate from the full reranking pipeline.

## Registered 2/8/16-epoch curve

Both objectives follow a single sixteen-epoch trajectory with frozen snapshots after two and eight. All budgets are reported. Fresh confirmation uses the next 96 MuSiQue questions at positions 288–319 per hop and 32 temporal-news questions at positions 168–199. These labels never select a checkpoint. The zero-update native vectors are bitwise identical to the earlier run. The separately retrained two-epoch snapshot has small numerical differences from the first fits; it is reported as an independent rerun rather than an exact tensor reproduction.

| Objective/budget | 242 nDCG | 242 R@100 | 191 nDCG | 191 R@100 | MuSiQue nDCG | MuSiQue R@100 | News nDCG | News R@100 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| frozen | 0.201090 | 0.617989 | 0.214054 | 0.639273 | 0.535435 | 0.806424 | 0.715897 | 1.000000 |
| pooled_e2 | 0.204357 | 0.621130 | 0.216707 | 0.646426 | 0.539459 | 0.809896 | 0.718445 | 1.000000 |
| pooled_e8 | 0.237070 | 0.609451 | 0.231526 | 0.660468 | 0.525254 | 0.788194 | 0.686943 | 0.973958 |
| pooled_e16 | 0.226545 | 0.562954 | 0.221051 | 0.576061 | 0.534832 | 0.766493 | 0.675038 | 0.937500 |
| steps_e2 | 0.203805 | 0.621130 | 0.216031 | 0.645037 | 0.539891 | 0.809896 | 0.715936 | 1.000000 |
| steps_e8 | 0.231564 | 0.615759 | 0.234932 | 0.656024 | 0.523190 | 0.791667 | 0.694607 | 0.973958 |
| steps_e16 | 0.221990 | 0.532632 | 0.224524 | 0.584258 | 0.534418 | 0.772569 | 0.678444 | 0.937500 |

Eight-epoch pooled versus frozen on 242: nDCG@10 +0.035980 [+0.016149, +0.057288]; Recall@100 -0.008537 [-0.034383, +0.014305].

Eight-epoch pooled versus frozen on 191: nDCG@10 +0.017473 [+0.003392, +0.031384]; Recall@100 +0.021195 [-0.000419, +0.043307].

Eight-epoch pooled versus frozen on musique: nDCG@10 -0.010181 [-0.035447, +0.016176]; Recall@100 -0.018229 [-0.049479, +0.013021].

Eight-epoch pooled versus frozen on multihop_news: nDCG@10 -0.028954 [-0.063728, +0.004654]; Recall@100 -0.026042 [-0.067708, +0.000000].

Eight epochs improve head ranking on both historical native panels, while Recall@100 decreases on one. Sixteen epochs reduce native Recall@100 on both. The second fresh external block loses nDCG and Recall@100 at eight and sixteen epochs for both objectives. This establishes an observed head-ranking versus evidence-availability tradeoff under frozen document embeddings. Step-average supervision follows the same overall pattern. The measured mean query cosine displacement for pooled training grows from 0.000379 at two epochs to 0.074512 at eight and 0.270931 at sixteen. This is an association within the budget curve; the follow-up tests evidence preservation as a targeted intervention.

## Training and inference cost

![Complete registered budget curve with paired intervals](../results/analysis/query_adapter_budget_curve_20261130.svg)

The figure plots changes relative to each panel's frozen encoder. Every registered budget and both objectives are shown; intervals resample source clusters within fixed domains or hop strata. Generate the SVG/PNG with `scripts/plot_query_adapter_budget.py` from the public budget JSON.

| Study | Fits | Training seconds | Training query inputs | Peak allocated MiB |
| --- | --- | --- | --- | --- |
| two_epoch | 9 | 115.13 | 5400 | 818.2 |
| budget | 6 | 621.34 | 28800 | 818.2 |

| Encoder | Inputs / batches per query | Tokens/query | Encode s/query | Encode queries/s | Encode peak MiB | Encode GPU h/1,000 | Search GPU h/1,000 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| two_epoch frozen | 1 / 0.0633 | 244.0 | 0.01125 | 88.9 | 937.9 | 0.00312 | 0.00021 |
| two_epoch pooled | 1 / 0.0633 | 244.0 | 0.01087 | 92.0 | 946.6 | 0.00302 | 0.00009 |
| two_epoch steps | 1 / 0.0633 | 244.0 | 0.00984 | 101.6 | 946.6 | 0.00273 | 0.00009 |
| budget pooled_e8 | 1 / 0.0633 | 244.0 | 0.00920 | 108.7 | 946.6 | 0.00256 | 0.00010 |
| budget pooled_e16 | 1 / 0.0633 | 244.0 | 0.00921 | 108.6 | 946.6 | 0.00256 | 0.00010 |
| budget steps_e16 | 1 / 0.0633 | 244.0 | 0.01014 | 98.6 | 946.6 | 0.00282 | 0.00010 |

Costs cover each full 1,011-query panel, including 883 native and 128 external questions. Long native questions dominate that mix. Encoding uses the shared RTX 3090 with a 20% allocator cap; complete-corpus search uses the RTX 4060 Laptop GPU. Hardware times are reported separately. There is one query-model input, zero generated tokens and zero API charge per question. Document vectors are an unchanged setup cache. The audit records real and padded tokens, batches, memory, throughput, vector drift, objective-level matched budgets and training hashes. A monetary estimate multiplies each hardware-specific GPU-hour quantity by its actual rate. Checkpoint loading, disk setup and process startup are outside the measured encoding/search loops.

## Follow-up and artifacts

The observed tradeoff motivates a fixed eight-epoch comparison of pooled training, KL distribution preservation, an aggregate-positive probability floor and a per-step probability floor. It is registered before training and uses another new external block. [Evidence-preservation protocol](EVIDENCE_PRESERVING_QUERY_PROTOCOL_20261130.md)

Public files: `results/analysis/query_adapter_two_epoch_20261130.json`, `query_adapter_budget_20261130.json` and `query_adapter_cost_audit_20261130.json`. The first-stage ranking and vector hashes are frozen before external scoring. The evaluator reports every domain/hop stratum and paired source-cluster 95% interval.

Implementation: `prepare_step_query_adapter.py`, `train_step_query_adapter.py`, `eval_step_query_adapter.py` and `audit_query_adapter_results.py`. The training vectors/checkpoints and full ranking traces are retained under the local experiment roots. The official competition dev/test remain separate from these diagnostic panels.

