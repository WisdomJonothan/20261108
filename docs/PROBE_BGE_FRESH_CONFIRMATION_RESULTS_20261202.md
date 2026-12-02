# Fixed two-probe BGE: fresh independent confirmation

All 234 complete prediction lists and score/cost banks were committed and pushed in `8c32c5a` before either fresh support-label set was scored. The protocol and model identities were locked earlier. No fitting, threshold search or policy change occurred on these questions.

| Independent benchmark | Questions | Original nDCG@10 | Two-probe | Paired change, 95% interval |
|---|---:|---:|---:|---|
| MuSiQue, equal two-/three-hop groups | 192 | 0.688632 | 0.692736 | +0.004104 [-0.000596, +0.009831] |
| Temporal news, query mean | 42 | 0.755132 | 0.755132 | 0 [0, 0] |

The registered joint advancement gate fails: both datasets needed positive changes and one needed at least +0.005. Two probes also trail the one-centroid control by 0.000481 / 0.000200. This closes the claim that the fixed two-direction policy gives a robust direction-specific transfer gain. These external figures are independent benchmark results, not RETECO's 13-domain competition score. The maintained official dev result stays **0.40674178096988606**.

The mechanism counterfactual supplies a more precise finding. In MuSiQue, +0.002562 of the +0.004104 change comes from using probe-pool normalization statistics on the **unchanged original candidate list**. Candidate availability at that new reference contributes +0.001542. Both components are zero on news. Thus a useful part of the observed retrieval-expansion effect is score calibration rather than newly recovered evidence. This counterfactual uses the shared research score bank; it is not a deployment method with the original system's execution budget.

Shared-support connected-component bootstraps give MuSiQue +0.004104 [-0.000558, +0.009743], with 117 components and a largest component of nine questions. News has 20 components, largest twelve, and zero change. The fresh results support retaining the internal native improvements as exploratory observations, while prioritizing a stronger semantic ranking signal over additional probe-angle or fusion-weight searches on these panels.

## Measured inference cost

No generative model or paid API was called. Prompt/output tokens are zero; encoder and cross-encoder input tokens are counted separately. One adapted query-encoder input is required per question. BGE reads one input per document window; batch forwards are shared across inputs and are not separate API calls.

| Cost | MuSiQue | Temporal news |
|---|---:|---:|
| Two-probe logical BGE window inputs / question | 107.27 | 1,325.69 |
| Two-probe logical BGE input tokens / question | 16,875 | 422,932 |
| Shared research union windows | 25,057 | 64,835 |
| Actual shared BGE batch forwards | 877 | 2,046 |
| Actual raw / padded BGE tokens | 3,932,801 / 6,776,619 | 20,674,048 / 21,191,436 |
| Shared BGE scoring seconds / question | 1.148 | 17.051 |
| Shared scoring throughput, windows / second | 113.69 | 90.53 |
| Peak PyTorch allocated / reserved MiB | 1,298.89 / 1,860 | 1,364.91 / 1,932 |
| Shared scoring GPU-hours / 1,000 questions | 0.319 | 4.736 |

Hardware: NVIDIA GeForce RTX 4060 Laptop GPU. Different document lengths explain much of the cost difference. These are measured **multi-arm union** scoring costs; single-arm latency was not separately timed and must not be presented as measured deployment latency. End-to-end retrieval/shared scoring/prediction took 1,122.31 seconds for all 234 questions. Query-encoder process startup plus both frozen/adapted controls took another 43.21 seconds; the adapted forward work itself took 1.027 seconds for 234 questions, 9,090 actual / 12,420 padded tokens, 15 batches, peak allocated 711.44 MiB.

There is no paid API bill. At a documented GPU rental tariff of R per GPU-hour, the measured shared scoring resource equivalents per thousand questions are 0.319R / 4.736R. Electricity and hardware depreciation were not metered. Full deployment monetary cost requires that tariff and single-arm end-to-end measurement.

Recompute the summary with `python scripts/report_probe_bge_confirmation.py`. All raw score banks, complete ranks, query/model hashes, encoder profiles, process clocks and bootstrap outputs are preserved under `results/analysis/probe_bge_confirmation_*_20261202*`. Official dev/test remained closed.
