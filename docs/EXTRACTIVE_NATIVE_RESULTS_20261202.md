# Frozen evidence expansion on the native RETECO panels

## Scope and result

The frozen external evidence-phrase expansion and survivor-restoration policies were evaluated on 433 historical training-panel questions. The 242-question panel covers thirteen domains; the 191-question panel covers eight. These are development panels with earlier experimental exposure. Neither is official dev or test. Query-adapter fitting excludes the corresponding domain group; the fixed BGE reranker retains its earlier native training exposure. This is a transfer experiment, not an entirely unseen-domain estimate for every component.

| Method | 242 domain-macro nDCG@10 | 191 domain-macro nDCG@10 |
| --- | ---: | ---: |
| Maintained historical system reference, different pipeline | 0.279346 | 0.282119 |
| Matched original dense + BGE | 0.282343 | 0.289329 |
| Expanded candidates and expanded dense scores | 0.288483 | 0.288762 |
| Restore survivor order, preserve newcomer positions | 0.282343 | 0.289894 |
| Expanded candidates, original dense scores | 0.282832 | 0.289109 |
| Original candidates, expanded dense scores | 0.285801 | 0.288615 |
| Expanded candidates, original dense, CE coefficient 2 | 0.290786 | 0.292458 |
| Expanded candidates, expanded dense, CE coefficient 2 | 0.293406 | 0.297668 |

Expansion changes are +0.006140, paired 95% family-bootstrap interval [-0.000295, +0.013326], and -0.000567 [-0.013257, +0.010723]. Restoration changes are 0 and +0.000565 [0, +0.001696]. Both primary policies miss the registered positive-on-both-panels and at-least-0.005-on-one-panel gate. Keep the maintained competition system unchanged. The coefficient-2 controls were calibrated during earlier external development and remain research controls; they are not a train-only-selected competition improvement.

Recall@100 is 0.640634 → 0.645827 and 0.659538 → 0.653288. Annotated-step coverage in the top ten is 0.475735 → 0.480948 and 0.492006 → 0.524642. The expansion improves step coverage on both panels while its document-ranking gains vary. The released JSON reports the annotated-query denominators for each step metric.

Domain effects vary. On the 242 panel the largest positive point changes include workplace +0.036915, law +0.029414 and cardano +0.014866; iota changes -0.021602. On the 191 panel history changes +0.009497 and monero -0.011645. Small domains strongly affect an equal-domain mean. These are reported differences, not inputs to a domain-specific policy.

## What changes in the rankings

A label-blind transition audit finds 915 / 752 newcomers across the original-to-expanded candidate sets. Only 6 / 4 newcomer documents reach the expanded top ten, across 3 / 4 questions. Nevertheless 90 / 75 questions change their ordered top ten, and 98 / 81 reorder surviving candidates somewhere in the full ranking. Restoration changes the original ordered top ten on only 5 / 6 questions. This explains its small native intervention range. It does not establish whether the newcomers were relevant; the next diagnostic measures that separately.

The generator produces invalid JSON for 37 / 38 questions. After exact-source and novel-word checks, 129 / 99 questions have no accepted phrase. Under the unchanged 512-token retrieval cap, appended phrases are entirely invisible for 15 / 11 questions. Original and expanded token sequences are identical for 144 / 110 questions, including empty expansions. Such pairs share the new original-query vector to preserve a genuine no-op.

Full-corpus retrieval replay has small numerical differences from archived vector execution. Original top-100 overlap totals are 24,148/24,200 and 19,064/19,100; the first three retrieval documents differ on four / one questions. Generation used the archived three excerpts. All arms in the new ranking comparison use the matched new retrieval execution.

## Measured costs

Hardware is the local RTX 4060 Laptop GPU, 8 GB. No hosted API was used. All 433 questions incur one Qwen2.5-1.5B generation call, including eventual no-op/invalid expansions. Total prompt tokens are 349,031 and generated tokens 6,241, averaging 806.1 and 14.4 per question. Generation model execution takes 739.82 s; the complete generation process takes 794.14 s, including imports, loading, prompt construction and checkpoint writes. Average full-phase latency is 1.834 s/question, throughput 0.545 questions/s, or 0.509 GPU-device hours per 1,000 questions. Peak generation allocation is 3,417.39 MiB and reserved memory 4,550 MiB.

For the complete shared candidate-union experiment BGE processes 151,929 windows in 4,961 forward batches, 36,179,815 input tokens and 41,286,856 padded tokens. Scoring takes 1,376.18 s; the scorer reports 1,747.22 s total, while the outer rerank stage including process startup and final rank writing takes 1,830.17 s. This is 350.9 window inputs and 11.46 amortized batches/question, or 0.2379 scorer questions/s using its reported total. Peak allocation is 1,297.07 MiB and reserved memory 1,708 MiB. These are encoder forwards, not additional generative calls.

Query-encoder research execution processes 866 paired inputs through each of three states, 2,598 total inputs and 716,817 unpadded tokens. Neural encoding takes 48.10 s total with 14.03 s setup; peak allocation is 924.95 MiB. A deployed question would use two query views with its appropriate held-domain adapter rather than all three research states. Exact full-corpus search takes 52.25 s summed across domains; corpus-file loading and a complete outer retrieval-process clock were not captured.

Summing measured complete generation, outer shared reranking, encoder setup/execution and search gives 2,738.69 s, or 6.325 s/question and 1.757 shared-device hours/1,000 questions. This is an additive measured-stage total for the multi-arm experiment, not a measured end-to-end deployment latency. It excludes unmeasured corpus-loading overhead and includes scoring shared across controls. Sequential stage memory peaks must not be added. Monetary cost per 1,000 questions is the relevant GPU hourly rate multiplied by measured device hours, plus hosting charges if applicable; no hourly tariff was supplied. Per-question token/window counts and generation timings are preserved in the ranking and extraction artifacts.

## Reproduction and record

Protocol: [EXTRACTIVE_NATIVE_PROTOCOL_20261202.md](EXTRACTIVE_NATIVE_PROTOCOL_20261202.md). Complete frozen ranks and results are `results/analysis/native_entity_rankings_20261202.json.gz` and `native_entity_expansion_20261202.json.gz`. The label-blind audit is `native_entity_transition_audit_20261202.json`.

```powershell
python scripts/native_entity_pipeline.py grade --root D:/RETECO --work D:/RETECO/experiments/native-entity-expansion-20261202 --output results/analysis/native_entity_expansion_20261202.json.gz
python scripts/audit_native_entity_transfer.py --work D:/RETECO/experiments/native-entity-expansion-20261202 --output results/analysis/native_entity_transition_audit_20261202.json
```

Official dev remains the separately verified 0.4067418 from 519 queries. The manuscript/PDF remains the earlier 0.3581 snapshot. Independent MuSiQue results and the present native results have different question sets and denominators and remain separate.
