# Generated external-validation tables

Source: `results/analysis/external_depth_analysis_combined_20261213.json`, `results/analysis/ce_depth_timing_3090_20261213.json`, `results/analysis/semeval_stability_audit_20261213.json`, `results/analysis/headroom_diagnostic_20261213.json`.

## BEIR depth curves

| Dataset | Queries | K | Dense | BGE only | Equal z | Global CV | RETECO λ transfer |
|---|---:|---:|---:|---:|---:|---:|---:|
| scifact | 300 | 30 | 0.74728 | 0.74544 | 0.77255 | 0.77261 | 0.77349 |
| scifact | 300 | 50 | 0.74728 | 0.73787 | 0.77355 | 0.76934 | 0.76904 |
| scifact | 300 | 60 | 0.74728 | 0.73828 | 0.77355 | 0.76948 | 0.76812 |
| scifact | 300 | 75 | 0.74728 | 0.73692 | 0.77513 | 0.77321 | 0.76975 |
| scifact | 300 | 100 | 0.74728 | 0.73260 | 0.77325 | 0.76976 | 0.77054 |
| nfcorpus | 323 | 30 | 0.39464 | 0.36432 | 0.39984 | 0.40180 | 0.39446 |
| nfcorpus | 323 | 50 | 0.39464 | 0.35906 | 0.39876 | 0.40258 | 0.39423 |
| nfcorpus | 323 | 60 | 0.39464 | 0.35623 | 0.39930 | 0.39945 | 0.39432 |
| nfcorpus | 323 | 75 | 0.39464 | 0.35338 | 0.40106 | 0.39806 | 0.39390 |
| nfcorpus | 323 | 100 | 0.39464 | 0.34697 | 0.40040 | 0.39675 | 0.38994 |

## Paired changes vs equal-z

| Dataset | K | CV − equal | 95% CI | RETECO λ − equal | 95% CI |
|---|---:|---:|---|---:|---|
| scifact | 30 | +0.00007 | [-0.00327, +0.00369] | +0.00094 | [-0.00164, +0.00421] |
| scifact | 50 | -0.00420 | [-0.00994, +0.00025] | -0.00451 | [-0.01060, +0.00116] |
| scifact | 60 | -0.00407 | [-0.00969, +0.00021] | -0.00542 | [-0.01174, +0.00050] |
| scifact | 75 | -0.00192 | [-0.00493, +0.00015] | -0.00538 | [-0.01167, +0.00050] |
| scifact | 100 | -0.00349 | [-0.01041, +0.00225] | -0.00271 | [-0.00819, +0.00282] |
| nfcorpus | 30 | +0.00195 | [-0.00205, +0.00668] | -0.00539 | [-0.00894, -0.00210] |
| nfcorpus | 50 | +0.00382 | [-0.00071, +0.00896] | -0.00453 | [-0.01047, +0.00106] |
| nfcorpus | 60 | +0.00014 | [-0.00530, +0.00611] | -0.00498 | [-0.01083, +0.00041] |
| nfcorpus | 75 | -0.00300 | [-0.00768, +0.00188] | -0.00717 | [-0.01245, -0.00234] |
| nfcorpus | 100 | -0.00365 | [-0.00897, +0.00190] | -0.01046 | [-0.01705, -0.00443] |

## Depth and normalization

| Dataset | Equal K30 | Equal K100 | Depth Δ | 95% CI | Fixed-ref K30 | Fixed-ref Δ |
|---|---:|---:|---:|---|---:|---:|
| scifact | 0.77255 | 0.77325 | +0.00070 | [-0.00411, +0.00627] | 0.77268 | +0.00013 |
| nfcorpus | 0.39984 | 0.40040 | +0.00056 | [-0.00391, +0.00516] | 0.39692 | -0.00292 |

## Headroom diagnostic (true depth oracle over retrieved pool)

| Dataset | Queries | Depth oracle K30 | Depth oracle K100 | Depth oracle Δ | Recall K30 (domain macro) | Recall K100 (domain macro) | Deep relevant share | BGE Δ | Fusion Δ | Fusion capture |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RETECO TRAIN | 1211 | 0.55468 | 0.71166 | +0.15698 | 0.4963 | 0.6611 | 16.5% | -0.01330 | +0.00928 | 5.9% |
| SciFact | 300 | 0.94538 | 0.96204 | +0.01667 | 0.9450 | 0.9617 | 1.7% | -0.01284 | +0.00070 | 4.2% |
| NFCorpus | 323 | 0.58678 | 0.69696 | +0.11018 | 0.2746 | 0.3761 | 10.1% | -0.01735 | +0.00056 | 0.5% |

## RTX 3090 reranker cost (30 RETECO queries, batch 16)

| K | Pairs | Tokens | Median seconds | s / query | s / 1000 pairs | Relative time | Tokens / query | Peak MiB |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 50 | 1500 | 608,769 | 56.18 | 1.873 | 37.5 | 0.523× | 20,292 | 2530 |
| 60 | 1800 | 730,239 | 64.48 | 2.149 | 35.8 | 0.601× | 24,341 | 2530 |
| 100 | 3000 | 1,221,289 | 107.35 | 3.578 | 35.8 | 1.000× | 40,710 | 2530 |

## SemEval frozen-artifact stability

| Check | Count / n | Rate | Wilson 95% |
|---|---:|---:|---|
| exact_reference | 17/26 | 65.4% | [0.462, 0.806] |
| exact_evidence_order | 17/26 | 65.4% | [0.462, 0.806] |
| exact_evidence_set | 24/26 | 92.3% | [0.759, 0.979] |
| exact_final_order | 14/26 | 53.8% | [0.355, 0.712] |
| exact_final_set | 20/26 | 76.9% | [0.579, 0.890] |

- 100-question subset, three reads: byte-identical = **True**, SHA-256 `701604848f1ce92cc0bb6756e8b2387b85fdfa3a911e9c1b0409c616c8b58008`.
- Live repeats: 1; blocker: the six frozen cross-encoder checkpoints are present locally, but the original Qwen3-8B/4B and 8B-scale reranker checkpoints needed by the full live chain are absent.
- The 100-question check verifies deterministic artifact replay, not model stability.
