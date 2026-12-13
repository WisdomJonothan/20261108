# Generated external-validation tables

Source: canonical official-gain caches `results/analysis/{scifact,nfcorpus}_official_depth_20261213.json.gz` and `{scifact,nfcorpus}_tuned_bge_official_20261213.json.gz`; FiQA from `results/analysis/fiqa_official_analysis_20261213.json`; model-pair rows from `results/analysis/bm25_depth_analysis_v5_20261213.json`, the three `qwen_*_analysis_20261213.json` files, and the three `qwen_bm25_*_analysis_20261213.json` files; recomputed by `scripts/render_external_tables.py`.

## Public BGE depth curves

| Dataset | Queries | K | Dense (score order) | BGE only | Equal z | Fixed-ref100 | RETECO λ |
|---|---:|---:|---:|---:|---:|---:|---:|
| SciFact | 300 | 30 | 0.74605 | 0.74544 | 0.77255 | 0.77268 | 0.77355 |
| SciFact | 300 | 50 | 0.74605 | 0.73787 | 0.77355 | 0.77158 | 0.76904 |
| SciFact | 300 | 60 | 0.74605 | 0.73836 | 0.77355 | 0.77158 | 0.76798 |
| SciFact | 300 | 75 | 0.74605 | 0.73692 | 0.77513 | 0.77325 | 0.76975 |
| SciFact | 300 | 100 | 0.74605 | 0.73260 | 0.77325 | 0.77325 | 0.77031 |
| NFCorpus | 323 | 30 | 0.39263 | 0.36293 | 0.39747 | 0.39418 | 0.39199 |
| NFCorpus | 323 | 50 | 0.39263 | 0.35760 | 0.39632 | 0.39621 | 0.39182 |
| NFCorpus | 323 | 60 | 0.39263 | 0.35450 | 0.39629 | 0.39685 | 0.39200 |
| NFCorpus | 323 | 75 | 0.39263 | 0.35155 | 0.39870 | 0.39790 | 0.39175 |
| NFCorpus | 323 | 100 | 0.39263 | 0.34475 | 0.39759 | 0.39759 | 0.38710 |

## Tuned BGE depth curves

| Dataset | K | BGE only | Equal z | Fixed-ref100 |
|---|---:|---:|---:|---:|
| SciFact | 30 | 0.73515 | 0.76834 | 0.77129 |
| SciFact | 50 | 0.72545 | 0.76840 | 0.76922 |
| SciFact | 60 | 0.72511 | 0.76842 | 0.76922 |
| SciFact | 75 | 0.71811 | 0.76992 | 0.77065 |
| SciFact | 100 | 0.71485 | 0.77065 | 0.77065 |
| NFCorpus | 30 | 0.35305 | 0.39551 | 0.39264 |
| NFCorpus | 50 | 0.34478 | 0.39580 | 0.39453 |
| NFCorpus | 60 | 0.33991 | 0.39620 | 0.39435 |
| NFCorpus | 75 | 0.33645 | 0.39658 | 0.39530 |
| NFCorpus | 100 | 0.32709 | 0.39456 | 0.39456 |

## Tuned − public paired change

| Dataset | K | Δ equal-z | 95% CI |
|---|---:|---:|---|
| SciFact | 30 | -0.00421 | [-0.01015, +0.00151] |
| SciFact | 50 | -0.00515 | [-0.01175, +0.00092] |
| SciFact | 60 | -0.00513 | [-0.01162, +0.00101] |
| SciFact | 75 | -0.00521 | [-0.01248, +0.00174] |
| SciFact | 100 | -0.00260 | [-0.00976, +0.00458] |
| NFCorpus | 30 | -0.00196 | [-0.00623, +0.00226] |
| NFCorpus | 50 | -0.00052 | [-0.00456, +0.00364] |
| NFCorpus | 60 | -0.00009 | [-0.00435, +0.00420] |
| NFCorpus | 75 | -0.00213 | [-0.00662, +0.00255] |
| NFCorpus | 100 | -0.00303 | [-0.00743, +0.00149] |

## Availability / normalisation (2×2, average effects)

| Dataset | Checkpoint | A 30/30 | B 30/100 | C 100/30 | D 100/100 | Scale | Candidate | Net |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| SciFact | public | 0.77255 | 0.77268 | 0.77346 | 0.77325 | -0.00004 | +0.00074 | +0.00070 |
| SciFact | tuned | 0.76834 | 0.77129 | 0.76820 | 0.77065 | +0.00271 | -0.00039 | +0.00232 |
| NFCorpus | public | 0.39747 | 0.39418 | 0.39987 | 0.39759 | -0.00278 | +0.00290 | +0.00012 |
| NFCorpus | tuned | 0.39551 | 0.39264 | 0.39749 | 0.39456 | -0.00290 | +0.00195 | -0.00095 |

## Headroom diagnostic (official gain)

| Dataset | Queries | Oracle K30 | Oracle K100 | Recall K30 | Recall K100 | Deep relevant share | BGE Δ | Fusion Δ | Fusion capture |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RETECO TRAIN | 1211 | 0.55468 | 0.71166 | 0.4963 | 0.6611 | 16.5% | -0.01330 | +0.00928 | 5.9% |
| SciFact | 300 | 0.94538 | 0.96204 | 0.9450 | 0.9617 | 1.7% | -0.01284 | +0.00070 | 4.2% |
| NFCorpus | 323 | 0.58493 | 0.69690 | 0.2746 | 0.3761 | 10.1% | -0.01818 | +0.00012 | 0.1% |
| FiQA | 648 | 0.69843 | 0.81247 | 0.6546 | 0.7811 | 14.0% | -0.01496 | +0.00228 | 2.0% |

## FiQA untouched test (648 queries, binary qrels)

| K | Dense (score order) | BGE only | Equal z |
|---:|---:|---:|---:|
| 30 | 0.44676 | 0.45784 | 0.48436 |
| 50 | — | — | 0.48557 |
| 60 | — | — | 0.48544 |
| 75 | — | — | 0.48642 |
| 100 | 0.44676 | 0.44288 | 0.48664 |

| A 30/30 | B 30/100 | C 100/30 | D 100/100 | Scale | Candidate | Total |
|---:|---:|---:|---:|---:|---:|---:|
| 0.48436 | 0.48532 | 0.48562 | 0.48664 | +0.00099 [-0.00144, +0.00359] | +0.00129 [-0.00022, +0.00308] | +0.00228 [-0.00068, +0.00537] |


## Model-pair transfer (official gain, paired query bootstrap)

| Dataset | First stage | Reranker | A: 30/30 | D: 100/100 | Scale | Candidate | Total |
|---|---|---|---:|---:|---:|---:|---:|
| SciFact | BM25 | BGE-M3 | 0.69742 | 0.69806 | -0.00294 [-0.00649, -0.00049] | +0.00357 [+0.00034, +0.00827] | +0.00064 [-0.00406, +0.00571] |
| NFCorpus | BM25 | BGE-M3 | 0.32344 | 0.33112 | +0.00292 [+0.00028, +0.00567] | +0.00476 [+0.00150, +0.00866] | +0.00768 [+0.00334, +0.01257] |
| FiQA | BM25 | BGE-M3 | 0.29949 | 0.31620 | +0.00475 [+0.00164, +0.00817] | +0.01197 [+0.00815, +0.01645] | +0.01672 [+0.01183, +0.02233] |
| SciFact | BM25 | Qwen3-Reranker-0.6B | 0.70099 | 0.71040 | +0.00096 [-0.00353, +0.00527] | +0.00844 [-0.00135, +0.02064] | +0.00940 [-0.00205, +0.02267] |
| NFCorpus | BM25 | Qwen3-Reranker-0.6B | 0.33673 | 0.34689 | +0.00198 [-0.00075, +0.00495] | +0.00818 [+0.00300, +0.01432] | +0.01016 [+0.00403, +0.01694] |
| FiQA | BM25 | Qwen3-Reranker-0.6B | 0.28435 | 0.30457 | +0.00701 [+0.00468, +0.00973] | +0.01321 [+0.00838, +0.01857] | +0.02022 [+0.01461, +0.02626] |
| SciFact | mxbai | Qwen3-Reranker-0.6B | 0.77030 | 0.77394 | +0.00230 [-0.00221, +0.00731] | +0.00134 [-0.00172, +0.00549] | +0.00364 [-0.00188, +0.00978] |
| NFCorpus | mxbai | Qwen3-Reranker-0.6B | 0.40460 | 0.40594 | +0.00124 [-0.00229, +0.00471] | +0.00011 [-0.00416, +0.00404] | +0.00135 [-0.00319, +0.00590] |
| FiQA | mxbai | Qwen3-Reranker-0.6B | 0.47361 | 0.47791 | +0.00255 [+0.00008, +0.00520] | +0.00176 [-0.00000, +0.00427] | +0.00430 [+0.00112, +0.00783] |


## RTX 3090 reranker cost (100 RETECO queries, five repeats, batch 8)

| K | Pairs | Tokens | Median seconds | s / query | s / 1000 pairs | Relative time | Tokens / query | Peak MiB |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 30 | 3000 | 1,219,755 | 28.09 | 0.281 | 9.4 | 0.316× | 12,198 | 1181 |
| 50 | 5000 | 2,036,713 | 54.77 | 0.548 | 11.0 | 0.616× | 20,367 | 1181 |
| 60 | 6000 | 2,445,770 | 73.31 | 0.733 | 12.2 | 0.825× | 24,458 | 1181 |
| 75 | 7500 | 3,058,394 | 72.21 | 0.722 | 9.6 | 0.813× | 30,584 | 1181 |
| 100 | 10000 | 4,096,778 | 88.87 | 0.889 | 8.9 | 1.000× | 40,968 | 1181 |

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
