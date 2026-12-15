Run python3 bench.py WORK with WORK/m2_scores and WORK/m2_{dataset}/{dataset}. Optional second argument points at a local experiments directory. CPU-only microbenchmark using precomputed BM25 term weights. Full ranks matching documents only (no zero padding), local ranks all 100. Checks score equality on the pool. Timings exclude index building, tokenization and neural inference. One warmup, three alternating measurements per query. Local Windows means in milliseconds: SciFact 16.54252 vs 0.60430, NFCorpus 2.30313 vs 0.23728.

## Server CPU run, 2026-12-15

| Dataset | Queries | Full mean ms | Pool mean ms | Full median ms | Pool median ms | Ratio of means |
|---|---:|---:|---:|---:|---:|---:|
| SciFact | 300 | 10.01286 | 0.32347 | 9.21973 | 0.29713 | 30.96x |
| NFCorpus | 323 | 1.32723 | 0.12881 | 0.34829 | 0.10921 | 10.30x |

Both datasets completed. The comparison checks lexical scores for the same 100 documents. The retrieval scopes differ. NFCorpus has a median ratio of only 3.19x. These figures describe the Python scoring and ranking component with precomputed weights. No end-to-end timing or production index comparison was performed.
