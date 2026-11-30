# Query-relative representation selection: complete controlled test

A training-only audit finds that 88.51% of the variation retained by the original 32-direction null-state PCA comes from differences between query lists. The intervention subtracts the ten-document query mean before selecting those directions. [Registered protocol](QUERY_RELATIVE_STATE_PROTOCOL_20261130.md)

The control `global_centered_pair` subtracts the same mean but retains the original global PCA directions. `within_pair` chooses 32 directions after centering the fitting lists. Shuffled and pointwise variants share the centered features. Scalar/rank features, metric weights, C=0.1, encoder states, fitting questions and whole-domain exclusions remain fixed. The original global fits are reused with validated hashes.

## Representation audit

| Training fold | Within-query variance retained: global basis | Within-query variance retained: centered basis |
| --- | --- | --- |
| 0 | 88.592% | 91.174% |
| 1 | 88.690% | 91.466% |
| transfer | 88.871% | 90.918% |

The transfer global basis already retains 88.87% of within-query variation; the centered basis retains 90.92%. The large between-query variance fraction therefore coexists with substantial preservation of within-query variation. The decision experiment tests whether the additional retained directions help select beneficial exchanges.

## Native nDCG@10 with equal action counts

The 450 and 242 panels cover thirteen domains; the historical 191 covers eight. Scores average the observed domain means, and paired intervals resample source clusters within those domains. External MuSiQue averages three hop strata and temporal news uses its one registered query type.

| Policy | 450 | 242 | 191 |
| --- | --- | --- | --- |
| Starting order | 0.313467 | 0.279346 | 0.282119 |
| score_marginal | 0.316832 | 0.293314 | 0.286482 |
| null_pair | 0.316779 | 0.292893 | 0.280285 |
| global_centered_pair | 0.315006 | 0.291829 | 0.283178 |
| within_pair | 0.315091 | 0.296125 | 0.279658 |
| within_shuffled_pair | 0.304233 | 0.274933 | 0.279539 |
| within_point | 0.320473 | 0.299412 | 0.282787 |

The primary within-basis versus centered-global contrast on 242 is +0.004296 [-0.001014, +0.010826].

The primary within-basis versus centered-global contrast on 191 is -0.003519 [-0.012370, +0.004871].

The centered basis improves on the centered-global control on the 242 and decreases on the 191. The pointwise centered model outperforms the paired centered model on both held panels, which keeps a direct pointwise control central to the interpretation.

## Independent component transfer

This check uses the second fresh 96+32 block, shared with the query-budget experiment. Starting ranks are frozen dense top ten, rather than the full tuned-BGE fusion used in the earlier transfer report. The same ten excerpts receive one common Mixedbread pass. All classifiers reuse the full-450 native fits. Predictions from both studies are locked before assessing this block.

| Policy | MuSiQue fixed | MuSiQue count | News fixed | News count |
| --- | --- | --- | --- | --- |
| current | 0.535435 | 0.535435 | 0.715897 | 0.715897 |
| uniform | 0.535340 | 0.536901 | 0.715897 | 0.715897 |
| score_marginal | 0.537144 | 0.538705 | 0.715897 | 0.715897 |
| score_pair | 0.535602 | 0.537163 | 0.715897 | 0.715897 |
| full_pair | 0.529172 | 0.518633 | 0.704988 | 0.702504 |
| null_pair | 0.531955 | 0.518635 | 0.704988 | 0.702504 |
| shuffled_pair | 0.528605 | 0.530963 | 0.715897 | 0.715897 |
| null_point | 0.535602 | 0.537163 | 0.715897 | 0.715897 |
| global_centered_pair | 0.526067 | 0.521922 | 0.704988 | 0.715897 |
| within_pair | 0.520949 | 0.513373 | 0.702781 | 0.689111 |
| within_shuffled_pair | 0.522324 | 0.541955 | 0.715897 | 0.689939 |
| within_point | 0.518289 | 0.510128 | 0.702781 | 0.689111 |

Query-centered state selection reduces scores on both independent collections. The scalar-marginal control retains a small positive MuSiQue change. The representation finding is therefore reported as a measured information-selection property with a failed retrieval promotion test. The new basis is retained in the analysis record; the competition policy stays at its evaluated reference.

## Cost and reproducibility

| Collection | Reader inputs/query | Batches/query | Tokens/query | Scoring s/query | Queries/s | Peak MiB | GPU h/1,000 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| musique | 10 | 0.6250 | 1349.3 | 0.2145 | 4.66 | 1637.2 | 0.05959 |
| multihop_news | 10 | 0.6250 | 3409.8 | 0.3793 | 2.64 | 1761.4 | 0.10537 |

The common reader uses the RTX 4060 Laptop GPU, with zero generated tokens and zero API charge. All controls reuse that bank; extra classifier fitting and prediction are CPU work. Native extraction is reused from the prior study. Query encoding and vector search costs are separately reported in the query-adapter report. Reader load/driver seconds are preserved in each JSON. The shared ten-read scoring cost is counted once per deployed method, rather than once per control.

Use `prepare_query_relative_transfer.py` to freeze the dense-only excerpts, `extract_reranker_state.py --inputs` to capture the common states, and `replay_swap_projection.py rank --centered --native-cache` for native fitting. External inference uses `--native-fitted` instead. Run grading only after all ranks are locked. Public aggregates preserve every previous state control, scope, action count, interval and SHA.

Nullspace methods and representation interventions have prior foundations. The controlled contribution here concerns choosing a subspace after conditioning on the query and testing the resulting actual ranking decisions. [INLP](https://aclanthology.org/2020.acl-main.647/) · [Amnesic probing](https://aclanthology.org/2021.tacl-1.10/)

