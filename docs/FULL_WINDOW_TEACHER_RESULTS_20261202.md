# Full-window 4B specialist capacity pilot

The frozen specialist scored all **5,368 canonical document windows**, twice: title question and complete question. There are 21 deterministic historical training-panel questions, one per domain/panel: thirteen from the 242 panel and eight from the 191 panel. Every arm keeps the same original 100 candidates and exact BGE-tokenizer document windows. Complete scores and ranks were pushed in `85dd1fb` before the pilot labels were scored.

| Historical TRAIN diagnostic | Queries | Canonical BGE CE alone | 4B title alone | 4B full question alone | BGE dense fusion | 4B full dense fusion |
|---|---:|---:|---:|---:|---:|---:|
| 242-panel sample | 13 | 0.389413 | 0.320658 | 0.320136 | 0.403700 | 0.378566 |
| 191-panel sample | 8 | 0.096001 | 0.070035 | 0.091441 | 0.095905 | 0.093441 |

Full-question minus canonical BGE standalone is **−0.069277 / −0.004560**. Full-question minus specialist-title is **−0.000522 / +0.021406**. The predeclared capacity screening gate fails. Removing iota from the first sample keeps the full-question versus BGE change negative (−0.067095). Probability-based fusion, retained from the identical forwards as a score-shape control, also does not establish the registered primary gain.

This closes this exact 4B full-window configuration as a teacher candidate. It does not trigger student distillation or an expanded effectiveness run. The sample is a small, repeatedly used native training-panel diagnostic; its absolute scores are not the maintained official-dev **0.40674178**. Machine-readable results retain all per-domain values and a domain-resampling interval as a sensitivity analysis. With one question per domain, the within-domain query interval is explicitly left unset rather than reporting a zero-width interval from degenerate resampling. The earlier project found weaknesses in excerpt-based 4B scoring; reading every matched window has now also been tested explicitly. Query/document prompt preflight found at most 853 body tokens, so the registered 2,560-token budget did not discard document windows in this sample.

## Cost measured on one RTX 3090

The two query arms together made **10,736 single-sequence forwards** and read **3,711,696 prompt tokens**, with zero generated tokens. Average per question, both research arms combined: 511.24 scoring inputs and 176,747 prompt tokens. Each deployed arm would use half the window-input count on this sample; its separate timing was not measured.

Measured neural scoring took **1,087.16 seconds**, or 51.77 seconds/question for both arms, at **9.88 window inputs/second**. Complete scorer process time was **1,145.54 seconds**, or 54.55 seconds/question; measured model loading was **9.20 seconds**. Peak allocated/reserved memory was **7,801.30 / 7,872 MiB**. The two-arm scoring resource equivalent is **14.38 GPU-hours per thousand questions**, excluding shared corpus construction and upstream retrieval. No paid API is called; at a stated rental tariff R/GPU-hour this stage corresponds to 14.38R per thousand questions. Electricity and depreciation are not metered.

Next work separates two useful threads: prepare grounded temporal training correspondence carefully, and run the frozen retrieval/reranking core on complete independent BRIGHT corpora with no parameter selection. A stronger teacher must first earn its place on matched inputs; model size alone is not the promotion criterion.

Artifacts: `results/analysis/full_window_teacher_{reservation,rankings,scores,results}_20261202*`. Predict/grade commands are separated in `scripts/eval_full_window_teacher.py`; preparation and fully instrumented scorer are committed alongside the locked protocol.
