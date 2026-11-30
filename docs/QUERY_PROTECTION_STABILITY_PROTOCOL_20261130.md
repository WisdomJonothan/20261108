# Multi-seed stability and end-to-end query protection

The single-seed protection study is complete. Aggregate-positive protection recovers native Recall@100 relative to ordinary eight-epoch adaptation while retaining most nDCG gains. Its native nDCG gains over the frozen encoder are +0.03476 and +0.01611. The original step-specific promotion gate fails, so this follow-up concentrates on the simpler positive-set guard and includes KL preservation as a strong control. [Prior primary results](EVIDENCE_PRESERVING_QUERY_RESULTS_20261130.md)

## Fixed objectives, seeds and fitting data

Compare `pooled`, `positive_guard` and `kl_guard` at exactly eight epochs with seeds 431, 432 and 433. Retain all original optimizer settings, architecture, 131,072 trainable parameters, candidate IDs, official supervision and whole-domain exclusions. Seed 431 reuses its archived nine checkpoints after matching the fit/query-domain manifests and checkpoint hashes. Seeds 432 and 433 each fit the same three objectives on folds 0, 1 and full-450 transfer: eighteen new fits in total. No assessment score chooses an epoch, seed, coefficient or model. All existing results and attempts remain retained.

The seed controls initialize adapters, dropout and question order. For each seed, the three objectives share identical initialization and token/padding/update budgets. Reusing seed 431 adds zero training updates. Training uses only the original 450 RETECO questions, giving 221 or 229 questions for each domain-excluded native model. Document embeddings remain fixed.

## Fresh independent confirmation

Reserve 96 new MuSiQue questions by scanning forward after 352 positions per hop stratum until 32 new normalized texts per stratum are selected, and 32 new temporal-news questions at positions 232–263. Validate IDs and normalized texts against earlier positions. Pre-inference checking found repeated MuSiQue question texts, so the deterministic scan skips repeats and records every skipped ID and final position; no outcome is inspected for this decision. The source corpora remain the same 21,100 and 609 documents. Use the same fresh questions for every seed and objective. Freeze the complete prediction matrix before grading this block. Previous external blocks retain their original development/confirmation roles.

Primary component contrasts are positive protection versus ordinary pooled adaptation, for nDCG@10 and Recall@100 on both native held panels and both independent collections. KL and the original frozen query model are controls. Report every seed, seed mean, standard deviation and minimum/maximum paired gain, with equal observed-domain or fixed-hop weights. The 242 panel covers thirteen domains, and the historical 191 covers eight. Add source-cluster paired intervals conditional on seed-averaged predictions, and a joint seed/source bootstrap that resamples seeds globally and source clusters within each fixed domain/stratum. Do not multiply the question count by the seed count as if they were independent observations. Record all declared contrasts regardless of sign.

## End-to-end integration

Use the same frozen, task-tuned BGE checkpoint and the published document-window and query-processing recipe for a matched dense-plus-CE fusion check. This is the frozen paper pipeline; the maintained 0.40674178096988606 competition system has additional evidence/rank-agreement stages and keeps its own reference table.

On the fresh external block compare a two-by-two design: frozen versus adapted top-100 candidate sets, crossed with frozen versus adapted dense scoring on each set. Score the union of needed documents with the same CE, then use the existing within-query z-normalization and equal weighting. The baseline reranking budget is 100 documents per query, and the union is a shared experimental cache. Keep each deployed arm's actual window counts and input tokens separate from the shared-cache execution cost. Report CE-only and fused rankings, Recall@100, and per-seed outcomes. This distinguishes candidate membership from fusion scoring without changing the CE.

Before any official-dev query-adapter evaluation, complete the declared native and fresh external checks. An official-dev follow-up, if warranted by the complete evidence, uses an explicitly frozen configuration and reports every registered seed without selecting the best dev seed. No new official-dev score is claimed from component or independent-data improvements. Official test remains separate.

## Execution and cost

Use isolated local and server experiment directories. New seeds can run on separate idle GPUs; do not stop or change unrelated jobs. Each encoder retains one query-model input per deployed query, with no generated tokens. Profile training, encoding and corpus search separately, including input/padded tokens, elapsed times, throughput, memory, and hardware-specific GPU-hours per thousand questions. Reused seed-431 training cost is historical, with zero new updates reported explicitly. CE inference and fusion have their own full-pipeline cost table. All prices use actual machine rates when supplied; otherwise report measured GPU-hours and zero API charges.
