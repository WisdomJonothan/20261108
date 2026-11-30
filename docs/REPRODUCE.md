# Reproducing the frozen system from nothing

This is the path the paper's 0.3581 row comes from. Every stage writes files with
a fingerprint sidecar, so a re-run either reproduces or refuses — it never
silently reuses a mismatched cache.

Hardware used: one RTX 4060 Laptop (8 GB), 15.8 GB RAM, Windows 11. Wall-clock
numbers below are from that machine; the GPU steps are the only slow ones.

```bash
export PYTHONUTF8=1          # official tools open files with the locale codec
PY=/d/anaconda/python.exe    # the interpreter that has torch 2.7.0+cu126 + transformers
```

## 0. Data

Official release, unpacked to `data/track1_tempo/<domain>/` with
`documents.jsonl`, `examples_{train,dev}.jsonl`, `qrels_{train,dev}.txt`,
`qrels_steps_{train,dev}.txt` for each of the 13 domains.
`results/corpus_manifest.json` records 1,167,159 deduplicated documents.
`scripts/fetch_missing_train.py` exists because an early download was missing the
train shards of cardano/law/quant/travel/workplace.

## 1. Dense first stage (GPU, ~2-3 h for the full corpus)

```bash
for d in <13 domains>; do
  $PY scripts/run_dense_generic.py --index-data data/track1_tempo/$d --split dev \
      --model models/mxbai-embed-large-v1 --tag mxbai --pooling mean \
      --query-prefix "Represent this sentence for searching relevant passages: " \
      --topk 100 --work emb --out runs/dense_mxbai_${d}_dev.trec \
      --meta results/dense_mxbai_${d}_dev.json
done
```

Writes `runs/dense_mxbai_<domain>_dev.trec` plus a `doc_emb_*.npy.fp.json`
sidecar binding model, pooling, max length, dtype and document count. A cache
without a sidecar is adopted once (provenance `adopted-legacy`) and refused
afterwards if the inputs change. Expected dev: **0.2943** domain-macro.

## 2. Supervised cross-encoder (GPU, ~55 min for 2 epochs on an RTX 4060 laptop)

The training groups are published, so this step is optional. To train from the
published groups, skip straight to `train_ce.py` (they are its inputs,
`results/ce_train_groups_<domain>.jsonl`: 1,071 groups over 1,071 training
queries).

Rebuilding them needs a **train-split** dense run
(`runs/dense_<tag>_<domain>_train.trec`), which section 1 does not produce: it
only runs the dev split. Add this pass first:

```bash
for d in <13 domains>; do
  $PY scripts/run_dense_generic.py --index-data data/track1_tempo/$d --split train \
      --model models/mxbai-embed-large-v1 --tag mxbai --pooling mean \
      --query-prefix "Represent this sentence for searching relevant passages: " \
      --topk 100 --work emb --out runs/dense_mxbai_${d}_train.trec \
      --meta results/dense_mxbai_${d}_train.json
done
$PY scripts/build_ce_train_groups.py --domains <13 domains> --run-tag mxbai --k 100
# -> results/ce_train_groups_<domain>.jsonl (dense top-100 candidates + labels)
```

```bash
$PY scripts/train_ce.py --domains <13> \
    --model models/bge-reranker-v2-m3 \
    --loss possum --sampler uniform --q-mode title --q-cap 256 \
    --win 250 --stride 192 --window-mode max --max-windows 3 --max-len 320 \
    --pool-chunk 32 --freeze-layers 8 --epochs 2 --lr 1.5e-5 --warmup-frac 0.08 \
    --seed 17 --val-frac 0.12 --val-queries 4 --val-metric mean \
    --val-qids results/val_qids_e2.json \
    --tag v2m3_pool8_e2
```

`best/` is chosen on the cross-encoder's own ordering over held-out training
queries: `--val-frac 0.12` holds out 12% of each domain's groups and
`--val-queries 4` scores at most four of them per domain, which is the 45-query
split used here. `--val-qids results/val_qids_e2.json` pins exactly which queries
(the fraction-based split depends on a shuffle). The frozen artifact selected
epoch 1 on the plain mean (0.3029 against 0.3012); that run predates domain-macro
logging. The current code writes both numbers every epoch and
`--val-metric domain_macro` selects on the official aggregation instead; on every
later arm the two criteria pick the same epoch, so no reported number depends on
which one is chosen.

## 3. Re-rank dev + fuse + score (GPU, ~35 min; CPU, seconds)

```bash
bash ops/final_eval.sh sft_e2bc results/ce_ft/v2m3_pool8_e2/best title 256 1 1
```

which is, per domain: `run_chunk_rerank_qvar.py` -> `fuse_scores.py --norm z
--wa 1 --wb 1` -> `validate_submission.py --detie` -> `score_run.py` ->
`aggregate_scores.py` -> `bootstrap_compare.py` against zero-shot, against the
frozen arm and `dev_multievidence.py`.

Expected: frozen **0.3581**, zero-shot CE z 1:1 **0.3249**, dense **0.2943**,
paired gain **+0.0332** [+0.0192, +0.0472].


## 3b. Frozen replacement study (2026-11-20)

The frozen-baseline re-verification and the bounded replacement protocol have
their own artefacts:

* `scripts/freeze_baseline.py` -> `results/FROZEN_BASELINE_20261120.json`:
  re-scores the 13 committed dev runs and pins sha256 for the runs, dense runs,
  qrels, examples, evaluation scripts and the checkpoint.
* `scripts/build_replacement_candidates.py` -> `results/replacement_v2/candidates_dev.json`:
  the frozen candidate rule (dense top-20 union full-query CE top-20, minus the
  frozen top-10, ordered by best rank, capped at 3, compared with ranks 8-10).
  It never reads qrels.
* `scripts/eval_replacement_pilot.py --mode oracle-fixed` -> `results/replacement_v2/oracle_fixed_dev.json`:
  the oracle over exactly that candidate/swap scope (dev ceiling 0.3769).
* `scripts/benchmark_pairwise_replacement_v2.py` -> `results/replacement_v2/exp_*.json`:
  the Direct / Context / per-document / active arms, one swap per query,
  threshold 0, cost and paired-bootstrap reported per arm.
* `scripts/reranker_control.py` -> `results/replacement_v2/reranker_controls_dev.json`:
  Qwen3-Reranker-4B controls over the same 13-document pool.
* `configs/replacement_study_20261120.json`: every frozen choice (prompts,
  truncations, merge rule, threshold, model, continuation rule).
* `scripts/make_report.py` assembles `results/replacement_v2/REPORT.md`.
* `scripts/summarize.py` -> `summary_dev.json` / `SUMMARY_DEV.md` (per-domain tables),
  `scripts/compare_arms.py` -> `compare_ctx_vs_direct.json` (paired Direct vs Context),
  `scripts/score_cost.py` -> `SCORE_COST.md` (score/cost table, ablations, gate),
  `scripts/ablate_decisions.py` -> `ablations_dev.json`,
  `scripts/gate_fit.py` -> `gate_eval.json`,
  `scripts/make_budget_candidates.py` + budget runs -> `exp_budget_cap{1,2}.json`,
  `scripts/budget_from_cache.py` -> `budget_cache_dev.json` (budget curve replayed
  from one prediction cache),
  `scripts/make_cases.py` -> `CASES_DEV.md`.

### Verification on a CPU (no GPU, no weights)

Two checks make the tables auditable from a clean checkout:

```bash
# 1. rebuild every ranking, macro, swap count, point total and bootstrap CI
python scripts/replay_replacement.py          # add --quick to skip the 10k bootstrap
# -> "RESULT: replay matches every committed number"; exits non-zero otherwise

# 2. reranker inference check (needs the weights and a GPU)
python scripts/verify_reranker.py --root . --per-domain 2     --model models/Qwen3-Reranker-4B
# -> results/replacement_v2/reranker_verify.json
```

`replay_replacement.py` reads only committed artefacts plus the official dev
qrels in `data/track1_tempo/<domain>/qrels_dev.txt`; `PROVENANCE.json` records
the model shard hashes, library versions and GPU used for the runs it checks.

A note on `check_claims.py`: it compares registered numbers with their source
JSON fields. Claims marked `in_paper=True` are additionally checked against the
current paper source. The gate covers those registered numeric claims; prose
and unregistered README/report numbers need their own review.

## 4. Submission

See `docs/SUBMISSION.md` (runbook + `ops/submit_all.sh` + manifest). The
synthetic test replay is reproducible byte for byte:
`WORK_ROOT=results/test_replay` rebuilds the frozen iota file with
md5 `a210d92a9f06317cbb2a17adf22387a2`.

## What is *not* reproducible, and why

* The 12% train-internal split used before `--val-qids` existed depended on a
  shuffle seeded by the code path; `results/val_qids_e2.json` pins the split used
  from 2026-11-10 onward.
* The Phase 11 out-of-fold weights were fit on 45 queries (SE ~0.02); they are
  reported as a sensitivity check, not as the system.
* Seed ensembling was tried and rejected (`results/ENSEMBLE.md`).

## 2026-11-30 query and state experiments

The three complete result reports are [query adaptation](QUERY_ADAPTER_RESULTS_20261130.md),
[reversal projection](SWAP_PROJECTION_RESULTS_20261130.md), and
[query-relative state selection](QUERY_RELATIVE_STATE_RESULTS_20261130.md).
Keep first-stage component scores, full-system external transfer, and official
development scores in their respective tables. The historical 191-query panel
contains eight domains; the 450 and 242 panels contain thirteen.

Use the original thirteen corpus caches, official training qrels/step files,
archived fifth-ranker excerpt inputs/scores under `tmp`, and frozen dense train
runs. Local raw data, models and private excerpts stay outside the public Git
tree. The preparation commands pin ID order and vector hashes. Independent
corpora and their original author support labels are prepared by the reserved
transfer scripts; inference reads only texts/candidates. Every phase writes to
a fresh output directory.

```text
python scripts/prepare_step_query_adapter.py --archive tmp --data data/track1_tempo --emb emb --runs runs --transfer transfer/musique transfer/multihop_news --output query-prepared
python scripts/train_step_query_adapter.py --prepared query-prepared --model models/mxbai-embed-large-v1 --output query-two-epoch
python scripts/train_step_query_adapter.py --prepared query-prepared --model models/mxbai-embed-large-v1 --output query-budget --epochs 16 --objectives pooled steps --snapshots 2 8
python scripts/train_step_query_adapter.py --prepared query-prepared --model models/mxbai-embed-large-v1 --output query-guards --epochs 8 --objectives pooled kl_guard positive_guard step_guard
python scripts/eval_step_query_adapter.py rank --vectors query-budget --prepared query-prepared --data data/track1_tempo --emb emb --runs runs --transfer transfer/musique transfer/multihop_news --output query-ranks.json.gz
python scripts/eval_step_query_adapter.py grade --ranks query-ranks.json.gz --data data/track1_tempo --external data/external_evidence_20261129 --output query-summary.json
```

Each external block has its own prepared manifest. Use `prepare_projection_transfer.py`
with `--purpose projection`, `query_budget`, or `query_guard`, and the previous
plan for that collection. Reuse the corpus vectors only after validating their
corpus and ordered-document fingerprints. The query preparation `--reuse`
option links the same fitting vectors while replacing only evaluation queries.
For the state follow-up, reuse `extract_reranker_state.py --archive tmp` output;
`replay_swap_projection.py rank --centered --native-cache` validates and reuses
the global fits. Transfer uses `--native-fitted`. Full instructions and all
control definitions are in the linked protocols. Freeze every ranking before
opening a new block's grading result. The cost audit accepts experiment roots
containing `server-results/summary.json` and `retrieval-ranks.json.gz`.

The literature amendment adds `embedding_guard` to the eight-epoch objective
list. All five controls can be trained in one invocation with the current
trainer. The actual amendment ran its three extra folds separately, verified
identical query/fit manifests and bitwise-identical frozen vectors, then
merged only the vector banks for assessment. Use
`audit_query_evidence_preservation.py` for the conditional evidence-mass and
five-way cost audit. It uses domain-excluded vectors on the original fixed
fitting pools; complete-corpus recall comes from the retrieval evaluator.
The direction/radius follow-up uses `prepare_query_direction_audit.py` on
those cached outputs and reports its three-input diagnostic budget separately
from the guarded encoder's single deployed query input.

## 2026-11-30 three-seed protection and fixed-CE integration

The [registered design](QUERY_PROTECTION_STABILITY_PROTOCOL_20261130.md) and
[complete result report](QUERY_STABILITY_AND_FUSION_RESULTS_20261130.md) retain
all objectives and seeds. The local root is
`D:/RETECO/experiments/query-stability-20261130`; the server root is
`/homeC/wujiaheng/RETECO_query_stability_20261130_3fddd3b`.
Use a fresh experiment directory for replay. Paths below are relative to a
project root with the previous study's caches available. `original-prepared`
and `original-guard-checkpoints` denote the archived seed-431 protection study,
not newly fit substitutes. The fitting-manifest hash is
`b690db70f7c131007dbbd4d5f63480f1b087b220cb8c4a80d4046c133eac371c`.

Prepare both transfer collections with `prepare_projection_transfer.py
--purpose query_stability`, the original external source directory, and all
prior transfer plans in `--previous-plan`. MuSiQue now scans after position
352 per hop, deterministically skipping duplicate normalized texts; news uses
temporal positions 232–263. Corpus files and document vectors are linked from
the earlier collections after content/ordered-ID validation. The 128 new
IDs and every selection fingerprint are in the public cost audit. Keep the
complete previous block history for the exclusion checks.

```text
python scripts/prepare_step_query_adapter.py --archive tmp --data data/track1_tempo --emb emb --runs runs --transfer query-stability/musique query-stability/multihop_news --reuse original-prepared --output query-stability/prepared-v2
python scripts/train_step_query_adapter.py --prepared query-stability/prepared-v2 --model models/mxbai-embed-large-v1 --output query-stability/seed431 --epochs 8 --seed 431 --objectives pooled positive_guard kl_guard --reuse-fits original-guard-checkpoints --reuse-prepared original-prepared
python scripts/train_step_query_adapter.py --prepared query-stability/prepared-v2 --model models/mxbai-embed-large-v1 --output query-stability/seed432 --epochs 8 --seed 432 --objectives pooled positive_guard kl_guard
python scripts/train_step_query_adapter.py --prepared query-stability/prepared-v2 --model models/mxbai-embed-large-v1 --output query-stability/seed433 --epochs 8 --seed 433 --objectives pooled positive_guard kl_guard
python scripts/merge_query_seed_vectors.py --seed-vectors query-stability/seed431 query-stability/seed432 query-stability/seed433 --output query-stability/merged-vectors
python scripts/eval_step_query_adapter.py rank --vectors query-stability/merged-vectors --prepared query-stability/prepared-v2 --data data/track1_tempo --emb emb --runs runs --transfer query-stability/musique query-stability/multihop_news --compression-level 1 --fusion-output query-stability/fusion-union-inputs.private.json.gz --output query-stability/retrieval-ranks.json.gz
```

Before grading, rerank the frozen baseline and the union using the **same**
checkpoint (`results/ce_ft/v2m3_pool8_e2/best`, weights SHA256
`0227ff42dca10494dde631590b8a45fc659f1fa92e54a4aa25e87acacd24e682`).
For the CE worker, `transfer-data` contains the prepared corpus files at
`{musique,multihop_news}/documents.jsonl`. It is a common read-only parent,
not an additional corpus or extra training input. The union run reuses all
already scored baseline documents. Freeze the complete factorial matrix
before opening any fresh-block metric.

```text
python scripts/prepare_query_fusion_baseline.py --prepared query-stability/prepared-v2 --vectors query-stability/merged-vectors --transfer query-stability/musique query-stability/multihop_news --output query-stability/fusion-baseline-inputs.private.json.gz
python scripts/score_query_fusion_ce.py --inputs query-stability/fusion-baseline-inputs.private.json.gz --data-root transfer-data --model results/ce_ft/v2m3_pool8_e2/best --output query-stability/fusion-baseline-ce.json.gz
python scripts/score_query_fusion_ce.py --inputs query-stability/fusion-union-inputs.private.json.gz --data-root transfer-data --model results/ce_ft/v2m3_pool8_e2/best --cache query-stability/fusion-baseline-ce.json.gz --output query-stability/fusion-union-ce.json.gz
python scripts/replay_query_adapter_fusion.py rank --inputs query-stability/fusion-union-inputs.private.json.gz --ce-cache query-stability/fusion-union-ce.json.gz --output query-stability/fusion-ranks.json.gz
python scripts/eval_query_seed_stability.py --ranks query-stability/retrieval-ranks.json.gz --data data/track1_tempo --external data/external_evidence_20261129 --output query-stability/stability-summary.json
python scripts/replay_query_adapter_fusion.py grade --ranks query-stability/fusion-ranks.json.gz --external data/external_evidence_20261129 --output query-stability/fusion-summary.json
```

For actual deployment timing, extract the predetermined seed-431 positive
joint arm and score it without a shared cache. The new helper reproduces the
original private timing-input SHA256
`f82ae6130409549f86d94815296d1a3479545e1d2b5f5d6eac8537e0265cd147`.
The frozen query encoder can be profiled on the baseline CE input packet.
The all-query numerical reference uses the original prepared query order
(a packet with `rows = prepared['queries']`) and the same encoder utility.
Keep validation outputs named as in the experiment root: canonical rerank
metadata for each collection, corpus-content audit, and batching audit.
Those are required inputs to the cost aggregator, alongside the measured
encoder passes. They verify corpus equivalence, canonical scoring and the
separation between timing passes and locked predictions.

```text
python scripts/prepare_query_ce_profile.py --inputs query-stability/fusion-union-inputs.private.json.gz --arm positive_guard_s431 --output query-stability/positive431-timing-inputs.private.json.gz
python scripts/score_query_fusion_ce.py --inputs query-stability/positive431-timing-inputs.private.json.gz --data-root transfer-data --model results/ce_ft/v2m3_pool8_e2/best --output query-stability/positive431-timing-ce.json.gz
python scripts/encode_fixed_query_adapters.py --inputs query-stability/fusion-baseline-inputs.private.json.gz --model models/mxbai-embed-large-v1 --output query-stability/external-query-reference
python scripts/audit_query_seed_cost.py --experiment query-stability --output query-stability/cost-audit.json
python scripts/audit_probability_retrieval_boundary.py --experiment query-stability --output query-stability/probability-boundary-audit.json
```

Archive the four summary JSONs under their published
`results/analysis/query_protection_*` / `query_probability_boundary_*` names.
The plots and narrative tables are reproducible from those committed files:

```text
python scripts/plot_query_seed_stability.py --stability results/analysis/query_protection_stability_20261130.json --fusion results/analysis/query_protection_fusion_20261130.json --output-dir plots
python scripts/build_query_seed_report.py --output docs/QUERY_STABILITY_AND_FUSION_RESULTS_20261130.md
python scripts/check_claims.py
```

New training totals 740.805 measured GPU-seconds; seed-431 training is reused
with zero new updates. The joint uncertainty calculation resamples seeds
globally and source clusters within fixed domains/hops. Keep component,
external pipeline and official-dev scores in separate tables. Prediction
matrices are hash-locked, and private source text/weights stay outside Git.

## 2026-11-30 fixed-candidate final-ranking objectives

The [training protocol](FUSION_QUERY_CORRECTION_PROTOCOL_20261130.md) precedes
the eighteen new fits; the [result report](FUSION_QUERY_CORRECTION_RESULTS_20261130.md)
records its failed confirmation gate. Reuse the preceding study's exact query
manifest and fixed external CE cache. This round uses the previously assessed
128-question block as development; its reserved fresh block remains unopened.
The local root is `D:/RETECO/experiments/fusion-query-correction-20261130`, and
the server root is `/homeC/wujiaheng/RETECO_fusion_query_20261130_d64a182`.

First freeze all 450 complete training top-100 lists and canonical CE logits.
The existing 128-document training pools contain all of those top-100 IDs.
Here each CE input's dataset key is its RETECO domain, so `--data-root` is the
original `data/track1_tempo` directory. The checkpoint/window recipe is the
same as in the preceding section. Use fresh output paths throughout.

```text
python scripts/prepare_query_fusion_targets.py build --prepared query-stability/prepared-v2 --runs runs --output fusion-query/targets
python scripts/score_query_fusion_ce.py --inputs fusion-query/targets/ce-inputs-0.private.json.gz --data-root data/track1_tempo --model results/ce_ft/v2m3_pool8_e2/best --output fusion-query/targets/ce-cache-0.json.gz
python scripts/score_query_fusion_ce.py --inputs fusion-query/targets/ce-inputs-1.private.json.gz --data-root data/track1_tempo --model results/ce_ft/v2m3_pool8_e2/best --output fusion-query/targets/ce-cache-1.json.gz
python scripts/prepare_query_fusion_targets.py attach --prepared query-stability/prepared-v2 --ce-cache fusion-query/targets/ce-cache-0.json.gz fusion-query/targets/ce-cache-1.json.gz --output fusion-query/targets
python scripts/train_step_query_adapter.py --prepared query-stability/prepared-v2 --model models/mxbai-embed-large-v1 --fusion-targets fusion-query/targets --output fusion-query/seed431 --epochs 8 --seed 431 --objectives dense_ndcg_guard fusion_ndcg_guard
```

Repeat the last command with seed/output 432 and 433. Each command fits six
models, retaining the same whole-domain query exclusions. Target file SHA256
is `df9f14aebae1e5447c71c14ba54fac5fcfa1693939e59d0bd5edcaa3351e306c`.
The target-array metadata retains both CE score-row hashes and the exact
input population. Pairwise nDCG includes swaps with only one member in ten,
uses population-standardized dense/CE scores over the complete 100, and adds
the unchanged full-128 reference KL. No sampled-group normalization is used.

```text
python scripts/replay_query_fusion_objectives.py rank --experiment fusion-query --prior query-stability --output fusion-query/correction-ranks.json.gz
python scripts/replay_query_fusion_objectives.py grade --ranks fusion-query/correction-ranks.json.gz --external data/external_evidence_20261129 --output fusion-query/correction-summary.json
python scripts/audit_query_fusion_transfer.py --experiment fusion-query --prior query-stability --prepared query-stability/prepared-v2 --output fusion-query/native-transfer-audit.json
```

The primary/frozen/archived controls share fixed candidates and CE values.
Correction arms need two query encodings; Recall@100 stays constant. The
native diagnostic excludes domains from query adaptation, while the fixed CE
has prior RETECO training exposure. Keep that distinction in interpretation.

After the gate failed, the separate [radius audit](FUSION_QUERY_RADIUS_AUDIT_20261130.md)
fixed its interventions before calculation. It adds no fitting or fresh
questions. The three-input matched-radius budget is a diagnostic, and the
original two-input corrections retain their separate cost table.

```text
python scripts/audit_fusion_query_radius.py rank --experiment fusion-query --prior query-stability --output fusion-query/radius-ranks.json.gz
python scripts/audit_fusion_query_radius.py grade --ranks fusion-query/radius-ranks.json.gz --external data/external_evidence_20261129 --output fusion-query/radius-summary.json
python scripts/audit_query_training_coverage.py --prepared query-stability/prepared-v2 --data data/track1_tempo --runs runs --output fusion-query/training-coverage-audit-v2.json
python scripts/summarize_fusion_query_correction.py --experiment fusion-query --prior-cost results/analysis/query_protection_cost_audit_20261130.json --cost-output fusion-query/cost-summary.json --report-output docs/FUSION_QUERY_CORRECTION_RESULTS_20261130.md
python scripts/plot_query_fusion_objectives.py --summary fusion-query/correction-summary.json --native fusion-query/native-transfer-audit.json --output-dir plots
python scripts/check_claims.py
```

The train-only inventory records 1,210 eligible official queries, all 450
existing fitting questions, and the one History question whose top-100 plus
39 positives needs 131 slots. Its ID/source manifest is preparation for a
future data-coverage comparison; expanded-data training was not started in
this round. Full development results, every calibration control, native step
coverage, paired intervals and measured-stage cost projections are archived.


## 2026-11-30 official training coverage and matched update budgets

The coverage study is now complete. Earlier sections describe their own
historical gates; this study has a separate passing gate and fresh 48+32
confirmation block. Its full protocol and results are in
`QUERY_DATA_COVERAGE_PROTOCOL_20261130.md` and
`QUERY_DATA_COVERAGE_RESULTS_20261130.md`. The local archive is
`D:/RETECO/experiments/query-data-coverage-20261130`; its remote counterpart
is `/homeC/wujiaheng/RETECO_query_coverage_20261130_069c56c`.
Use new output paths; the tools intentionally reject overwriting run artifacts.

Reuse the original fitting pools/query manifest from the protection study,
all corpus vectors and the original mxbai mean-pooling recipe. `--reference`
is the prior server root containing `results-s431`, `results-s432` and
`results-s433`, not a checkpoint selected from this study. The current
preparation's query SHA remains
`b3109112cbf9bb2e3e95d96ec51b4f0e2c47caeb0a5ee80012bd1599addf52e4`.

```text
python scripts/prepare_query_coverage.py --original query-stability/prepared-v2 --inventory results/analysis/query_training_coverage_20261130.json --data data/track1_tempo --emb emb --runs runs --output query-coverage/prepared
python scripts/train_query_coverage.py --prepared query-coverage/prepared --model models/mxbai-embed-large-v1 --reference query-stability --output query-coverage/seed431 --seed 431
python scripts/train_query_coverage.py --prepared query-coverage/prepared --model models/mxbai-embed-large-v1 --reference query-stability --output query-coverage/seed432 --seed 432
python scripts/train_query_coverage.py --prepared query-coverage/prepared --model models/mxbai-embed-large-v1 --reference query-stability --output query-coverage/seed433 --seed 433
python scripts/replay_query_coverage.py merge --experiment query-coverage --output query-coverage/merged-vectors
python scripts/eval_step_query_adapter.py rank --vectors query-coverage/merged-vectors --prepared query-coverage/prepared --data data/track1_tempo --emb emb --runs runs --transfer query-stability/musique query-stability/multihop_news --output query-coverage/retrieval-ranks.json.gz --fusion-output query-coverage/fusion-inputs.private.json.gz
python scripts/replay_query_coverage.py grade --ranks query-coverage/retrieval-ranks.json.gz --data data/track1_tempo --external data/external_evidence_20261129 --role development --output query-coverage/coverage-summary.json
```

The scripts check matching update/input/domain exposure counts and exactly
threefold budget expansion. Pool and vector integrity, original-prefix
agreement and all seed/fold sampler audits are archived in the public
`query_coverage_integrity_*`, `query_coverage_preparation_*`,
`query_coverage_sampling_checks_*` and `query_coverage_replay_checks_*` files.
The full fitting manifest SHA is
`1f7fc5fd2933a7b30dc687b4da44ee94806941c8406ab9b4f60dbcd2b3113d2f`.

Score the development union with the canonical fixed BGE checkpoint and
`score_query_fusion_ce.py`. Its optional cache argument can reuse the exact
previously scored question/document/window triples, as in the retained
local `fusion-ce.json.gz`; new work is counted separately. Freeze final
fusion ranks before their assessment:

```text
python scripts/replay_query_coverage.py fusion-rank --inputs query-coverage/fusion-inputs.private.json.gz --ce-cache query-coverage/fusion-ce.json.gz --output query-coverage/fusion-ranks.json.gz
python scripts/replay_query_coverage.py fusion-grade --ranks query-coverage/fusion-ranks.json.gz --external data/external_evidence_20261129 --role development --output query-coverage/fusion-summary.json
```

Only after the registered primary gate passes, reserve the fresh block with
`prepare_projection_transfer.py --purpose query_coverage`. Supply all five
previous MuSiQue plan paths to `--previous-plan` for the normalized-text/ID
exclusion audit. The public confirmation manifest records every chosen ID,
source checksum, forward-scan position and corpus checksum. The dataset
options use the same official downloaded external files as preceding studies.

For each new transfer directory, `load_examples` reads its selected question
text, and the plan supplies its hop/domain group. Build the label-free encoder
packet in this order (MuSiQue then news); the following executable example
reproduces the original manifest hash without reading relevance labels:

```python
from pathlib import Path
import json
import sys
sys.path.insert(0, 'scripts')
from lib_reteco import load_examples
from replay_independent_evidence_tail import digest, write

base = Path('query-coverage/confirmation')
(base/'prepared').mkdir(parents=True, exist_ok=True)
rows = []
for dataset in ('musique', 'multihop_news'):
    plan = json.loads((base/dataset/'transfer-plan.json').read_text())
    group = {r['qid']: r['group'] for r in plan['topic_manifest']}
    ids, texts = load_examples(base/dataset/'data/track1_tempo'/dataset, 'transfer')
    rows.extend({'dataset': dataset, 'domain': group[q], 'qid': q,
                 'query': text, 'size': 'external'} for q, text in zip(ids, texts))
assert digest(rows) == 'b04324d785bf2b1990455ce425ed84a4bec75dd842fed6d4785964a50292192e'
write(base/'query-inputs.private.json.gz', {'rows': rows, 'query_sha256': digest(rows)})
write(base/'prepared/prepared.json.gz', {'queries': rows, 'query_sha256': digest(rows),
      'fit_sha256': '1f7fc5fd2933a7b30dc687b4da44ee94806941c8406ab9b4f60dbcd2b3113d2f',
      'document_cache_provenance': {}})
```

Run `encode_fixed_query_adapters.py` for each seed, giving the four original
`small-transfer-e8.pt`, `small-transfer-e24.pt`, `large-transfer-e8.pt`,
`large-transfer-e24.pt` checkpoints as `--adapter NAME=PATH`. Their names
must be `small_e8`, `small_e24`, `large_e8`, `large_e24`. There is no new
training on fresh queries. `merge-confirmation` validates every checkpoint
SHA against the pre-existing training outputs. Use the original fixed
corpus vector caches when searching the selected questions.

```text
python scripts/replay_query_coverage.py merge-confirmation --experiment query-coverage --confirmation query-coverage/confirmation --output query-coverage/confirmation/merged-vectors
python scripts/eval_step_query_adapter.py rank --vectors query-coverage/confirmation/merged-vectors --prepared query-coverage/confirmation/prepared --data data/track1_tempo --emb emb --runs runs --transfer query-coverage/confirmation/musique query-coverage/confirmation/multihop_news --output query-coverage/confirmation/retrieval-ranks.json.gz --fusion-output query-coverage/confirmation/fusion-inputs.private.json.gz
python scripts/prepare_query_coverage_ce.py split --inputs query-coverage/confirmation/fusion-inputs.private.json.gz --output query-coverage/confirmation/ce-inputs
python scripts/score_query_fusion_ce.py --inputs query-coverage/confirmation/ce-inputs/ce-shard-0.private.json.gz --data-root query-stability/data/track1_tempo --model results/ce_ft/v2m3_pool8_e2/best --output query-coverage/confirmation/ce-shard-0.json.gz
python scripts/score_query_fusion_ce.py --inputs query-coverage/confirmation/ce-inputs/ce-shard-1.private.json.gz --data-root query-stability/data/track1_tempo --model results/ce_ft/v2m3_pool8_e2/best --output query-coverage/confirmation/ce-shard-1.json.gz
python scripts/prepare_query_coverage_ce.py merge --inputs query-coverage/confirmation/fusion-inputs.private.json.gz --scores query-coverage/confirmation/ce-shard-0.json.gz query-coverage/confirmation/ce-shard-1.json.gz --output query-coverage/confirmation/fusion-ce.json.gz
python scripts/replay_query_coverage.py fusion-rank --inputs query-coverage/confirmation/fusion-inputs.private.json.gz --ce-cache query-coverage/confirmation/fusion-ce.json.gz --output query-coverage/confirmation/fusion-ranks.json.gz
```

The canonical CE scorer reads `--data-root/DATASET/documents.jsonl`.
Reuse the unchanged corpora from the stability study, arranged in that
layout; all fresh transfer-plan/corpus checksums must match those bytes.
The split helper also creates the predetermined
`primary-timing.private.json.gz` and `frozen-timing.private.json.gz` packets,
each containing exactly 100 documents per question. Score each without an
inherited cache into `primary-timing-ce.json.gz` / `frozen-timing-ce.json.gz`.
Keep those timing predictions separate from the locked shared-score ranks.

Publish/check the prediction locks before either fresh grading command:

```text
python scripts/replay_query_coverage.py grade --ranks query-coverage/confirmation/retrieval-ranks.json.gz --data data/track1_tempo --external data/external_evidence_20261129 --role confirmation --output query-coverage/confirmation/coverage-summary.json
python scripts/replay_query_coverage.py fusion-grade --ranks query-coverage/confirmation/fusion-ranks.json.gz --external data/external_evidence_20261129 --role confirmation --output query-coverage/confirmation/fusion-summary.json
python scripts/audit_query_coverage_cost.py --experiment query-coverage --output query-coverage/cost-audit-v2.json
python scripts/build_query_coverage_report.py --experiment query-coverage
python scripts/check_claims.py
```

The cost auditor also consumes `legacy-vector-audit.json`, the recorded
`completion-times.json` process audit, and `token-and-job-audit.json` with
actual query tokenization, versions and full training-job walltime. These
records remain in the local experiment, and their contents are embedded in
the published cost artifact. The auditor introduces no new model calls.
For a public checkout without weights/private packets, reproduce all tables,
leave-one-domain sensitivities and figures directly from the committed JSONs:

```text
python scripts/build_query_coverage_report.py
python scripts/check_claims.py
```

The original 450/1x replay has tiny non-bitwise training differences and is
retained as a numerical audit. All primary data contrasts use the newly
paired 450 baseline, with exact matched counters. Neither official dev nor
test is evaluated by these commands. Existing checkpoints and historical
result records stay retained.
