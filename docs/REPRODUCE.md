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
