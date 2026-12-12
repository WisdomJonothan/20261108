# Submission pipeline

## Current 0.40674 configuration

Use this sequence for a fresh Track 1a topic file. The maintained system exports ten ordered documents per query using the organizer's corpus. The complete pipeline requires the original pinned neural checkpoints.

1. Generate primary dense, title-fusion and full-question CE scores. Generate the secondary BGE candidates over the same domain corpus. [Primary retrieval and CE](#primary-dense-retrieval-and-title-fusion-from-new-topic-files) · [Secondary candidates](#bge-dense-candidates-from-new-topic-files)
2. Score the shared-reference comparisons with Qwen3-8B, then build the narrow reference and wide evidence candidate pools. [Shared-reference scoring](#shared-reference-scores-from-new-topic-files) · [Candidate pools and scorer commands](#from-anchor-scores-to-a-ten-document-run)
3. Use the frozen reference model, four specialist score files and fourteen evidence grades per query. Export the 13 domain files and validate against the organizer's topic and corpus IDs. [Evidence grading and export](#from-anchor-scores-to-a-ten-document-run) · [Frozen model and validation](#maintained-consensus-reference-on-a-new-query)

An archive replay reconstructs all 5,190 released dev results. To rehearse with new topic IDs, follow the same sequence using the provided corpus and the pinned weights. A separate 26-topic test combines the original live scoring stages on the same locked shortlist inputs. Submission takes place in the organizer's evaluation window. [Release evidence and replay](EVIDENCE_REASONER_20261125.md#rebuild-the-maintained-public-dev-trec-files) · [Joint live rehearsal](LIVE_CONSENSUS_CHAIN_20261211.md) · [Organizer schedule](https://datascienceuibk.github.io/RETECO/timeline.html)

## Earlier 0.35810 dense and cross-encoder configuration

`scripts/make_submission.py` exports rankings for the initial dense and cross-encoder system and serves as a reproducible fallback.

```
mxbai-embed-large-v1 dense top-1000
  -> bge-reranker-v2-m3 on the dense top-100 (title query, 250-token window, max pooling)
  -> z-score fusion of dense and CE, weight 1:1
     (chosen on TRAIN under the official domain-macro statistic)
```

RRF is still available (`--fusion rrf`, `c = 60`, default `dense:CE = 1:2` via
`--rrf-wa/--rrf-wb`); the z weights are `--wa/--wb`. Both branches now take
their weights from flags instead of module constants, so a run's configuration
is always reproducible from its command line.

It takes `--queries <examples_*.jsonl>` rather than a split name, so the same
path is used for the dev sanity check and, later, for the hidden test queries.

## Cache provenance

Both intermediate runs are cached (`tmp/submission/dense_<domain>.trec` and
`ce_<domain>_<checkpoint>.trec`). Each cache file carries a fingerprint sidecar
(`*.fp.json`) over everything that changes its bytes:

* dense: sha1 of the query file, the index directory, the dense model, the
  pooling, the query prefix and `--topk`;
* CE: sha1 of the dense run, the checkpoint path, `q-mode/q-cap/win/stride/pool`
  and `--k`.

On a mismatch the script refuses to reuse the cache (`SystemExit`, with the two
fingerprints printed) instead of silently scoring a different query file;
`--refresh` forces a rebuild, `--strict-cache` also rejects legacy caches that
have no sidecar. A legacy cache without a sidecar is **adopted**: it is reused
once and stamped with the current fingerprint (`"provenance": "adopted-legacy"`),
so the next run does catch a changed query file — verified on the iota replay,
where a two-query query file is refused with
`[cache] dense mismatch: ... was built with adf15789aa03423c, current inputs give 2edb931a8d354821`.
The fusion configuration and both fingerprints are written to
`<out>.config.json` next to the run, so a submitted file can be traced back to
the exact inputs that produced it.

Rebuilding the iota submission from the legacy caches reproduces the frozen
file byte for byte (`md5 a210d92a9f06317cbb2a17adf22387a2`, 1.2 s, no GPU).

The document-embedding cache in `run_dense_generic.py` uses the same scheme
(`doc_emb_*.npy.fp.json`, over model/pooling/max-length/dtype/prefix/document
texts), which is what makes a zero-shot and a fine-tuned encoder impossible to
confuse.

```bash
python scripts/make_submission.py --domain iota \
  --queries data/track1_tempo/iota/examples_dev.jsonl \
  --index-data data/track1_tempo/iota \
  --out submissions/iota.trec

python scripts/official/format_checker.py submissions/iota.trec \
  --qrels data/track1_tempo/iota/qrels_dev.txt \
  --corpus data/track1_tempo/iota/documents.jsonl
```

## End-to-end check

* IOTA dev (2026-11-08, zero-shot CE, RRF 1:2 — the retired config): 3 topics x
  1000 rows, official `format_checker.py` `errors: 0`, `score_run.py` nDCG@10
  0.8085. That run validated the plumbing, not the current weights.
* **Synthetic test replay (2026-11-10, GPU, law/quant/iota, 24 topics):**
  `scripts/phase13_test_replay.sh law quant iota` with
  `--model-ce results/ce_ft/v2m3_pool8_e2/best`, `--fusion z --wa 1 --wb 1`.
  Official checker on all three files: `errors: 0`, `RESULT: VALID`.
  Result: `PHASE 13: PASS`. Independently re-checked (2026-11-10 04:55): iota
  3000 rows / 3 topics, law 11000 / 11, quant 10000 / 10, `errors: 0`,
  `warnings: 0` each, and a strict scan found **0** rank-order violations and
  **0** exact printed ties at 1000 rows per topic — i.e. the de-tie fix is in
  effect in the files that were kept.
  The first GPU attempt failed the strict-run sanity on `quant/70097_1088`:
  ranks 48/49 and 51/52 printed identical scores. Two bugs in the writer:
  de-tie compared *raw* floats (two scores 1e-9 apart both round to the same
  six-decimal value) and the tail filler used `-1e9 + 1e-6*i`, which made the
  de-tie step `abs(prev)*1e-6 = 1000` and walked the filler score to
  `-1.0e9-899`. Both fixed in `make_submission.py`: de-tie now operates in
  printed space (step exactly 1e-6, never rounded away) and the filler is
  `-1e9 - 1e-3*i` (rank-spaced, no accumulation). The replay then passed for
  all three domains. Lesson: the official checker accepts equal adjacent
  scores; the strict-run check is what catches the ambiguity, so keep it.
* The current pipeline is `--fusion z --wa 1 --wb 1` with either the zero-shot
  reranker or `--model-ce results/ce_ft/v2m3_pool8_e2/best`. The CE cache file is
  keyed by the checkpoint directory name (`ce_<domain>_<model>.trec`) *and*
  fingerprinted over the dense run and the rerank parameters, so neither a
  zero-shot cache nor a cache built for another query file can be silently
  reused for a fine-tuned model.
* Dev-format runs of the frozen system live in `runs/sub_sft11_<domain>_dev.trec`
  (13/13 official-checked). Those are produced by the offline pipeline, not by
  this script; `scripts/test_mode_dryrun.sh` is the script that fabricates a test
  split from dev and exercises this path end to end.

## Earlier configuration test-mode rehearsal

1. Drop the released `examples_test.jsonl` into `data/track1_tempo/<domain>/`.
2. Per domain:
   `python scripts/make_submission.py --domain <d> --queries data/track1_tempo/<d>/examples_test.jsonl --index-data data/track1_tempo/<d> --out submissions/<d>.trec --fusion z --wa 1 --wb 1 --model-ce results/ce_ft/v2m3_pool8_e2/best`
3. Validate every file with `scripts/validate_submission.py` against the test
   qrels if released (otherwise at least the topic-id set and the format checker
   without `--qrels`), then de-tie (`--detie`) — the de-tie is ordinal and
   re-validates its own output.
4. Package: `scripts/package_results.py` + `RUN_MANIFEST.sha256`.

Runtime on IOTA (9,680 docs): dense encode ~2 min on the RTX 4060, CE rerank of
3 queries a few seconds. For the largest domain (travel, 158k docs) dense
encoding is ~1 h at ~46 doc/s; reranking adds ~2 s/query at 250-token windows,
more for long documents (history averages ~30 s/query on dev).

## Packaging all domains with the earlier configuration

```bash
DOMAINS="iota law quant" bash ops/submit_all.sh /path/to/test_queries     results/ce_ft/v2m3_pool8_e2/best results/submission_pkg
```

`ops/submit_all.sh` builds one submission per `examples_test_<domain>.jsonl` it
finds, runs the official `format_checker.py` **and** the local
`scripts/check_submission_strict.py` (contiguous ranks, strictly decreasing
scores, no missing topics), then writes `MANIFEST.json` with each file's md5,
line count and the full provenance block from `<out>.config.json` (query file
sha1, fusion weights, CE q-mode/cap/window/pool, dense and CE fingerprints).

* `WORK_ROOT=<dir>` reuses an existing cache directory (a dry run against the
  synthetic replay, `WORK_ROOT=results/test_replay`, reproduces the frozen iota
  file byte for byte: `md5 a210d92a9f06317cbb2a17adf22387a2`, 3000 lines).
* The script exports `PYTHONUTF8=1` itself: the official checker opens files
  with the locale codec and dies on UTF-8 corpora on a Chinese Windows.
* Exit code is non-zero if any domain fails either check; a failed domain is
  reported and the rest still build.

## Maintained consensus reference on a new query

The 0.40674 dev system uses a trained one-document repair when forming the ten-document reference consumed by the consensus head. The deployed parameters are ten coefficients and an intercept, fitted using the original 186 official TRAIN queries. For a new question, supply the ordered 30-document repair pool plus its two original 4B evidence scores under `reference_inputs.docs` and `reference_inputs.scores`. The latter has `temporal` and `dispersed` maps keyed by document ID. Supply the normal `domain`, `qid`, ordered 60 `docs`, `pointwise_8b`, `yuanbao` and 14-document `observations` fields for the final head. The cached-ten `reference` field remains available for the archived-input path. Use one reference representation per record.

```bash
python scripts/predict_maintained_consensus.py --inputs query-records.jsonl \
  --reference-model results/analysis/maintained_reference_model_20261203.json \
  --out path/to/fresh-maintained-runs
```

The reference parameters reproduce all 5,190 reference positions and all 5,190 final TREC positions on the released dev examples, using original upstream scores. To regenerate the parameters, use `python scripts/freeze_maintained_reference.py --root /path/to/RETECO --output reference-model.json` from the repository. Fitting accesses TRAIN qrels. Verification reads the cached dev predictions and exported rankings. Inference accepts unseen query IDs and requires the upstream candidate pools and model scores for those queries. [Frozen parameters and training provenance](../results/analysis/maintained_reference_model_20261203.json) · [Measured upstream costs](OFFICIAL_INFERENCE_COST_20261203.md)

The validator accepts the per-domain filenames written by the maintained exporter. Run it against the expected query files and full corpus IDs before packaging the maintained ten-result system. If the organizer distributes the topics outside the corpus directories, supply their location with `--examples-pattern`.

```bash
python scripts/validate_submission.py --runs 'path/to/fresh-maintained-runs/*.trec' \
    --split test --data-root /path/to/RETECO/data/track1_tempo \
    --no-qrels --all-domains --exact-count 10 --json path/to/submission_preflight.json
```

The 2026-12-05 rehearsal used the archived official dev topics. All 13 files covered the 519 expected topics with exactly 5,190 rows, valid corpus IDs, contiguous ranks and zero score ties. The validator accessed topic IDs and corpus IDs with qrels disabled. [Rehearsal report](../results/analysis/maintained_submission_preflight_20261205.json)

### Shared-reference scores from new topic files

`score_anchor_inference.py` starts from a topic JSONL, an ordered dense TREC run and an ordered base-fusion TREC run per domain. It consumes the organizer corpus and works without judgments or archived candidate manifests. It selects rank five of the base fusion as the reference, uses the original lexical excerpt selector and produces 99 comparisons in both orders. The exported 100-document order uses the original 70:30 standardized score blend. `--prepare-only` checks candidate compatibility and records prompt source hashes. The live mode uses per-query checkpoints and the existing smaller-batch recovery for CUDA memory errors.

A query-ID replacement fixture verified prompt construction from `examples_test.jsonl` and matched TREC entries in a directory containing the corpus and no qrels. The fixture reproduced the source prompt hash from the same query content under its archived ID. On the 519 development queries, `--replay-anchor-scores` verified all published anchor top tens, and `--replay-reference-base` also reproduced all **51,900** candidate positions used by the downstream expansion. Both checks use the saved 8B score bank, with zero new model calls. [Replay counts, source hashes and fixture](../results/analysis/anchor_inference_replay_20261211.json)

Live scoring of the judgment-free fixture with a local Qwen2.5-1.5B checkpoint completed 198 prompts in 50 batches, taking 18.43 seconds with 3,165 MiB peak allocation on the RTX 4060 Laptop. Restart loaded the completed query from its checkpoint and reproduced its input fingerprint, 100 scores and all 100 rank positions exactly. This measures the new inference entry point on a compact checkpoint. The competition run uses the original Qwen3-8B and its recorded settings. [Live fixture and restart audit](../results/analysis/anchor_inference_replay_20261211.json)

```bash
python scripts/score_anchor_inference.py \
    --data-root /path/to/RETECO/data/track1_tempo \
    --topics-pattern '/path/to/test/{domain}/examples_test.jsonl' \
    --dense-pattern '/path/to/test-runs/dense_{domain}.trec' \
    --base-pattern '/path/to/test-runs/fused_{domain}.trec' \
    --model /path/to/weights/Qwen3-8B \
    --checkpoint-dir /path/to/checkpoints/anchor \
    --output /path/to/test-runs/anchor.json
```

This command supplies the anchor score bank and ordered anchor candidates. Use the remaining candidate, evidence-view and consensus stages to produce the final submission. The organizers list January 10, 2027 as the evaluation opening and January 31 as the latest closing date. [Official RETECO schedule](https://datascienceuibk.github.io/RETECO/timeline.html)

### Primary dense retrieval and title fusion from new topic files

Use the historical mean-pooled mxbai index aligned to the organizer corpus order. Set `mxbai_index_sha256` to the SHA-256 recorded for the matching domain's trusted index. The read-only index check verifies the hash and checks any existing provenance sidecar before use. The title checkpoint uses 250-token windows with stride 192, and the maximum score across all windows. The fusion combines standardized dense and title scores with equal weights for the first 100 dense candidates.

The current index inventory covers all **1,167,159 documents** in 13 domains. It records corpus and document-order SHA-256 values, and identifies the corresponding 1,024-dimensional mxbai and 768-dimensional BGE-base caches. All 26 local matrices match the original domain metadata in row count and dimensionality. The IOTA entries also match both live retrieval audits. Use these hashes to identify the measured local snapshot. [All domain index hashes](../results/analysis/maintained_index_inventory_20261211.json)

```bash
python scripts/run_dense_generic.py --index-data "$data/$domain" --split test \
    --examples "$topics/$domain/examples_test.jsonl" \
    --model "$weights/mxbai-embed-large-v1" --tag mxbai --pooling mean --dtype fp16 \
    --query-prefix 'Represent this sentence for searching relevant passages: ' \
    --work "$emb" --index-sha256 "$mxbai_index_sha256" \
    --out "$work/dense_$domain.trec" --meta "$work/dense_$domain.json"

python scripts/run_chunk_rerank.py --data-root "$data" --domain "$domain" --split test \
    --examples "$topics/$domain/examples_test.jsonl" --run "$work/dense_$domain.trec" \
    --model "$reteco/results/ce_ft/v2m3_pool8_e2/best" --k 100 --q-mode title --q-cap 256 \
    --win 250 --stride 192 --pool max --batch 32 \
    --out "$work/title_ce_$domain.trec" --meta "$work/title_ce_$domain.json"

python scripts/fuse_scores.py --run-a "$work/dense_$domain.trec" \
    --run-b "$work/title_ce_$domain.trec" --norm z --wa 1 --wb 1 \
    --out "$work/fused_$domain.trec" --json "$work/fused_$domain.json"
```

On three IOTA questions under new topic IDs, live retrieval with the original checkpoints matched all 3,000 mxbai positions, 300 title-CE positions and 300 top fusion positions. Dense and title scores also matched exactly at export precision. Fusion scores differed by at most one unit in the last exported decimal place. All three anchor documents and prompt source hashes matched. The full-question CE stream ran on the same newly retrieved candidates and reproduced the earlier cross-device result of 158 matching positions out of 300. [Upstream audit, IOTA index SHA-256, and stage costs](../results/analysis/maintained_upstream_iota_20261211.json)

### All-domain upstream rehearsal

Run one previously frozen 8B replay topic per domain under a fresh synthetic topic ID. The fixture contains question text, the original corpus and new rankings. The driver verifies the two index files and the four model checkpoints and records agreement with the ranked archives through both dense streams, title reranking, fusion and full-question reranking. It compares the shared reference document, candidate membership and ordered prompt-source hash before 8B inference. This audit reads no judgment file. It measures agreement for the single-topic execution shape. The work directory must be new and on the same filesystem as the corpus for hard links. Supply both TREC archive directories if some original ranking files are local only.

```bash
python scripts/audit_maintained_upstream_domains.py --root "$reteco" \
    --work "$reteco/experiments/all-domain-upstream" \
    --archive-runs runs "$reteco/runs" --analysis results/analysis
```

The run writes `results.json` after each completed domain and includes failed domains with the corresponding error. To retry selected domains, pass `--domains` and a fresh directory. [Locked sample](ANCHOR_CHECKPOINT_REPLAY_20261211.md)

All **13** sample questions complete on the RTX 4060 Laptop. The first invocation runs out of system commit memory after nine completed domains while two checkpoint transfers are active. A fresh process completes the four remaining domains using the same checkpoints, query files and settings. All **13** queries preserve their exact mxbai top-100 membership, the shared reference document and their top-ten membership in each of the five ranking streams below. The order-sensitive reference prompt digest matches on **2/13**. With identical question texts, corpus and candidate/reference sets, this digest identifies changes in the order of pair presentations. The original 8B scores on the new order still require live verification.

| Upstream stream | Positions matching archive | Queries preserving every position | Queries preserving all ten members |
| --- | ---: | ---: | ---: |
| mxbai, first 1,000 | 8,579 / 13,000 | 0 / 13 | 13 / 13 |
| BGE, first 1,000 | 9,271 / 13,000 | 4 / 13 | 13 / 13 |
| Title CE, first 100 | 1,292 / 1,300 | 10 / 13 | 13 / 13 |
| Equal-weight fusion, first 100 | 1,260 / 1,300 | 2 / 13 | 13 / 13 |
| Full-question CE, first 100 | 819 / 1,300 | 0 / 13 | 13 / 13 |

All **1,300** exported title-CE scores match by document. The mxbai query encoder processes **2,268** tokens in **13** forwards. The title and full-question CEs each read **2,999** windows. They use **100** and **756** forwards and **656,199** and **982,478** visible input tokens, respectively. Elapsed stage clocks total **643.66 seconds** across 13 topics, including repeated model loading, corpus reads, searches and writes. The measured stages average **49.51 seconds per topic**, **0.0202 topics per second**, and **13.75 device-hours per thousand topics** at this singleton rehearsal shape. Highest recorded allocated and reserved memory are **1,431** and **1,534 MiB**. These costs cover the five upstream stages only. [Full results, costs and score comparisons](../results/analysis/maintained_upstream_all_domains_20261211.json)

Restoring the original Bitcoin query batches removes the observed dense score drift on that domain. Take all 30 Bitcoin dev topic texts in their original file order, copy only `query` and `id`, and prepend `batch-rehearsal-` to each ID. Pass that JSONL to the same mxbai and BGE `--examples` flags. Both use their original 16-query batch limit. The previously isolated query matches **1,000/1,000** positions in each stream, up from 627 and 481 when encoded alone. Over the 30 relabeled topics, both streams match all **30,000** archived ranks and scores to export precision. This identifies the query batch as a sufficient cause of the exported score differences on Bitcoin. [Bitcoin batch experiment and checks](../results/analysis/maintained_dense_bitcoin_historical_batch_20261211.json)

### Isolate dense batch shape on all 13 domains

Use the same one-per-domain locked topics and both local original encoders. Compare a singleton, its original batch of up to 16 queries, and a synthetic batch that repeats just the selected topic, right-padded to the original input width. Keep the target's batch row, tokenizer, checkpoint, exact vector index and search code fixed. This tests whether the neighboring topic texts contribute to the observed drift. No judgment files enter the comparison.

| Dense stream | Singleton exact positions | Original batch exact positions and scores | Repeated text at original shape, exact positions and scores |
| --- | ---: | ---: | ---: |
| mxbai | 8,579 / 13,000 | 13,000 / 13,000 | 13,000 / 13,000 |
| BGE | 9,271 / 13,000 | 13,000 / 13,000 | 13,000 / 13,000 |

Matching the batch shape alone recovers **all 26,000** archived ranks and exported scores. The singleton variant independently reproduces the earlier 13-domain rehearsal for both streams. Across both encoders and all topics, a singleton per topic takes **2.17 seconds** of resident encoding and search, the original batches take **4.09 seconds**, and the repeated-text batches take **4.02 seconds**. The latter two both process **161,004 padded token positions**. Their nonpadding token counts are **86,052** and **61,704**. These measurements cover the matched dense stages on the local RTX 4060 Laptop. [Exact rankings and resource traces](../results/analysis/maintained_dense_batch_shape_20261211.json)

Restore the archived mxbai scores and order, which the shape-matched dense experiment reproduced exactly, while keeping the freshly scored title-CE run. Re-run fusion and rebuild the shared-reference prompt source. The order-sensitive digest now matches on **13/13** queries, compared with **2/13** using singleton dense scores. Combining the reconstructed fresh upstream output with the verified 8B scores reproduces the entire fused top hundred for **13/13** questions. The combined CPU replay takes **39.87 seconds**. [Aligned-batch shared-reference replay](../results/analysis/maintained_anchor_source_aligned_batch_20261211.json) · [Original 8B model run](ANCHOR_CHECKPOINT_REPLAY_20261211.md#original-8b-replay-completed)

```bash
python scripts/audit_dense_batch_context.py --root "$reteco" \
    --analysis results/analysis --archive-runs runs \
    --output "$work/dense-batch-shape.json"
python scripts/audit_anchor_source_batch_replay.py --archive-runs runs \
    --fixtures "$upstream_fixture" --work "$work/source-replay" \
    --upstream results/analysis/maintained_upstream_all_domains_20261211.json \
    --dense-shape "$work/dense-batch-shape.json" \
    --anchor-live results/analysis/maintained_anchor_pinned_8b_predictions_20261211.json.gz
```

### BGE dense candidates from new topic files

Use the organizer corpus in its original document order and the matching document index. For each domain, set `domain` to its corpus directory name. With `--require-cache`, a missing index stops the run before creating a replacement.

```bash
python scripts/run_dense_bge.py --index-data "$data/$domain" --split test \
    --examples "$topics/$domain/examples_test.jsonl" \
    --model "$weights/bge-base-en-v1.5" --work "$emb" --require-cache \
    --out "$work/dense_bge_$domain.trec" --meta "$work/dense_bge_$domain.meta.json"
```

The IOTA smoke test took the three archived development questions, kept their text and supplied new topic IDs in an isolated directory containing only the topic file and corpus. On the RTX 4060 Laptop, the command reproduced all **3,000** document positions and exported cosine scores. One encoder forward processed 491 input tokens in 1.40 seconds with peak allocation of 463.44 MiB. The command took 38.66 seconds including setup, corpus reading, retrieval and export. [Smoke test, per-query comparisons and hashes](../results/analysis/maintained_bge_fresh_topics_20261211.json)

### From anchor scores to a ten-document run

The shortlist builder uses the full-question CE and `BAAI/bge-base-en-v1.5` dense TREC files in addition to the mxbai dense and base-fusion TREC files. All 13 archived BGE run records use 768-dimensional embeddings. It proposes the original 18 comparisons by the cheap score gap and chooses among the six head-first comparisons using the two-order agreement and confidence rule. The live implementation evaluates all 18 in the original flat batch schedule. A topic with an accepted replacement uses fixed rank-one protection; the other topics use the original 34-document directional-containment policy. It forms the first 30 from this head, ten further anchor-ranked candidates and mxbai ranks 101–110. It extends this pool by 15 anchor-ranked, seven deeper mxbai and eight BGE nominees outside the original mxbai top hundred. The command reads no qrels.

```bash
python scripts/build_maintained_shortlists.py \
    --data-root "$data" --anchor "$work/anchor.json" \
    --topics-pattern "$topics/{domain}/examples_test.jsonl" \
    --dense-pattern "$work/dense_{domain}.trec" \
    --base-pattern "$work/fused_{domain}.trec" \
    --ce-pattern "$work/full_ce_{domain}.trec" \
    --other-pattern "$work/dense_bge_{domain}.trec" \
    --model "$weights/Qwen3-4B-Instruct-2507" \
    --output-dir "$work/shortlists"
```

Use `score_specialist_shortlists.py --data-root "$data"` with a separate `--checkpoint` and `--output` for each row below. `--manifest` points at the corresponding file under `$work/shortlists`.

| Score source | Manifest | Checkpoint | `--evidence-mode` |
| --- | --- | --- | --- |
| `temporal30.json` | `reference30.json` | Qwen3-Reranker-4B | `temporal` |
| `dispersed30.json` | `reference30.json` | Qwen3-Reranker-4B | `dispersed` |
| `qwen60.json` | `wide60.json` | Qwen3-Reranker-8B | `dispersed` |
| `yuanbao60.json` | `wide60.json` | Yuanbao-Reranker-0.6B | `dispersed` |

The frozen reference model computes which ten documents to keep from the 30-candidate list. The two pointwise scores nominate four additional documents for evidence grading. After the reasoner scores those fourteen documents, `complete` writes the final ten-document TREC files with the maintained consensus rule. Score archive arguments accept multiple JSON shards. [Model recipes and stage profiles](OFFICIAL_INFERENCE_COST_20261203.md)

```bash
python scripts/prepare_maintained_evidence.py prepare \
    --reference30 "$work/shortlists/reference30.json" \
    --wide60 "$work/shortlists/wide60.json" \
    --reference-model results/analysis/maintained_reference_model_20261203.json \
    --temporal "$work/temporal30.json" --dispersed "$work/dispersed30.json" \
    --pointwise-8b "$work/qwen60.json" --yuanbao "$work/yuanbao60.json" \
    --reasoner-manifest "$work/reasoner14.json" --pending "$work/pending.json"

python scripts/eval_evidence_reasoner.py score \
    --manifest "$work/reasoner14.json" --data-root "$data" \
    --model "$weights/Qwen3-4B-Instruct-2507" --batch-size 8 --max-new-tokens 80 \
    --checkpoint "$work/reasoner-checkpoints" --output "$work/grades.json"

python scripts/prepare_maintained_evidence.py complete \
    --pending "$work/pending.json" --grades "$work/grades.json" --out "$work/final-trec"
```

The label-free archive replay matches all 256 accepted and 263 fallback decisions, all 15,570 reference-candidate positions, all 31,140 wide-pool positions and all 7,266 evidence-candidate positions. The final 13 TREC files match the published development runs byte for byte across 5,190 lines. It uses the original archived model scores and performs zero neural calls. [Replay counts and file hashes](../results/analysis/maintained_pipeline_replay_20261211.json)

The local live fixture starts from published upstream TREC inputs with a new query ID and an isolated corpus directory with no qrels. It scores the anchor, 36 pair-judge inputs, four pointwise views and 14 reasoner candidates on compact local checkpoints, then passes strict validation with exactly ten TREC results and no ties. This exercises the fresh path through model calls and export. The official larger checkpoints have separate model and device requirements. [Live stage counters and strict validation](../results/analysis/maintained_pipeline_replay_20261211.json)

A second run starts from three renamed IOTA topics and corpus text. It executes the two original dense encoders and both original CE checkpoints, then feeds freshly generated TREC files to the remaining stages. The fixture uses Qwen2.5-1.5B for the anchor, pair judge, first wide-list score and reasoner, and Qwen3-Reranker-0.6B for both reference views and the second wide-list score. All compact calls use batch size four and the reasoner uses a 12-token generation limit. The export contains **30 results**, ten per topic, with zero errors and zero ties. Each topic averages 456 logical LLM inputs and 207,020 nonpadding LLM input tokens. The scripts sum to 717.56 seconds across the three topics, including separate loads and validation, with 3,216.47 MiB peak allocated on an RTX 4060 Laptop. The original competition checkpoints and 80-token generation setting still require a full fresh-topic rehearsal on the competition device. [End-to-end fixture, token counts and device clocks](../results/analysis/maintained_upstream_iota_20261211.json)

### Check document-ID independence in the score-to-rank stages

The organizer requires systems to rank by document content. Use the archived model scores and replace every candidate ID with two sets of opaque identifiers. One relabeling reverses lexical identifier order within each query, and the other uses a digest of the query and candidate position. Preserve score assignments and candidate order. The reference repair, fourteen-document evidence selection and final ranking all return exactly the same document positions after mapping back to their original identities. The audit covers all 519 official dev topics in 13 domains, 1,038 relabeled rankings, 10,380 final positions and 14,532 evidence-selection positions. It reads no judgments and issues zero model calls. It verifies the archived score-to-rank stages using held scores. [Organizer guidance](https://datascienceuibk.github.io/RETECO/index.html#news) · [Measured audit and archive hashes](../results/analysis/maintained_identifier_invariance_20261212.json.gz)

```bash
python scripts/audit_maintained_identifier_invariance.py     --archive results/analysis --runs runs/maintained_consensus_dev     --output /path/to/identifier-audit.json.gz
```

### Recovered full-question CE checkpoint

The original seed-17 full-question checkpoint was restored from the training server into `results/ce_ft/fusion100_full_ce_s17_20261115/best`. The weights, configuration and tokenizer files passed SHA-256 checks against the server copies. The new scoring command uses the archived BF16 inference preparation with a 256-token query cap, 250-token windows at stride 192, a 508-token paired limit and batches of four.

```bash
python scripts/score_full_ce_inference.py \
    --topics "$topics/$domain/examples_test.jsonl" \
    --corpus "$data/$domain/documents.jsonl" \
    --dense "$work/dense_$domain.trec" \
    --model "$reteco/results/ce_ft/fusion100_full_ce_s17_20261115/best" \
    --out "$work/full_ce_$domain.trec" \
    --audit "$work/full_ce_$domain.json"
```

On the three IOTA development topics, live RTX 4060 Laptop scoring consumed 823 windows and 287,287 visible tokens in 15.46 seconds. Comparing against the original 3090 score bank, the two environments agree at 158 of 300 CE positions and on two exact CE top tens. The maximum logit difference is .11719. Of the three six-action lists, one is identical, one changes only order, and one replaces an action. This live rerun measures how numerical variation can reach candidate routing. The 519-topic archive replay and the official-dev reference continue to use the original score bank. [Checkpoint identity, measured cost and per-topic comparison](../results/analysis/maintained_pipeline_replay_20261211.json)

The cross-device and local precision comparisons are specified separately across 13 domains. [Exact six-action and acceptance-decision checks](FULL_CE_ROUTING_PRECISION_20261211.md)

### Official pointwise weights and batch-aligned verification

The Yuanbao stage uses revision `0101299a7937a016848d8d55b092f6e31cfa312d`. Its verification takes two consecutive archived topics per domain. Each selected pair starts at an even topic offset and provides 120 ordered inputs, so it reproduces the archive's 24-input batch boundaries. The pairing is selected by hash before live scoring. The archive's reference candidate and document order are held fixed. [Source checkpoint files](https://huggingface.co/Yuanbao-Search/Yuanbao-Reranker-0.6B/tree/0101299a7937a016848d8d55b092f6e31cfa312d)

The checkpoint was restored from the pinned public files and validated against the weight and tokenizer SHA-256 values. The local live run scores all 1,560 prompts and exactly reproduces the archive's 886,977 input tokens. Nine logits differ, with a maximum absolute difference of .125. Substituting only the live Yuanbao score bank reproduces all 26 ordered fourteen-document pools and all 26 final top tens using the archived upstream and evidence scores. It takes 167.72 seconds on the RTX 4060 Laptop GPU, or 6.45 seconds per question and 1.792 GPU-hours per thousand at the measured throughput. Peak allocation is 2,327 MiB. [Live comparisons and counters](../results/analysis/yuanbao_recovery_result_20261211.json)

The original Qwen3-Reranker-4B and Qwen3-Reranker-8B file identities and replay inputs are also frozen. The 4B replay uses the archived 13-domain paired benchmark. The 8B replay uses the same 26 wide-list questions as the Yuanbao check and reproduces their archived token workloads. [Checkpoint verification and hardware replay](POINTWISE_CHECKPOINT_REPLAY_20261211.md)

### Restored instruction judge on the server

The three Qwen3-4B-Instruct-2507 weight shards for revision `cdbee75f17c01a7cc42f958dc650907174af0554` passed SHA-256 verification on the server. The first launch reached model initialization and exposed a Transformers API version mismatch. Using `torch_dtype` explicitly retains BF16 and allows the older server Transformers release to load the checkpoint. The resumed 26-question run reproduces all original archived decisions with the archived inputs and all full-schedule decisions with its measured six-pair schedule. [Pinned model files](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/tree/cdbee75f17c01a7cc42f958dc650907174af0554) · [Measured routing audit](LIVE_PAIR_ROUTING_20261211.md#pinned-4b-server-execution) · [Head evidence audit](HEAD_EVIDENCE_GATE_20261211.md)
