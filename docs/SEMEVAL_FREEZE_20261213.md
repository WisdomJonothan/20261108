# SemEval 2027 RETECO 0.40674 dev freeze

Status: **dev artifact frozen** at source commit
`9f0dc75fb96fc70f2331834c3313deac47ffd241`. The public from-scratch
rebuild is **not** claimed: the six cross-encoder checkpoints are still
unpublished. This is a freeze of the submitted-artifact evidence, not a claim
that the paper is accepted or published.

## Frozen object

| Item | Value |
|---|---|
| Official dev score | **0.40674178097** (reported as 0.40674) |
| Queries / domains / rows | 519 / 13 / **5,190** |
| Ranking directory | `runs/maintained_consensus_dev/` |
| 13-file aggregate SHA-256 | `b00e8c26b8b356a10be079caf9f2253931d39dfe5d54ef2a963f05a636c5f290` |
| Machine-readable manifest | `results/analysis/semeval2027_freeze_manifest_20261213.json` |
| Freeze tag | `semeval2027-dev-freeze-0.40674` |

The aggregate covers the sorted `(filename, sha256, row count)` triples for all
13 TREC files; per-file hashes and row counts are in the manifest.

## Reproducibility levels

| Level | Claim | Status | Evidence |
|---|---|---|---|
| L0 | Official dev 0.40674 on 519 queries / 5,190 rows | verified | `results/analysis/maintained_dev_run_validation_20261203.json` + 13 TREC files |
| L1 | Archive replay rebuilds all 5,190 rows byte for byte | verified | `results/analysis/maintained_pipeline_replay_20261211.json` |
| L2 | New-topic live rehearsal on locked shortlists | partial | 20/26 final top-10 sets, 14/26 exact orders, 1,560 scores, 213/260 positions |
| L3 | Public from-scratch rebuild from a clean checkout | **blocked** | six 1,082 MB checkpoints unpublished (`results/CHECKPOINTS.md`) |

L0 is a hash/row/score-identity audit of the committed official-scorer output,
not a fresh scorer invocation by the manifest script. L1 is the stronger
artifact claim: the replay reads no qrels and makes zero neural calls, yet
matches all 256 accepted and 263 fallback decisions, the 15,570 reference-30,
31,140 wide-60 and 7,266 reasoner-14 positions, and all 5,190 TREC rows.

L2 is deliberately partial. The 26-topic live run reproduces the reference
order on 17/26, the fourteen-document set on 24/26, the final top-10 set on
20/26 and the exact final order on 14/26. Generated explanations are the main
source of order drift; replacing only the archived explanation-derived scores
recovers four of the six changed orders. This is documented in
`results/analysis/live_consensus_chain_comparison_20261211.json` and
`docs/LIVE_CONSENSUS_CHAIN_20261211.md`.

## What is pinned

- 13 dev TREC files: `runs/maintained_consensus_dev/*.trec`, 5,190 rows total.
- Official validation JSON, frozen reference-model parameters, 2026-12-05
  preflight, archive replay, 26-topic live comparison.
- Six checkpoint md5 values: `ff2b4ab8...` (`v2m3_pool8_e2/best`),
  `64da2308...`, `2b9df379...`, `1afa779c...`, `64396bd2...`, `a7801545...`.
- Source commit and subject; generation time; evaluation window
  (2027-01-10 to 2027-01-31 latest).

## Commands

```bash
cd D:/RETECO/github_repo
export PYTHONUTF8=1

# Rebuild the manifest from committed artifacts (fails on any drift).
python scripts/build_semeval_freeze_manifest.py --root .

# Verify an existing manifest without rewriting it.
python scripts/build_semeval_freeze_manifest.py --root . --verify
```

Expected verify tail:

```text
FREEZE VERIFY: PASS
  score: 0.40674178097
  rows: 5190
  domains: 13
  archive replay: 5190 rows byte-identical
  live rehearsal: {'exact_reference': 17, 'exact_evidence_order': 17, 'exact_evidence_set': 24, 'exact_final_order': 14, 'exact_final_set': 20}
  checkpoints pinned: 6 (none published)
```

The official scorer and the maintained new-topic runbook remain in
`docs/REPRODUCE.md` and `docs/SUBMISSION.md`. Do not treat the manifest check as
a substitute for running the official scorer after any ranking change.

## Open gaps and gate for calling it submission-ready

1. **Weights.** Publish `v2m3_pool8_e2/best` first, md5
   `ff2b4ab8ebe61d0ce787310a91cdf890`, with base model, tokenizer, window/query
   settings and a one-command rerank snippet. Until then L3 stays blocked.
2. **Live stability.** Repeat the 26-topic run three times, then extend to at
   least 100 topics. Record exact-order and top-10-set counts plus the cause of
   every changed order. The current 20/26 and 14/26 are a baseline, not a
   stability guarantee.
3. **Competition device.** Run one complete fresh-topic rehearsal with the
   original checkpoints and the 80-token generation setting; the compact local
   fixture is not a substitute.
4. **Test window.** Generate official test predictions only after 2027-01-10,
   using the frozen command and the pinned weights. Add the official test score
   to the paper only after the organizers release it.

The tag is created only after the manifest, script and this document are
committed. If any pinned artifact changes, rebuild the manifest and create a
new tag; never move an existing freeze tag.
