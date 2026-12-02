# Active research, 2026-12-02 night

The standing instruction is to continue research until the user stops it. Preserve earlier runs and negative results. The maintained official RETECO dev score is **0.40674178096988606**; official dev/test remain closed during this stage.

## December 3 update

At 03:29 CST, the first native fold had finished its fixed-epoch fit and all 406 held-out zero-shot CE predictions. The matched tuned scoring queue was active. The first compact trainable snapshot exists on the workstation and in a SHA-verified private server backup. Reconstruction against the immutable base reproduced the training-time full-state digest. The all-fold effectiveness analysis awaits 1,211 held-out predictions in each arm. The native annotation audit found **584 questions requiring at least two distinct documents**, with 271 having all steps in the dense top 100 but incomplete evidence in the top 10. [Minimum evidence inventory](NATIVE_MINIMUM_EVIDENCE_INVENTORY_20261203.md)

On the separate MuSiQue role-reversal diagnostic, the original CE got both evidence choices right on 53.48% of question pairs and the native-tuned CE on 50.00%. The change is four lost strict decisions and no new ones among 116 combinations. The 115 question pairs share 21 connected question/passage groups. Both banks were frozen before grading. [Crossed evidence, costs and uncertainty](RECIPROCAL_SUPPORT_RESULTS_20261203.md)

The external mechanism comparison is complete. On BRIGHT the initial dense ranks 11–100 contributed +0.01019 of the +0.01520 improvement with frozen retrieval. On the disjoint-from-earlier-pilots but previously evaluated 192 MuSiQue and 42 temporal-news questions, the matched CE tuning changes were −0.02969 and −0.01795. The corpus and question source matter. [BRIGHT boundary study](BRIGHT_BOUNDARY_TRANSFER_RESULTS_20261203.md) · [Multi-hop replication and costs](BOUNDARY_MULTIHOP_REPLICATION_RESULTS_20261203.md)

The native query/positive-exposure audit traced the historical 1,071 eligible CE groups to 942 fitted groups, 129 withheld groups and 45 of the withheld queries used for checkpoint choice. Of the historical 242/191 panels, 186/136 queries were eligible for fit. The new 1,211-query cross-fit separates held-out questions and positively labeled evidence from each fold’s training positives. All folds cover all thirteen domains. Fold-zero training is running on the workstation. The server has complete strong-backbone ranks for seven domains and 168 screening queries; other domains continue building. Completed server indices have a second hash-verified persistent copy in the account's private directory on the homeB volume. [Cross-fit design](NATIVE_SUPPORT_DISJOINT_CROSSFIT_PROTOCOL_20261203.md)

All twelve BRIGHT predictions were committed at `886f7f6` before grading. The new domain-macro results, all fixed contrasts, overlap sensitivity and measured costs are in [the full report](BRIGHT_FULL_PIPELINE_RESULTS_20261203.md). Tuned BGE added 0.01520 on frozen retrieval and 0.01088 on adapted retrieval. The maintained competition score is 0.40674178.

The second native index worker passed its sixteen-document replication with zero stored-value difference. Economics, genealogy and workplace candidate scoring finished after recovery from an out-of-memory error on physical GPU0. The scorer resumed on physical GPU1 with its existing recipe, frozen candidates and 10% allocator cap. Both model weights and rank policy were retained. The first failed load is retained in the server log and its overhead is unmetered. All five completed native collections have persistent index backups and frozen ranks.

## Competition-score route

The pinned public DiVeR-Retriever-1.7B is encoding all thirteen native corpora, replacing the entire first-stage embedding representation. Primary full-question2048, fixed512 query control, document512, top100 and canonical BGE equal-z fusion are frozen. Bitcoin's 76,706 documents are complete, checksum-verified and backed up persistently; both query-budget pools and complete BGE/fusion rankings for its39 screening questions are frozen. All39 old-baseline rankings replay exactly. Remaining domains continue encoding. The earlier own BRIGHT CE queue finished, and a separate consumer scores completed native domains, reusing matching canonical scores. No new fitting or score-based selection occurs in that consumer. Native242/191 are reused TRAIN screening panels, not new tests. See STRONG_DENSE_BACKBONE_PROTOCOL_20261202.md for advancement criteria.

## Independent transfer route

All twelve BRIGHT corpora and 1,384 legal queries are prepared from a pinned release. Six complete rank sets (biology, earth_science, economics, psychology, robotics, leetcode;666 queries) are frozen. Both zero-shot/tuned BGE banks for these collections are saved. The remaining six collections have a bounded-RAM scorer consumer waiting for their completed encodings. Leetcode's413,932 document embeddings finished, and the next large corpus is aops. A local stackoverflow encoder resumed from a preserved checkpoint after a CUDA illegal-memory-access failure; the other encoder continued. This transfers our actual frozen/adapted query encoder crossed with zero-shot/tuned BGE core. Earlier seven-collection rank replays and three exact native-query overlaps are disclosed. All twelve rank lists must exist before this run reads gold. The grader's incomplete-run gate was exercised and stopped before label access. Equal collection macro, per-collection results, four-cell contrasts, interaction, paired query intervals, corpus-scoped shared-support sensitivity and no-overlap1381 are prepared.

## Numerical quality control

A 41-question, five-arm label-free audit found that cumulative positions reduce padding-width-induced mean cosine gap by21.15%, below the registered50% criterion. Minimum controlled cosine0.9993818 also misses0.99999. Primary inference remains unchanged. This is a reproducibility control, credited against prior numerical literature, not an original ranking method or score improvement. Costs and all outcomes are retained in POSITION_BUDGET_AUDIT_RESULTS_20261202.md.

## Research interpretation

The current new backbone is a stronger reference system, not an originality claim. The research question remains which changes supply genuinely useful candidates or corrective ordering after fusion, and which merely alter score calibration. Earlier full-window teacher, positive-tail screening and fresh two-probe confirmation failed their registered advancement gates; no extra distillation, full tail index or coefficient sweep follows those results. Once the two active evidence blocks finish, assess their fixed comparisons before proposing a new mechanism or opening dev. Independent BRIGHT scores always remain separate from competition scores.

## Verification and provenance

The paper-number claims gate passes. Binary nDCG analytic checks and corpus-scoped shared-document component isolation pass. Official BRIGHT metric-source Git blobs are recorded. Git remote97a8a51 is synced. Complete evaluator/consumer/prediction scripts and a label-free24-question cost benchmark are committed; all previous project records remain. Cost measurement waits for all twelve predictions and reports actual single-question stage clocks separately from shared union-bank costs.
