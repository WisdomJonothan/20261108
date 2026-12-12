# RETECO Track 1a — SemEval-2027 Task 1

Research code, ranked runs, experiment records and a draft system paper for
[RETECO](https://datascienceuibk.github.io/RETECO/): retrieve documents that
answer a reasoning-oriented query while satisfying its temporal conditions.
The official primary metric is **nDCG@10, averaged equally over 13 domains**.

[当前进度（12 月 12 日）](docs/CURRENT_PROGRESS_20261211.md) · [研究进度详录](docs/RESEARCH_PROGRESS_20261203.md) · [当前系统论文 PDF](paper/system_revision_20261211.pdf) · [论文源稿](docs/PAPER_SYSTEM_REVISION_20261211.md) · [提交与复现手册](docs/SUBMISSION.md) · [复现与文档索引](docs/README.md)

当前参赛系统在 519 道官方 dev 题上达到 **0.40674** domain-macro nDCG@10，较初版提高 **0.04864**，13 域均有提升。正式 test 排序待生成。 [官方 dev 复算](results/analysis/evidence_consensus_head_official_dev_20261126.json) · [当前结果与提交联调](docs/CURRENT_PROGRESS_20261211.md)

研究围绕一个问题展开：新找到的证据怎样进入最终前十？官方 TRAIN 1,211 题上，用查询提示补齐 100 篇候选中的后 20 篇，Recall@100 从 **0.60018** 提到 **0.62219**。183 道 TRAIN 题的同预算对照中，13 个新增相关文档有 2 个进了 BGE 的前十，等权融合保留了 0 个。独立 BRIGHT 全库 1,384 题上，在固定召回下，使用 RETECO 微调重排器的融合得分提高 **0.01520**。 [同预算入榜分析](docs/OFFICIAL_QUERY_GUIDANCE_RETRIEVAL_20261212.md#reranking-results-on-183-train-questions) · [BRIGHT 独立结果](docs/BRIGHT_FULL_PIPELINE_RESULTS_20261203.md) · [实测成本](docs/CURRENT_PROGRESS_20261211.md#实测推理成本)

**最新实验。** 1,022 道 RETECO TRAIN 题上，每题读四篇候补和一篇在榜文档。由同一个重排器比较，混合原检索已找到的榜外文档与新召回文档，较优先选新召回文档，nDCG@10 提高 **.00205**，步骤覆盖率提高 **0.647 个百分点**。固定同一批混合候补后，更换重排器的 nDCG@10 变化为 **−.00007**。独立 BRIGHT 的 1,384 题上，混合候补相对优先选新召回文档提高 **.00161**。 [候补来源与独立重排对照](docs/CUTOFF_PROVENANCE_READER_20261212.md) · [研究判断与下一阶段](docs/CURRENT_PROGRESS_20261211.md#目前的研究判断)

<details>
<summary>展开历次实验、机制分析与协议</summary>

[1,211 题三折实测与提分空间](docs/NATIVE_SUPPORT_DISJOINT_CROSSFIT_RESULTS_20261203.md) ·
[索引适配的跨数据迁移与同检查点拆解](docs/DENSE_PROJECTION_TRANSFER_20261203.md) ·
[训练分母与全库检索提分](docs/DENSE_COMPETITION_SCOPE_20261203.md) ·
[独立 QASPER 多段证据检索与成本](docs/QASPER_INDEPENDENT_TRANSFER_20261203.md) ·
[已有前三篇证据能否帮助选择后七篇](docs/CONTEXTUAL_EVIDENCE_ORDER_20261203.md) ·
[独立中文新闻检索的年份对照](docs/CHRONOQA_YEAR_GROUNDING_20261203.md) ·
[第二个检索器补回了哪些证据步骤](docs/NATIVE_SECOND_SOURCE_STEP_FLOW_20261203.md) ·
[检索器一致性的价值及独立医学检索验证](docs/RETRIEVER_CORROBORATION_20261203.md) ·
[116.7 万文档换底座与同预算混合提名的得失](docs/NATIVE_FIXED_BUDGET_NOMINATION_20261203.md) ·
[767 道题检验第二个检索器的名次](docs/NATIVE_SECOND_RETRIEVER_ORDER_20261203.md) ·
[两套独立新闻任务的覆盖、得分与成本](docs/COVERAGEBENCH_CRUX_RESULTS_20261203.md) ·
[固定相关位置和单篇证据广度后的选择](docs/EVIDENCE_CHOICE_PROTOCOL_20261203.md) ·
[同预算的词级匹配对照](docs/NATIVE_TOKEN_MATCH_PROTOCOL_20261203.md) ·
[独立 FreshStack 全库实验](docs/FRESHSTACK_GODOT_PROTOCOL_20261203.md) ·
[官方训练题最少需要几篇不同文档](docs/NATIVE_MINIMUM_EVIDENCE_INVENTORY_20261203.md) ·
[同两篇文档换题后的证据选择和成本](docs/RECIPROCAL_SUPPORT_RESULTS_20261203.md) ·
[三套独立数据上的迁移差异与证据位置](docs/TRANSFER_EVIDENCE_MIX_RESULTS_20261203.md) ·
[微调在 BRIGHT 找回哪些文档](docs/BRIGHT_BOUNDARY_TRANSFER_RESULTS_20261203.md) ·
[多跳问答和时间新闻的匹配复验](docs/BOUNDARY_MULTIHOP_REPLICATION_RESULTS_20261203.md) ·
[原生 1,211 题的正例隔离三折实验](docs/NATIVE_SUPPORT_DISJOINT_CROSSFIT_PROTOCOL_20261203.md) ·
[BRIGHT 全库实测与推理成本](docs/BRIGHT_FULL_PIPELINE_RESULTS_20261203.md) ·
[当前两条全库实验与进度](docs/RESEARCH_STATUS_20261202_NIGHT.md) ·
[新检索底座与严格对照](docs/STRONG_DENSE_BACKBONE_PROTOCOL_20261202.md) ·
[234 道独立新题确认与实测成本](docs/PROBE_BGE_FRESH_CONFIRMATION_RESULTS_20261202.md) ·
[全窗口教师能力筛查](docs/FULL_WINDOW_TEACHER_RESULTS_20261202.md) ·
[BRIGHT 实际全语料流水线协议](docs/BRIGHT_FULL_PIPELINE_PROTOCOL_20261202.md) ·
[较强底座的内部提分](docs/ADAPTED_TWO_PROBE_BGE_RESULTS_20261202.md) ·
[十二组条件训练与后续选择](docs/CONDITIONAL_RESIDUAL_RESULTS_20261202.md) ·
[窗口聚合的原生与独立数据检验](docs/MAX_WINDOW_OPPORTUNITY_EXTERNAL_RESULTS_20261202.md) ·
[433 题原生任务迁移与完整成本](docs/EXTRACTIVE_NATIVE_RESULTS_20261202.md) ·
[未使用新题上的完整流水线确认](docs/SURVIVOR_FRESH_RESULTS_20261202.md) ·
[全库补回遗漏文档](docs/TWO_PROBE_RESULTS_20261202.md) ·
[独立新题上的证据链验证](docs/ORDINARY_NOMINATION_FRESH_RESULTS_20261202.md) ·
[独立数据的召回复验](docs/TWO_PROBE_EXTERNAL_RESULTS_20261202.md) ·
[末步证据为何难找](docs/BRIDGE_REFERENCE_DIAGNOSTIC_20261202.md) ·
[题面中作者提问与引用的对照](docs/SOURCE_ROLE_POOLING_RESULTS_20261202.md) ·
[前十换位实验](docs/DEEP_NOMINATION_RESULTS_20261201.md) ·
[候补与证据步骤](docs/SUPPORT_ANCHOR_RESULTS_20261201.md) ·
[训练答案与学生迁移](docs/TRAIN_ANSWER_SIGNAL_RESULTS_20261201.md) ·
[融合机制与独立验证](docs/CANDIDATE_EVIDENCE_FLOW_RESULTS_20261201.md) ·
[前期中文研究汇报](docs/RESEARCH_STATUS_20261130.md) ·
[仓库导航](docs/REPOSITORY_GUIDE.md) ·
[全部研究文档](docs/README.md) ·
[完整历史首页](README_HISTORY.md)

</details>

## Current results and their scope

| Result | Score / finding | Evidence |
| --- | --- | --- |
| Maintained competition system | **0.40674** on 519 official dev queries / 13 domains | [Official dev replay](results/analysis/evidence_consensus_head_official_dev_20261126.json) · [TREC runs](runs/maintained_consensus_dev) · [Measured inference cost](docs/OFFICIAL_INFERENCE_COST_20261203.md) |
| Native minimum evidence, official TRAIN only | 584 annotated queries require multiple documents. For 214 the full evidence is in the dense top 100 and additional positives must enter the top ten. For another 57 a different choice of positives achieves complete evidence at exactly the original nDCG. | [Optimal witnesses, explicit replacement rankings and metric headroom](docs/NATIVE_MINIMUM_EVIDENCE_INVENTORY_20261203.md) |
| Independent full-corpus BRIGHT transfer | On 1,384 queries / 12 collections, tuned BGE increased frozen-retrieval fusion from 0.15212 to 0.16732. Documents originally at dense ranks 11–100 contributed 0.01019 of the 0.01520 gain. | [Full factorial and costs](docs/BRIGHT_FULL_PIPELINE_RESULTS_20261203.md) · [Boundary analysis](docs/BRIGHT_BOUNDARY_TRANSFER_RESULTS_20261203.md) |
| Independent multi-hop transfer | On 192 MuSiQue and 42 temporal-news queries, tuning the same BGE reduced nDCG@10 by 0.02969 and 0.01795 with adapted dense retrieval. Separate source-role comparisons characterize sensitivity to changing the question. | [Matched systems and evidence annotations](docs/BOUNDARY_MULTIHOP_REPLICATION_RESULTS_20261203.md) · [Crossed support decisions](docs/RECIPROCAL_SUPPORT_RESULTS_20261203.md) |
| New canonical-BGE internal comparison and fresh confirmation | Fixed 1:1 fusion with adapted two-probe pools changes domain-macro nDCG@10 by **+0.005286 / +0.004545** on historical native 242 / 191 panels. Frozen independent confirmation on **192 MuSiQue + 42 temporal-news** questions gives **+0.004104 / 0**: the registered joint gate fails. Official dev is unchanged. | [Fresh results, mechanism and full cost](docs/PROBE_BGE_FRESH_CONFIRMATION_RESULTS_20261202.md) · [Native scope](docs/ADAPTED_TWO_PROBE_BGE_RESULTS_20261202.md) |
| Native training panels, 242 / 191 questions | Three seeds recovered more relevant documents at a fixed 100-candidate budget, mean Recall@100 **+0.01799 / +0.02018**. The same frozen MiniLM with original dense-score fusion changed nDCG@10 by **+0.00120 / −0.00076** on seed 431. | [Candidate and scoring interventions](docs/TWO_PROBE_RESULTS_20261202.md) |
| Independent evidence-chain study | On 192 new MuSiQue questions, 80.21% bridge recall versus 59.38% final-step recall in the fused top ten. Local exchanges missed their registered ranking gate across MuSiQue and 64 new temporal-news questions. | [Fresh transfers, intervals and inference costs](docs/ORDINARY_NOMINATION_FRESH_RESULTS_20261202.md) |
| Frozen manuscript system | **0.3581**, versus matched zero-shot fusion **0.3249** | [Manuscript](docs/PAPER_4PAGE.md), [version note](docs/PAPER_VERSION_NOTE_20261130.md) |
| Latest matched training-coverage study | 450 → 1,210 official fitting queries; **+0.01361 Recall@100** at matched updates on the 242-query / 13-domain panel | [Complete report](docs/QUERY_DATA_COVERAGE_RESULTS_20261130.md) |
| Reserved independent confirmation | Fresh MuSiQue 48 + temporal-news 32; all four cases and three seeds retained | [Results, intervals and actual costs](docs/QUERY_DATA_COVERAGE_RESULTS_20261130.md) |
| Candidate-set intervention and fixed-budget reference scales | Dropping only the bottom ten changed top-ten membership on 24.1% of the 450-query native panel by domain macro. On 64 new MuSiQue questions the same-candidate comparison was 0.66028 → 0.66414 (paired 95% interval for the gain includes zero). | [Interventions, independent confirmation and costs](docs/CANDIDATE_EVIDENCE_FLOW_RESULTS_20261201.md) |

The competition score was verified on 2026-11-26. The training-coverage study,
completed on 2026-11-30, adds no official-dev/test evaluation. It finishes
18 new trajectories and 36 budget checkpoints; the recent research programme
totals 90 fits for that programme; later lightweight fits are recorded separately. External transfer scores use their own fixed corpora and
baselines. They are reported separately from competition results.

The paper remains a **draft**. Its current source/PDF are a snapshot of the
0.3581 system and fusion analysis; later experiments are retained in dated
reports for the next manuscript revision.

## Read the research

The central question is how improvements in individual retrieval components
translate into the final combined ranking. Studies cover fusion-score
behavior, evidence retention, controlled candidate exchanges, query-only
adaptation and independent transfer.

| Start here | Purpose |
| --- | --- |
| [Current Chinese report](docs/RESEARCH_PROGRESS_20261203.md) | Competition result, independent evaluations, measured cost and current experiments |
| [Latest coverage protocol](docs/QUERY_DATA_COVERAGE_PROTOCOL_20261130.md) and [results](docs/QUERY_DATA_COVERAGE_RESULTS_20261130.md) | Match domain exposure and update budgets while expanding official training coverage |
| [Three-seed protection / fusion study](docs/QUERY_STABILITY_AND_FUSION_RESULTS_20261130.md) | Evidence-preservation controls and complete candidate/scoring comparisons |
| [Final-ranking objective comparison](docs/FUSION_QUERY_CORRECTION_RESULTS_20261130.md) | Registered failed gate, retained controls and training inventory |
| [Research log](docs/RESEARCH_LOG.md) | Chronological attempts, fixes and decisions |
| [All documents by topic](docs/README.md) | Protocols, results, transfer and historical plans |

The latest coverage study's primary extra-data fusion effects on fresh
MuSiQue/news are **+0.00301 / +0.00449**, with intervals spanning zero.
The registered longer-budget contrasts improve MuSiQue support recall and
news ranking. The complete report retains both findings, every seed and
actual calls, input tokens, inference time, memory and GPU-hours per 1,000
questions. Expanded coverage supplies a stronger baseline for method research.

## Reproduce and inspect

```text
python scripts/check_claims.py
python scripts/verify_probe_results.py --root D:/RETECO
python scripts/build_query_coverage_report.py
```

The claims checker verifies the registered manuscript and system claims.
The probe verifier uses the local official training judgments and public
rankings to recompute 106 native domain-macro scores and their per-domain
components. The coverage report rebuilds its tables, domain sensitivity
and figures from public summary JSONs.

For training, retrieval, scoring and full pipeline commands, read
[REPRODUCE.md](docs/REPRODUCE.md). The original submission wrapper is
specified in [SUBMISSION.md](docs/SUBMISSION.md); it reproduces the frozen
paper pipeline and has its own cache-provenance checks. Later evidence and
consensus stages are documented in their dated system reports.

## Repository map

| Path | Contents |
| --- | --- |
| [docs/](docs/README.md) | Current entry points, protocols, results, logs and historical notes |
| [scripts/](scripts/README.md) | Core retrieval/training code, analyses and report builders |
| [results/](results/README.md) | Summaries, query scores, hashes, bootstrap records and claims |
| [runs/](runs/README.md) | TREC rankings retained under their original experiment names |
| [ops/](ops/README.md) | Launchers and historical execution helpers |
| [paper/main.pdf](paper/main.pdf) | Frozen ACL-template manuscript; source in [docs/PAPER_4PAGE.md](docs/PAPER_4PAGE.md) |
| [reteco_server/](reteco_server) | Historical server-side experiment helpers |
| [plots/](plots) | Standalone scientific figures |

Official corpus/index files, dense vector banks and model weights stay in
the local project and are excluded from Git. The official v1.1 collection
has 1,167,159 documents, 1,211 train queries and 519 dev queries. Model and
checkpoint identifiers are in [MODEL_MANIFEST.json](results/MODEL_MANIFEST.json)
and [CHECKPOINTS.md](results/CHECKPOINTS.md). The latest query study uses only
official RETECO training questions; independent datasets are used for transfer
assessment.

## Maintenance

The 2026-12-01 organization preserves the previous extended README verbatim
as [README_HISTORY.md](README_HISTORY.md), adds missing historical source
files, and keeps existing experiment paths. See the [file audit](docs/FILE_AUDIT_20261201.md)
for exact duplicates, cleanup candidates and the sync manifest. It proposes
no deletion of experiment records.
