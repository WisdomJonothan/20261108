# 研究文档目录

由 `python scripts/build_repository_index.py` 生成。原文档路径保持不变；日期是文件名中的阶段标识，当前状态从中文汇报进入。

[仓库首页](../README.md) · [当前进度](CURRENT_PROGRESS_20261211.md) · [研究进度详录](RESEARCH_PROGRESS_20261203.md) · [历次实验汇总](RESEARCH_STATUS_20261202_NIGHT.md) · [此前中文研究汇报](RESEARCH_STATUS_20261130.md) · [仓库导航](REPOSITORY_GUIDE.md) · [文件核查](FILE_AUDIT_20261201.md) · [完整历史首页](../README_HISTORY.md)

本目录收录 328 份文档。另有[历史便签说明](archive/README.md)。

## 当前入口、复现与稿件

| 日期 | 文档 | 类型 |
| --- | --- | --- |
| — | [Reproducing the frozen system from nothing](REPRODUCE.md) | 说明 / 分析 |
| — | [仓库导航与维护约定](REPOSITORY_GUIDE.md) | 说明 / 分析 |
| — | [Team Name at SemEval-2027 Task 1: Multi-evidence re-ranking with a frozen first stage (4-page system description draft)](PAPER_4PAGE.md) | 说明 / 分析 |
| 20261211 | [From Candidate Evidence to the Final Top Ten in RETECO Track 1a](PAPER_SYSTEM_REVISION_20261211.md) | 说明 / 分析 |
| 20261213 | [RETECO 当前进度 · 截至 2026 年 12 月 13 日](CURRENT_PROGRESS_20261211.md) | 说明 / 分析 |
| 20261203 | [RETECO 研究进度（更新至 2026 年 12 月 11 日）](RESEARCH_PROGRESS_20261203.md) | 说明 / 分析 |
| 20261203 | [Compute used by the maintained RETECO dev system](OFFICIAL_INFERENCE_COST_20261203.md) | 说明 / 分析 |
| 20261202 | [Active research, 2026-12-02 night](RESEARCH_STATUS_20261202_NIGHT.md) | 说明 / 分析 |
| 20261201 | [仓库文件核查与整理记录：2026-12-01](FILE_AUDIT_20261201.md) | 说明 / 分析 |
| 20261130 | [2026-11-30：本轮研究结果与贡献定位](RESEARCH_STATUS_20261130.md) | 说明 / 分析 |
| 20261130 | [Manuscript and research-result versions](PAPER_VERSION_NOTE_20261130.md) | 说明 / 分析 |

## 查询适配、训练覆盖与证据保留

| 日期 | 文档 | 类型 |
| --- | --- | --- |
| 20261130 | [Move step supervision into the first-stage query encoder](STEP_QUERY_ADAPTER_PROTOCOL_20261130.md) | 协议 |
| 20261130 | [Three-seed evidence protection and fixed-CE integration — 2026-11-30](QUERY_STABILITY_AND_FUSION_RESULTS_20261130.md) | 结果 |
| 20261130 | [Query-relative representation selection: complete controlled test](QUERY_RELATIVE_STATE_RESULTS_20261130.md) | 结果 |
| 20261130 | [Fit the representation subspace after conditioning on the query](QUERY_RELATIVE_STATE_PROTOCOL_20261130.md) | 协议 |
| 20261130 | [Multi-seed stability and end-to-end query protection](QUERY_PROTECTION_STABILITY_PROTOCOL_20261130.md) | 协议 |
| 20261130 | [Query-update direction and radius: complete mechanism audit](QUERY_DIRECTION_AUDIT_RESULTS_20261130.md) | 结果 |
| 20261130 | [Separate query-update direction from update magnitude](QUERY_DIRECTION_AUDIT_PROTOCOL_20261130.md) | 协议 |
| 20261130 | [Official-query coverage under matched training budgets: complete results](QUERY_DATA_COVERAGE_RESULTS_20261130.md) | 结果 |
| 20261130 | [Official-query coverage under matched training budgets](QUERY_DATA_COVERAGE_PROTOCOL_20261130.md) | 协议 |
| 20261130 | [Query-adapter optimization budget follow-up](QUERY_BUDGET_PROTOCOL_20261130.md) | 协议 |
| 20261130 | [Fixed-document query adaptation: first-stage results and budget curve](QUERY_ADAPTER_RESULTS_20261130.md) | 结果 |
| 20261130 | [Query adaptation: related work and the precise current hypothesis](QUERY_ADAPTATION_RELATED_WORK_20261130.md) | 说明 / 分析 |
| 20261130 | [Post-assessment radius audit for fixed-candidate query correction](FUSION_QUERY_RADIUS_AUDIT_20261130.md) | 说明 / 分析 |
| 20261130 | [Fixed-candidate fusion query correction: completed results — 2026-11-30](FUSION_QUERY_CORRECTION_RESULTS_20261130.md) | 结果 |
| 20261130 | [Fixed-candidate query correction: registered next comparison](FUSION_QUERY_CORRECTION_PROTOCOL_20261130.md) | 协议 |
| 20261130 | [Evidence-preserving query adaptation: complete five-way comparison](EVIDENCE_PRESERVING_QUERY_RESULTS_20261130.md) | 结果 |
| 20261130 | [Protect already retrievable evidence during query adaptation](EVIDENCE_PRESERVING_QUERY_PROTOCOL_20261130.md) | 协议 |

## 融合、评分与最终排序

| 日期 | 文档 | 类型 |
| --- | --- | --- |
| 20261212 | [Preserve native retrieval ranks for newly admitted candidates](SOURCE_RANK_FUSION_20261212.md) | 说明 / 分析 |
| 20261211 | [Distinguish unread documents from documents ranked below the cutoff](UNREAD_EVIDENCE_FUSION_20261211.md) | 说明 / 分析 |
| 20261211 | [Compare majority fusion at two reader budgets on independent corpora](PAIRWISE_FUSION_READ_BUDGET_20261211.md) | 说明 / 分析 |
| 20261205 | [Does a reranker add evidence beyond the first-stage score?](CONDITIONAL_SCORE_FUSION_20261205.md) | 说明 / 分析 |
| 20261201 | [A fixed-budget reference sample for fusion](REFERENCE_SCALE_PILOT_20261201.md) | 说明 / 分析 |
| 20261201 | [Reference-scale confirmation on previously unused MuSiQue questions](REFERENCE_SCALE_CONFIRMATION_20261201.md) | 说明 / 分析 |
| 20261201 | [从召回到前十：候选集合、融合尺度与固定预算验证](CANDIDATE_EVIDENCE_FLOW_RESULTS_20261201.md) | 结果 |
| 20261201 | [Candidate changes and the final ten](CANDIDATE_EVIDENCE_FLOW_PROTOCOL_20261201.md) | 协议 |
| 20261130 | [Learning which order errors matter inside a fixed ten](SAME_TEN_DISCOUNT_PROTOCOL_20261130.md) | 协议 |
| 20261130 | [Which order errors matter in the same ten documents?](SAME_TEN_DISCOUNT_20261130.md) | 说明 / 分析 |
| 20261127 | [Train the reranker for the ranking that actually gets served](FUSION_OBJECTIVE_SAME_TEN_20261127.md) | 说明 / 分析 |
| 20261127 | [Test a fifth vote from a separate cross-encoder](FIFTH_RANKER_20261127.md) | 说明 / 分析 |
| 20261127 | [Compare two independent textual scores under the same rank constraint](DUAL_CROSS_ENCODER_20261127.md) | 说明 / 分析 |
| 20261127 | [Learn which vote combinations predict relevance](CONDITIONAL_RANK_FUSION_20261127.md) | 说明 / 分析 |
| 20261127 | [Calibrate a stable rank correction on training data](CALIBRATED_SAME_TEN_20261127.md) | 说明 / 分析 |
| 20261125 | [Add a specialist relevance score on the fixed 34-document pool](SPECIALIST_SHORTLIST_FUSION_20261125.md) | 说明 / 分析 |
| 20261125 | [Where the current RETECO ranking can gain more](RERANKING_HEADROOM_20261125.md) | 说明 / 分析 |
| 20261125 | [When to replace the first result after an accepted rerank](RANK1_CONFIRMATION_20261125.md) | 说明 / 分析 |
| 20261125 | [Train against the fused rank at ten](FUSION_AWARE_RANKING_20261125.md) | 说明 / 分析 |
| 20261125 | [Fusion calibration at a fixed 8B inference budget](ANCHOR_FUSION_CALIBRATION_20261125.md) | 说明 / 分析 |
| 20261124 | [Fixed-budget position repair · 2026-11-24](POSITION_REPAIR_20261124.md) | 说明 / 分析 |
| 20261122 | [Why the dev score is 0.3581](SCORE_DIAGNOSIS_20261122.md) | 说明 / 分析 |

## 时间条件与独立任务

| 日期 | 文档 | 类型 |
| --- | --- | --- |
| 20261211 | [Track which events are visible on newly assessed relevant documents](WIDE_READER_EVENT_VISIBILITY_20261211.md) | 说明 / 分析 |
| 20261203 | [独立时间检索中，第二路名次的价值](LONGMEMEVAL_SECOND_RETRIEVER_ORDER_20261203.md) | 说明 / 分析 |
| 20261203 | [Does binding a timestamp to its own passage help a frozen retrieval system?](LONGMEMEVAL_DATE_BINDING_PROTOCOL_20261203.md) | 协议 |
| 20261203 | [Independent temporal transfer on ChronoQA](CHRONOQA_YEAR_GROUNDING_20261203.md) | 说明 / 分析 |
| 20261202 | [Train-only temporal supervision audit and next decisions](TRAIN_TEMPORAL_SIGNAL_AUDIT_20261202.md) | 说明 / 分析 |
| 20261129 | [Separate event identity, support, and explicit contradiction on TimeQA facts](TIMEQA_PROOF_PROTOCOL_20261129.md) | 协议 |
| 20261129 | [Locate the event interval before checking the requested year](TIMEQA_INTERVAL_SELECTION_PROTOCOL_20261129.md) | 协议 |
| 20261129 | [Test whether the requested event owns the time in natural RETECO evidence](TEMPORAL_BINDING_REPLAY_20261129.md) | 说明 / 分析 |
| 20261129 | [Locate time evidence in unmodified source excerpts](NATURAL_INTERVAL_PROTOCOL_20261129.md) | 协议 |
| 20261129 | [Rank the first results with a minimal time-condition edit](MINIMAL_TIME_HEAD_20261129.md) | 说明 / 分析 |
| 20261128 | [Check which event a year belongs to before editing rank ten](EVENT_YEAR_ADMISSION_20261128.md) | 说明 / 分析 |
| 20261127 | [Which event owns the date?](TEMPORAL_DATE_BINDING_20261127.md) | 说明 / 分析 |
| 20261127 | [Select an excerpt by the event near its date](EVENT_DATE_WINDOW_20261127.md) | 说明 / 分析 |
| 20261127 | [Change the date while preserving the excerpt](DATE_ONLY_MASKING_20261127.md) | 说明 / 分析 |
| 20261126 | [Separate temporal contradictions from missing evidence](TEMPORAL_CONFLICT_RERANKING_20261126.md) | 说明 / 分析 |
| 20261125 | [Retrieve separate evidence with the original query text](TEMPORAL_QUERY_VIEWS_20261125.md) | 说明 / 分析 |
| 20261125 | [Temporal conditions on fixed evidence pairs](TEMPORAL_QUERY_CONTRAST_20261125.md) | 说明 / 分析 |

## 证据判断、候选交换与迁移

| 日期 | 文档 | 类型 |
| --- | --- | --- |
| — | [FollowIR transfer: plan and status (2026-11-20, revised)](FOLLOWIR_TRANSFER.md) | 说明 / 分析 |
| — | [Full-question CE calibration follow-up](CALIBRATION_FOLLOWUP.md) | 说明 / 分析 |
| 20261212 | [Move deeper native candidates into a fixed thirty-document budget](TRAIN_DEEP_CANDIDATE_COMPRESSION_20261212.md) | 说明 / 分析 |
| 20261212 | [Independent transfer to TIQ's implicit temporal evidence](TIQ_INDEPENDENT_RETRIEVAL_20261212.md) | 说明 / 分析 |
| 20261212 | [Confirm the value of wide evidence reading across disjoint question families](SUPPORT_DISJOINT_WIDTH_20261212.md) | 说明 / 分析 |
| 20261212 | [Wide evidence reading on all 13 RETECO training domains](READING_CONFIRMATION_20261212.md) | 说明 / 分析 |
| 20261212 | [Retrieve with the organizer's query-side temporal guidance](OFFICIAL_QUERY_GUIDANCE_RETRIEVAL_20261212.md) | 说明 / 分析 |
| 20261212 | [Train nomination to predict the benefit of a first-ten exchange](NOVEL_ADMISSION_CALIBRATION_20261212.md) | 说明 / 分析 |
| 20261212 | [Select within and between sources at fixed reading cost](MIXED_NOMINEE_SELECTION_20261212.md) | 说明 / 分析 |
| 20261212 | [Audit the published first-place exchange under two evaluation weightings](MAINTAINED_HEAD_EXCHANGE_IMPACT_20261212.md) | 说明 / 分析 |
| 20261212 | [Link the requested event to its temporal condition in the original passage](HEAD_RELATION_BINDING_20261212.md) | 说明 / 分析 |
| 20261212 | [Cross the choice of queries and candidates for first-place changes](HEAD_QUERY_NOMINEE_CROSS_20261212.md) | 说明 / 分析 |
| 20261212 | [Select first-rank changes with the promoted document fixed](HEAD_QUERY_GATE_20261212.md) | 说明 / 分析 |
| 20261212 | [A third document as a check on a proposed first-rank swap](HEAD_PAIR_CONSISTENCY_20261212.md) | 说明 / 分析 |
| 20261212 | [Locate grounded evidence in the head reader's actual excerpts](HEAD_EXCERPT_GEOMETRY_20261212.md) | 说明 / 分析 |
| 20261212 | [Test evidence support and explicit temporal conflict in the top three](HEAD_CONFLICT_CHECKS_20261212.md) | 说明 / 分析 |
| 20261212 | [Which queries and candidates should compete for the first rank?](HEAD_ACTION_ACCESS_20261212.md) | 说明 / 分析 |
| 20261212 | [Open more of the maintained top ten to evidence-based repair](FULL_HEAD_EVIDENCE_BUDGET_20261212.md) | 说明 / 分析 |
| 20261212 | [Guarded ordering within the maintained top ten](FIXED_TEN_INVERSIONS_20261212.md) | 说明 / 分析 |
| 20261212 | [Transfer the evidence-reading width experiment to two independent benchmarks](EXTERNAL_EVIDENCE_WIDTH_20261212.md) | 说明 / 分析 |
| 20261212 | [Cross explained evidence admissions with direct-score placement](EXPLANATION_RANK_RETENTION_20261212.md) | 说明 / 分析 |
| 20261212 | [Spend eight extra explanations on candidates that could enter the top ten](EXPLANATION_ADMISSION_BUDGET_20261212.md) | 说明 / 分析 |
| 20261212 | [Allocate costly evidence reading by its expected contribution to the final ten](EXPECTED_MEMBERSHIP_READ_BUDGET_20261212.md) | 说明 / 分析 |
| 20261212 | [Predict the value of admitting a deep candidate into a fixed reading slot](DEEP_CUTOFF_EXCHANGE_20261212.md) | 说明 / 分析 |
| 20261212 | [Read deep challengers on the frozen slot-30 topics](DEEP_CUTOFF_READER_20261212.md) | 方案 / 复现 |
| 20261213 | [Follow the admitted documents through a held-out BGE](DEEP_CUTOFF_BGE_20261213.md) | 对照 / 分析 |
| 20261213 | [Learn which small reorderings improve a fixed top ten](CONDITIONAL_HEAD_ORDER_20261213.md) | 对照 / 分析 |
| 20261213 | [Freeze the support boundary before testing new source pairs](GROUNDED_ROLE_THRESHOLD_TRANSFER_20261213.md) | 对照 / 分析 |
| 20261213 | [Compare ten raw and ten semantic challengers for the same vacancy](DEEP_SHORTLIST_BGE_20261213.md) | 对照 / 分析 |
| 20261212 | [Read same-source and cross-source candidate pairs](CUTOFF_SOURCE_COMPARISONS_20261212.md) | 说明 / 分析 |
| 20261212 | [Compare newcomers and shared candidates at a five-document reading budget](CUTOFF_PROVENANCE_READER_20261212.md) | 说明 / 分析 |
| 20261212 | [Isolate passage position in paired evidence judgments](CUTOFF_PASSAGE_POSITION_20261212.md) | 说明 / 分析 |
| 20261212 | [Place one admitted document while retaining the other nine](CUTOFF_ADMITTED_PLACEMENT_20261212.md) | 说明 / 分析 |
| 20261211 | [Separate evidence grades from inherited positions in wide reading](WIDE_READER_POSITION_PRIOR_20261211.md) | 说明 / 分析 |
| 20261211 | [Admit the same documents while preserving absolute ranks](VACATED_RANK_PLACEMENT_20261211.md) | 说明 / 分析 |
| 20261211 | [Separate presence and rank position in four-vote retrieval fusion](TRUNCATED_RRF_CUTOFF_20261211.md) | 说明 / 分析 |
| 20261211 | [Can a reranker use two disjoint source spans together?](SPAN_JOINT_INTERACTION_20261211.md) | 说明 / 分析 |
| 20261211 | [Allocate fourteen explanations by their possible effect on the final ten](SELECTIVE_EXPLANATION_REPLAY_20261211.md) | 说明 / 分析 |
| 20261211 | [Does visible retained evidence improve one-document decisions?](RETAINED_EVIDENCE_PAIR_20261211.md) | 说明 / 分析 |
| 20261211 | [Selecting two retained documents for a rank-eight judgment](RETAINED_CONTEXT_SELECTION_20261211.md) | 说明 / 分析 |
| 20261211 | [Trade depth for breadth at the same retained-context budget](RETAINED_CONTEXT_BREADTH_20261211.md) | 说明 / 分析 |
| 20261211 | [Spend four evidence reads on still-uncovered requirements](RESIDUAL_READ_BUDGET_20261211.md) | 说明 / 分析 |
| 20261211 | [Reserve two of four evidence reads for individual rankers](RESERVE_EVIDENCE_SLOTS_20261211.md) | 说明 / 分析 |
| 20261211 | [Learn which proposed replacements can change retrieval relevance](REPLACEMENT_RELEVANCE_20261211.md) | 说明 / 分析 |
| 20261211 | [Test a protected tenth-slot challenge from a reader-specific vote](READER_VOTE_CHALLENGE_20261211.md) | 说明 / 分析 |
| 20261211 | [Separate stable evidence preference from the combined layout effect](RANK8_ORDER_AND_LABEL_20261211.md) | 说明 / 分析 |
| 20261211 | [Trace relevant candidates through the rank-eight judge](RANK8_JUDGE_DECISION_PATH_20261211.md) | 说明 / 分析 |
| 20261211 | [Cross document placement and answer letters in rank-eight judging](RANK8_FACTORIAL_LAYOUT_20261211.md) | 说明 / 分析 |
| 20261211 | [Which annotated events reach the replacement judge?](RANK8_EXCERPT_VISIBILITY_20261211.md) | 说明 / 分析 |
| 20261211 | [How far should an approved document move?](PROMOTION_LANDING_20261211.md) | 说明 / 分析 |
| 20261211 | [Where does one-document promotion lose its headroom?](PROMOTION_CANDIDATE_SCOPE_20261211.md) | 说明 / 分析 |
| 20261211 | [Verify the original pointwise rerankers](POINTWISE_CHECKPOINT_REPLAY_20261211.md) | 说明 / 分析 |
| 20261211 | [Compare judgment capacity and complementary votes on the same sixty documents](MATCHED_WIDE_READER_MODELS_20261211.md) | 说明 / 分析 |
| 20261211 | [Does a changed set of comparisons alter the replacement decision?](LIVE_PAIR_ROUTING_20261211.md) | 说明 / 分析 |
| 20261211 | [Verify the original consensus on the same 26 topics end to end from shortlists](LIVE_CONSENSUS_CHAIN_20261211.md) | 说明 / 分析 |
| 20261211 | [Trace final-rank variation to the evidence reader and ranking inputs](LIVE_CHAIN_SCORE_ATTRIBUTION_20261211.md) | 说明 / 分析 |
| 20261211 | [Distinguish shared evidence from complementary evidence in a replacement](JOINT_EVIDENCE_LABELS_20261211.md) | 说明 / 分析 |
| 20261211 | [Read the evidence before committing a first-place promotion](HEAD_EVIDENCE_GATE_20261211.md) | 说明 / 分析 |
| 20261211 | [Read two more outsiders while preserving the original results as fallbacks](GRADE_BUDGET_REALLOCATION_20261211.md) | 说明 / 分析 |
| 20261211 | [Does full-question CE precision change which pairs are judged?](FULL_CE_ROUTING_PRECISION_20261211.md) | 说明 / 分析 |
| 20261211 | [Text-gated promotions on held-out retrieval collections](EXTERNAL_HEAD_TRANSFER_20261211.md) | 说明 / 分析 |
| 20261211 | [How much can a wider evidence reader recover on the same shortlist?](EVIDENCE_READING_WIDTH_20261211.md) | 说明 / 分析 |
| 20261211 | [Check dependence and domain mix in the locked evidence cohorts](EVIDENCE_COHORT_OVERLAP_20261211.md) | 说明 / 分析 |
| 20261211 | [Keep the entrant fixed and vary which old result leaves](DISPLACED_EVIDENCE_20261211.md) | 说明 / 分析 |
| 20261211 | [Choosing a final position for one document](DIRECT_PROMOTION_20261211.md) | 说明 / 分析 |
| 20261211 | [Estimate what a promotion costs each overtaken result](CROSSING_GAIN_20261211.md) | 说明 / 分析 |
| 20261211 | [Test one prior-free evidence vote with the maintained three-pass reader](CROSSED_BALLOTS_THREE_PASS_20261211.md) | 说明 / 分析 |
| 20261211 | [Does an evidence score change survive consensus?](CONSENSUS_PROMOTION_20261211.md) | 说明 / 分析 |
| 20261211 | [Compare the same four layouts on native and independent evidence pairs](COMPACT_FACTORIAL_TRANSFER_20261211.md) | 说明 / 分析 |
| 20261211 | [Integrating over candidate-dependent fusion scales](CANDIDATE_SCALE_STABILITY_20261211.md) | 说明 / 分析 |
| 20261211 | [Check whether archived scores can replace a new evidence vote](CACHED_WIDE_READER_CONTROL_20261211.md) | 说明 / 分析 |
| 20261211 | [Reuse prompt prefixes in the shared-reference judge](ANCHOR_PREFIX_REUSE_20261211.md) | 说明 / 分析 |
| 20261211 | [Pinned Qwen3-8B anchor replay](ANCHOR_CHECKPOINT_REPLAY_20261211.md) | 说明 / 分析 |
| 20261210 | [Can the same-year localization effect improve document ranking?](YEAR_CONDITIONED_RANKING_20261210.md) | 说明 / 分析 |
| 20261210 | [Locate the annotated event when both passages contain the same year](SAME_YEAR_EVIDENCE_LOCALIZATION_20261210.md) | 说明 / 分析 |
| 20261210 | [Does the location of a second strong window help rank documents?](ORDERED_WINDOW_EVIDENCE_20261210.md) | 说明 / 分析 |
| 20261205 | [Can agreement across training runs support safer rank changes?](UNANIMOUS_HEAD_PROMOTION_20261205.md) | 说明 / 分析 |
| 20261205 | [How QASPER retrieval changes as candidate pools grow](QASPER_CANDIDATE_GROWTH_20261205.md) | 说明 / 分析 |
| 20261205 | [让训练目标直接看到前百竞争边界](COMPETITIVE_RETRIEVAL_MARGIN_20261205.md) | 说明 / 分析 |
| 20261203 | [Can adapting the document space improve absolute full-corpus retrieval?](TWO_SIDED_DENSE_PROTOCOL_20261203.md) | 协议 |
| 20261203 | [第一阶段找到的证据不同，能解释多少迁移差异？](TRANSFER_EVIDENCE_MIX_RESULTS_20261203.md) | 结果 |
| 20261203 | [Does the location of available evidence explain the transfer reversal?](TRANSFER_EVIDENCE_MIX_PROTOCOL_20261203.md) | 协议 |
| 20261203 | [两种检索器找到的候选，能否由同一个评分器接住？](STRONG_DENSE_BACKBONE_RESULTS_20261203.md) | 结果 |
| 20261203 | [把训练采样集中在最可能越过候选边界的文档](STRATIFIED_CORPUS_COMPETITION_20261203.md) | 说明 / 分析 |
| 20261203 | [固定 100 篇精排，只增加可见的检索名次](RETRIEVER_CUTOFF_EVIDENCE_PROTOCOL_20261203.md) | 协议 |
| 20261203 | [两个检索器认可同一篇文档，值多少排序分？](RETRIEVER_CORROBORATION_20261203.md) | 说明 / 分析 |
| 20261203 | [同两篇文档换一道问题，重排器会换对证据吗？](RECIPROCAL_SUPPORT_RESULTS_20261203.md) | 结果 |
| 20261203 | [Can the same reranker reverse its document preference when the supporting question changes?](RECIPROCAL_SUPPORT_PROTOCOL_20261203.md) | 协议 |
| 20261203 | [Can scores from unrelated questions identify a reusable document preference?](RECIPROCAL_REFERENCE_PROTOCOL_20261203.md) | 协议 |
| 20261203 | [在独立科研问答中，检索器能否找齐证据段落？](QASPER_INDEPENDENT_TRANSFER_20261203.md) | 说明 / 分析 |
| 20261203 | [用两种呈现顺序检验早期证据的影响](ORDER_STABLE_EVIDENCE_20261203.md) | 说明 / 分析 |
| 20261203 | [Does token-level matching admit relevant documents beyond the fitted cross-encoder?](NATIVE_TOKEN_MATCH_PROTOCOL_20261203.md) | 协议 |
| 20261203 | [在从训练正例隔离的 1,211 道原生题上，微调究竟改善了什么](NATIVE_SUPPORT_DISJOINT_CROSSFIT_RESULTS_20261203.md) | 结果 |
| 20261203 | [A native reranker comparison on held-out positive evidence](NATIVE_SUPPORT_DISJOINT_CROSSFIT_PROTOCOL_20261203.md) | 协议 |
| 20261203 | [原来缺失的证据步骤，有多少随新候选进入前十？](NATIVE_SECOND_SOURCE_STEP_FLOW_20261203.md) | 说明 / 分析 |
| 20261203 | [第二路检索器的排序信息值多少？在 767 道题上的折外复验](NATIVE_SECOND_RETRIEVER_ORDER_20261203.md) | 说明 / 分析 |
| 20261203 | [Can literal passage continuation recover missing evidence?](NATIVE_PASSAGE_CONTINUATION_20261203.md) | 说明 / 分析 |
| 20261203 | [How many distinct documents do the released evidence steps require?](NATIVE_MINIMUM_EVIDENCE_PROTOCOL_20261203.md) | 协议 |
| 20261203 | [RETECO 里哪些题确实需要找齐多篇文档？](NATIVE_MINIMUM_EVIDENCE_INVENTORY_20261203.md) | 说明 / 分析 |
| 20261203 | [两路提名、固定百篇预算的原生检索实验](NATIVE_FIXED_BUDGET_NOMINATION_20261203.md) | 说明 / 分析 |
| 20261203 | [FreshStack Godot4 independent full-corpus transfer](FRESHSTACK_GODOT_PROTOCOL_20261203.md) | 协议 |
| 20261203 | [Does a ranker choose complementary evidence among equally relevant documents?](EVIDENCE_CHOICE_PROTOCOL_20261203.md) | 协议 |
| 20261203 | [学到的查询表示和文档表示，哪一部分发生了迁移？](DENSE_PROJECTION_TRANSFER_20261203.md) | 说明 / 分析 |
| 20261203 | [训练时见到的候选，能否代表上线后的竞争？](DENSE_COMPETITION_SCOPE_20261203.md) | 说明 / 分析 |
| 20261203 | [同样多的相关段落，为什么会漏掉不同线索？](COVERAGEBENCH_CRUX_RESULTS_20261203.md) | 结果 |
| 20261203 | [Transfer of the RETECO reranker to CoverageBench news passages](COVERAGEBENCH_CRUX_PROTOCOL_20261203.md) | 协议 |
| 20261203 | [Does the content already ranked first help select the next evidence?](CONTEXTUAL_EVIDENCE_ORDER_20261203.md) | 说明 / 分析 |
| 20261203 | [RETECO-trained retrieval components on BRIGHT](BRIGHT_FULL_PIPELINE_RESULTS_20261203.md) | 结果 |
| 20261203 | [微调重排器在 BRIGHT 上找回了哪些文档](BRIGHT_BOUNDARY_TRANSFER_RESULTS_20261203.md) | 结果 |
| 20261203 | [Where does the transferred reranking gain occur?](BRIGHT_BOUNDARY_TRANSFER_PROTOCOL_20261203.md) | 协议 |
| 20261203 | [同一个微调重排器，在多跳段落和时间新闻上的表现](BOUNDARY_MULTIHOP_REPLICATION_RESULTS_20261203.md) | 结果 |
| 20261203 | [Does task-tuned reranking recover deeper evidence on multi-hop questions?](BOUNDARY_MULTIHOP_REPLICATION_PROTOCOL_20261203.md) | 协议 |
| 20261203 | [Can a diversity intervention preserve the relevance decisions shared by two rankers?](AGREEMENT_DIVERSIFICATION_PROTOCOL_20261203.md) | 协议 |
| 20261202 | [用首批文档的分歧寻找遗漏证据](TWO_PROBE_RESULTS_20261202.md) | 结果 |
| 20261202 | [Do the documents recovered by two retrieval probes reach the final ten?](TWO_PROBE_RERANK_20261202.md) | 说明 / 分析 |
| 20261202 | [Does the direction help at equal amounts of candidate replacement?](TWO_PROBE_REPLICATION_20261202.md) | 说明 / 分析 |
| 20261202 | [扩展前百候选能找回哪一步证据？](TWO_PROBE_EXTERNAL_RESULTS_20261202.md) | 结果 |
| 20261202 | [Does two-direction retrieval recover the missing last step?](TWO_PROBE_EXTERNAL_PROTOCOL_20261202.md) | 协议 |
| 20261202 | [保留原有文档顺序后，新增证据产生了多少收益](SURVIVOR_ORDER_RESULTS_20261202.md) | 结果 |
| 20261202 | [Preserve the old relative order while inserting newly retrieved evidence](SURVIVOR_ORDER_PROTOCOL_20261202.md) | 协议 |
| 20261202 | [128 道未使用新题上的确认结果](SURVIVOR_FRESH_RESULTS_20261202.md) | 结果 |
| 20261202 | [Confirm the frozen evidence insertion rule on unused questions](SURVIVOR_FRESH_PROTOCOL_20261202.md) | 协议 |
| 20261202 | [Replace the full first-stage representation, not another shortlist score](STRONG_DENSE_BACKBONE_PROTOCOL_20261202.md) | 协议 |
| 20261202 | [独立稀疏匹配信号能否帮助新增文档进入前十](SPARSE_NOMINATION_RESULTS_20261202.md) | 结果 |
| 20261202 | [Can an independent lexical signal identify the useful disagreements?](SPARSE_NOMINATION_PROTOCOL_20261202.md) | 协议 |
| 20261202 | [长问题拆出一段以后，哪一步改变了检索结果？](SOURCE_ROLE_POOLING_RESULTS_20261202.md) | 结果 |
| 20261202 | [Does an author's question retrieve better when it is read in context?](SOURCE_ROLE_POOLING_PROTOCOL_20261202.md) | 协议 |
| 20261202 | [从首轮文档选择反馈方向的结果](SELECTIVE_PROBE_RESULTS_20261202.md) | 结果 |
| 20261202 | [Can the first retrieval predict which feedback direction helps?](SELECTIVE_PROBE_PROTOCOL_20261202.md) | 协议 |
| 20261202 | [Does naming time in the retrieval instruction change the ranking?](QWEN_TIME_WORD_CONTROL_20261202.md) | 说明 / 分析 |
| 20261202 | [Match the query text used by the two fixed retrieval backbones](QWEN_QUERY_SURFACE_PROTOCOL_20261202.md) | 协议 |
| 20261202 | [同一百篇候选上，更换向量检索模型有多大作用](QWEN_EMBEDDING_RESULTS_20261202.md) | 结果 |
| 20261202 | [Does the multi-probe retrieval signal survive the final scorer?](PROBE_SCORE_TRANSFER_20261202.md) | 说明 / 分析 |
| 20261202 | [只给新文档使用检索来源分数：结果与边界](PROBE_NEWCOMER_SCORING_RESULTS_20261202.md) | 结果 |
| 20261202 | [Score newcomers using the query that retrieved them, while preserving old scores](PROBE_NEWCOMER_SCORING_PROTOCOL_20261202.md) | 协议 |
| 20261202 | [Fixed two-probe BGE: fresh independent confirmation](PROBE_BGE_FRESH_CONFIRMATION_RESULTS_20261202.md) | 结果 |
| 20261202 | [Open the reserved independent questions for the fixed two-probe BGE pipeline](PROBE_BGE_FRESH_CONFIRMATION_PROTOCOL_20261202.md) | 协议 |
| 20261202 | [Query-budget numerical audit results, 2026-12-02](POSITION_BUDGET_AUDIT_RESULTS_20261202.md) | 结果 |
| 20261202 | [Label-free numerical check for the query-length control](POSITION_BUDGET_AUDIT_PROTOCOL_20261202.md) | 协议 |
| 20261202 | [在 256 道新题上追踪前十换位与多步证据](ORDINARY_NOMINATION_FRESH_RESULTS_20261202.md) | 结果 |
| 20261202 | [新候选是否值得继续投入](NEWCOMER_CONVERSION_RESULTS_20261202.md) | 结果 |
| 20261202 | [Diagnose candidate novelty versus rank conversion](NEWCOMER_CONVERSION_DIAGNOSTIC_PROTOCOL_20261202.md) | 协议 |
| 20261202 | [Execution-only parallelization of the unchanged native index](NATIVE_INDEX_PARALLEL_EXECUTION_20261202.md) | 说明 / 分析 |
| 20261202 | [Does the number of scored passages distort final fusion?](MAX_WINDOW_OPPORTUNITY_PROTOCOL_20261202.md) | 协议 |
| 20261202 | [文档窗口机会校正：原生面板结果](MAX_WINDOW_OPPORTUNITY_NATIVE_RESULTS_20261202.md) | 结果 |
| 20261202 | [窗口机会校正的独立数据检验](MAX_WINDOW_OPPORTUNITY_EXTERNAL_RESULTS_20261202.md) | 结果 |
| 20261202 | [328 道 History 训练题的来源、重复与模型暴露审计](HISTORY_PROBE_PANEL_20261202.md) | 说明 / 分析 |
| 20261202 | [Grounded training pairs and temporal-class audit](GROUNDED_TIME_PAIRS_PREPARATION_20261202.md) | 说明 / 分析 |
| 20261202 | [Full-window 4B specialist capacity pilot](FULL_WINDOW_TEACHER_RESULTS_20261202.md) | 结果 |
| 20261202 | [Full-window specialist capacity pilot](FULL_WINDOW_TEACHER_PROTOCOL_20261202.md) | 协议 |
| 20261202 | [双向探针与 BGE：召回收益如何进入最终排名](FROZEN_TWO_PROBE_BGE_RESULTS_20261202.md) | 结果 |
| 20261202 | [Test the successful frozen-query control with the canonical BGE reranker](FROZEN_TWO_PROBE_BGE_PROTOCOL_20261202.md) | 协议 |
| 20261202 | [Frozen evidence expansion on the native RETECO panels](EXTRACTIVE_NATIVE_RESULTS_20261202.md) | 结果 |
| 20261202 | [Transfer the frozen evidence expansion and survivor policies to RETECO domains](EXTRACTIVE_NATIVE_PROTOCOL_20261202.md) | 协议 |
| 20261202 | [提取连接实体后的证据链覆盖](EXTRACTIVE_BRIDGE_RESULTS_20261202.md) | 结果 |
| 20261202 | [Copying connecting phrases before a second retrieval](EXTRACTIVE_BRIDGE_PROTOCOL_20261202.md) | 协议 |
| 20261202 | [新证据进入 BGE 流水线后，收益被哪部分抵消](EXTRACTIVE_BGE_RESULTS_20261202.md) | 结果 |
| 20261202 | [Does entity expansion help the complete dense-plus-BGE system?](EXTRACTIVE_BGE_PROTOCOL_20261202.md) | 协议 |
| 20261202 | [从初检证据生成续问的可运行先导](EVIDENCE_FOLLOWUP_RESULTS_20261202.md) | 结果 |
| 20261202 | [Generate a follow-up query from the first retrieval](EVIDENCE_FOLLOWUP_PROTOCOL_20261202.md) | 协议 |
| 20261202 | [A model-specific optimistic bound on document-tail retrieval](DENSE_PREFIX_COVERAGE_RESULTS_20261202.md) | 结果 |
| 20261202 | [First-stage document coverage: optimistic tail-window screening](DENSE_PREFIX_COVERAGE_PROTOCOL_20261202.md) | 协议 |
| 20261202 | [Corpus markup control: existing retrieval already suppresses the pattern](CORPUS_MARKUP_CONTROL_RESULTS_20261202.md) | 结果 |
| 20261202 | [Text-only corpus markup inventory before a ranking control](CORPUS_MARKUP_CONTROL_PROTOCOL_20261202.md) | 协议 |
| 20261202 | [Learn additional retrieval utility conditional on a protected candidate set](CONDITIONAL_RESIDUAL_RETRIEVAL_PROTOCOL_20261202.md) | 协议 |
| 20261202 | [条件残差检索：十二组训练与全库检验](CONDITIONAL_RESIDUAL_RESULTS_20261202.md) | 结果 |
| 20261202 | [候选内分数完全保持时，全库检索仍会变化](CANDIDATE_OBSERVABILITY_RESULTS_20261202.md) | 结果 |
| 20261202 | [Does candidate-local preservation leave global retrieval unconstrained?](CANDIDATE_OBSERVABILITY_DIAGNOSTIC_PROTOCOL_20261202.md) | 协议 |
| 20261202 | [Additional label-free source-text overlap sensitivity](BRIGHT_QUERY_SOURCE_OVERLAP_PROTOCOL_20261202.md) | 协议 |
| 20261202 | [Full-corpus BRIGHT transfer of the actual retrieval core](BRIGHT_FULL_PIPELINE_PROTOCOL_20261202.md) | 协议 |
| 20261202 | [Matched cost reporting before effectiveness grading](BRIGHT_COST_BENCHMARK_PROTOCOL_20261202.md) | 协议 |
| 20261202 | [Does resolving the intermediate reference recover the final evidence?](BRIDGE_REFERENCE_DIAGNOSTIC_20261202.md) | 说明 / 分析 |
| 20261202 | [较强适配查询底座：通过内部推进门槛](ADAPTED_TWO_PROBE_BGE_RESULTS_20261202.md) | 结果 |
| 20261202 | [Confirm the candidate-by-reranker interaction on the stronger adapted-query base](ADAPTED_TWO_PROBE_BGE_PROTOCOL_20261202.md) | 协议 |
| 20261201 | [Can disagreement in the first five hits recover missing evidence?](TWO_PROBE_RECALL_20261201.md) | 说明 / 分析 |
| 20261201 | [训练答案中有多少排序信号，学生能学到多少](TRAIN_ANSWER_SIGNAL_RESULTS_20261201.md) | 结果 |
| 20261201 | [Training-answer vocabulary as a diagnostic for selecting evidence](TRAIN_ANSWER_SIGNAL_PROTOCOL_20261201.md) | 协议 |
| 20261201 | [深处候补的提名：重复证据和缺失步骤](SUPPORT_ANCHOR_RESULTS_20261201.md) | 结果 |
| 20261201 | [Does a genuinely relevant first piece of evidence lead to another?](SUPPORT_ANCHOR_DIAGNOSTIC_20261201.md) | 说明 / 分析 |
| 20261201 | [Does training on arbitrary document pairs calibrate the actual selected exchange?](SELECTED_PAIR_CALIBRATION_PROTOCOL_20261201.md) | 协议 |
| 20261201 | [Can changing one fusion weight reproduce a local evidence exchange?](SCALAR_OR_LOCAL_EXCHANGE_PROTOCOL_20261201.md) | 协议 |
| 20261201 | [Test a different retrieval backbone at a fixed candidate budget](QWEN_EMBEDDING_COMPARATOR_PROTOCOL_20261201.md) | 协议 |
| 20261201 | [Transfer the privileged signal through joint question–document representations](PAIRED_TEXT_ANSWER_STUDENT_PROTOCOL_20261201.md) | 协议 |
| 20261201 | [Transfer the simple relevance nomination control and grade actual swaps](ORDINARY_NOMINATION_TRANSFER_20261201.md) | 说明 / 分析 |
| 20261201 | [Freeze two independent transfers after the native matched comparison](ORDINARY_NOMINATION_FRESH_PROTOCOL_20261201.md) | 协议 |
| 20261201 | [Which part of the evidence chain survives retrieval?](EVIDENCE_CHAIN_RETRIEVAL_20261201.md) | 说明 / 分析 |
| 20261201 | [四篇候补能否真的改进前十](DEEP_NOMINATION_RESULTS_20261201.md) | 结果 |
| 20261201 | [Can training-induced rank gains nominate a useful deep challenger?](DEEP_NOMINATION_PROTOCOL_20261201.md) | 协议 |
| 20261201 | [Learn whether a candidate adds evidence when the visible result list changes](CONDITIONAL_STEP_NOMINATION_PROTOCOL_20261201.md) | 协议 |
| 20261201 | [Query-only transfer of the answer-assisted training signal](ANSWER_DIRECTION_TRANSFER_PROTOCOL_20261201.md) | 协议 |
| 20261130 | [Learn whether a first-place exchange helps](TEXT_SWAP_RESULTS_20261130.md) | 结果 |
| 20261130 | [Reading the text to find useful first-place exchanges](TEXT_SWAP_PROTOCOL_20261130.md) | 协议 |
| 20261130 | [Applying the rank-ten protocol to the archived reserve offers](TAIL_PROOF_RESERVE_AMENDMENT_20261130.md) | 说明 / 分析 |
| 20261130 | [Independent evidence scores for a protected rank-ten exchange](TAIL_PROOF_PROTOCOL_20261130.md) | 协议 |
| 20261130 | [Reversal projection and frozen-reranker state: complete results](SWAP_PROJECTION_RESULTS_20261130.md) | 结果 |
| 20261130 | [Passage reversal and information discarded by a scalar reranker](SWAP_PROJECTION_PROTOCOL_20261130.md) | 协议 |
| 20261130 | [Test source competition on fresh temporal revision pages](REVISION_PRESENTATION_PROTOCOL_20261130.md) | 协议 |
| 20261130 | [Real revisions, evidence attention and source presentation](REVISION_EVIDENCE_AND_PRESENTATION_20261130.md) | 说明 / 分析 |
| 20261130 | [Independent evidence scores for a rank-ten exchange](INDEPENDENT_EVIDENCE_TAIL_20261130.md) | 说明 / 分析 |
| 20261130 | [Conditional release of the original first result](HEAD_RELEASE_PROTOCOL_20261130.md) | 协议 |
| 20261130 | [When to release the first result in a fixed ranking](HEAD_RELEASE_20261130.md) | 说明 / 分析 |
| 20261130 | [Nominate the challenger for a single first-place swap](HEAD_NOMINATION_PROTOCOL_20261130.md) | 协议 |
| 20261130 | [Choosing the challenger to the first result](HEAD_NOMINATION_20261130.md) | 说明 / 分析 |
| 20261129 | [Find the changed evidence in a temporal comparison](REVISION_EVIDENCE_PROTOCOL_20261129.md) | 协议 |
| 20261129 | [Locked confirmation of evidence removal on RETECO History](RETECO_EVIDENCE_CONFIRMATION_PROTOCOL_20261129.md) | 协议 |
| 20261129 | [Confirmation of matched evidence removal on RETECO History](RETECO_EVIDENCE_CONFIRMATION_20261129.md) | 说明 / 分析 |
| 20261129 | [Preserve the identity of a requirement during a ranking edit](REQUIREMENT_IDENTITY_PROTOCOL_20261129.md) | 协议 |
| 20261129 | [Requirement identity, evidence retention and retrieval ranking](REQUIREMENT_IDENTITY_AND_RANKING_20261129.md) | 说明 / 分析 |
| 20261129 | [Spend the same calls on pair judgment or on more candidates](REFERENCE_OR_DEPTH_20261129.md) | 说明 / 分析 |
| 20261129 | [Rank the same evidence against competing questions](QUESTION_CONTRAST_HEAD_20261129.md) | 说明 / 分析 |
| 20261129 | [Check whether score gains come from the same passage](PASSAGE_ALIGNMENT_HEAD_20261129.md) | 说明 / 分析 |
| 20261129 | [Transfer the fixed three-outcome head model to archived external system ranks](PAIR_TRANSFER_PROTOCOL_20261129.md) | 协议 |
| 20261129 | [Predict when a head exchange changes judged relevance](PAIR_OUTCOME_PROTOCOL_20261129.md) | 协议 |
| 20261129 | [Head exchange decisions and temporal evidence selection](PAIR_OUTCOMES_AND_INTERVAL_EVIDENCE_20261129.md) | 说明 / 分析 |
| 20261129 | [Freeze the RETECO Track 1a dev exchange audit](OFFICIAL_HEAD_EXCHANGE_PROTOCOL_20261129.md) | 协议 |
| 20261129 | [Natural time evidence and exchange transfer](NATURAL_EVIDENCE_AND_EXCHANGE_20261129.md) | 说明 / 分析 |
| 20261129 | [Transfer the frozen paper system to independent evidence collections](FROZEN_EXTERNAL_STACK_20261129.md) | 说明 / 分析 |
| 20261129 | [Route extra reading by previewing evidence beyond the current head](EVIDENCE_PREVIEW_ROUTING_20261129.md) | 说明 / 分析 |
| 20261129 | [Balanced evidence pairing and independent transfer](BALANCED_EVIDENCE_TRANSFER_20261129.md) | 说明 / 分析 |
| 20261128 | [Compare evidence gained and lost by a proposed replacement](LIST_CONDITIONED_EVIDENCE_ADMISSION_20261128.md) | 说明 / 分析 |
| 20261128 | [Retrieve the difference between missing and already represented evidence](CONTRASTIVE_EVIDENCE_RETRIEVAL_20261128.md) | 说明 / 分析 |
| 20261127 | [Test a single top-ten membership change](PAIRED_MEMBERSHIP_20261127.md) | 说明 / 分析 |
| 20261127 | [Official replay of the fixed one-swap policy](LOCKED_ONE_SWAP_20261127.md) | 说明 / 分析 |
| 20261127 | [Transfer check for replacement decisions](INDEPENDENT_ADMISSION_CHECK_20261127.md) | 说明 / 分析 |
| 20261127 | [Route one admission by expected coverage of the existing list](COVERAGE_ROUTED_ADMISSION_20261127.md) | 说明 / 分析 |
| 20261125 | [Extractive evidence pointers on fixed replacement pairs](SWAP_EVIDENCE_SPANS_20261125.md) | 说明 / 分析 |
| 20261125 | [Reduce near-duplicate evidence in the 34-document fallback](SHORTLIST_REDUNDANCY_20261125.md) | 说明 / 分析 |
| 20261125 | [Fixed-budget candidate shortlists and accepted-list protection](ROUTED_SHORTLISTS_20261125.md) | 说明 / 分析 |
| 20261125 | [Select the duplicate penalty on 523 disjoint training-fold queries](REDUNDANCY_ACCUMULATION_20261125.md) | 说明 / 分析 |
| 20261125 | [Task adaptation and tie-aware evidence comparisons](QWEN_ADAPTATION_AND_PAIR_EVIDENCE_20261125.md) | 说明 / 分析 |
| 20261125 | [Choosing complementary evidence at a fixed 8B budget](EVIDENCE_SHORTLIST_20261125.md) | 说明 / 分析 |
| 20261125 | [Select a ranking or restore one displaced document](EVIDENCE_SELECTION_AND_REPAIR_20261125.md) | 说明 / 分析 |
| 20261125 | [Grade individual documents after checking their evidence](EVIDENCE_REASONER_20261125.md) | 说明 / 分析 |
| 20261125 | [Where the RETECO dev gains come from](DEV_GAIN_ATTRIBUTION_20261125.md) | 说明 / 分析 |
| 20261125 | [Candidate width and duplicate severity in the 8B fallback](CANDIDATE_WIDTH_AND_DUPLICATE_SEVERITY_20261125.md) | 说明 / 分析 |
| 20261125 | [Candidate admission and directional passage overlap](CANDIDATE_ADMISSION_AND_CONTAINMENT_20261125.md) | 说明 / 分析 |
| 20261125 | [Reduce the 8B reranking budget with protected shortlists](BUDGETED_ANCHOR_FALLBACK_20261125.md) | 说明 / 分析 |
| 20261125 | [Oversized tokens in the anchor reranker inputs](ANCHOR_PROMPT_LENGTH_20261125.md) | 说明 / 分析 |
| 20261125 | [Qwen3-8B at depth 100 on official dev](ANCHOR_OFFICIAL_DEV_20261125.md) | 说明 / 分析 |
| 20261125 | [Candidate admission and reordering with fixed relevance scores](ANCHOR_EDIT_SCOPE_20261125.md) | 说明 / 分析 |
| 20261125 | [Choosing which queries receive a deeper candidate pool](ADAPTIVE_CANDIDATE_DEPTH_20261125.md) | 说明 / 分析 |
| 20261125 | [Adaptive shortlist width at the same 8B prompt budget](ADAPTIVE_ANCHOR_WIDTH_20261125.md) | 说明 / 分析 |
| 20261125 | [Judge weight transfer on accepted lists](ACCEPTED_WEIGHT_TRANSFER_20261125.md) | 说明 / 分析 |
| 20261125 | [Verify judge weighting across every accepted list](ACCEPTED_WEIGHT_FULL_DEV_20261125.md) | 说明 / 分析 |
| 20261124 | [Supervised selection follow-up](SWAP_RISK_FOLLOWUP_20261124.md) | 说明 / 分析 |
| 20261124 | [Changing the judge on fixed replacement pairs](SWAP_JUDGE_CHECKPOINT_20261124.md) | 说明 / 分析 |
| 20261124 | [Fixed-budget semantic window selection](SEMANTIC_JUDGE_WINDOWS_20261124.md) | 说明 / 分析 |
| 20261124 | [Evidence in rejected replacement pairs](REJECTED_SWAP_EVIDENCE_20261124.md) | 说明 / 分析 |
| 20261124 | [Measuring evidence gained and lost in a replacement](JOINT_SWAP_SUPPORT_20261124.md) | 说明 / 分析 |
| 20261124 | [Confirming changes to the first three ranks](HEAD_AGREEMENT_20261124.md) | 说明 / 分析 |
| 20261124 | [CE disagreement and fixed-pool retrieval follow-up](CE_DISAGREEMENT_FOLLOWUP_20261124.md) | 说明 / 分析 |
| 20261124 | [Shared-reference relevance scoring](ANCHOR_RERANKER_20261124.md) | 说明 / 分析 |
| 20261124 | [Reaching new relevant documents with six comparisons](ABSTENTION_SHORTLIST_20261124.md) | 说明 / 分析 |
| 20261123 | [Experiment A/B (2026-11-23)](EXPERIMENT_A_B_20261123.md) | 说明 / 分析 |

## 历史计划、交接与阶段决策

| 日期 | 文档 | 类型 |
| --- | --- | --- |
| — | [SemEval 2027 RETECO system paper — submission plan](SUBMISSION_PLAN_SEMEVAL2027.md) | 说明 / 分析 |
| — | [Submission pipeline](SUBMISSION.md) | 说明 / 分析 |
| — | [RETECO Track 1a — 下一阶段实验计划（v1，2026-11-10）](RESEARCH_PLAN_NEXT.md) | 说明 / 分析 |
| — | [RETECO Track 1a — 研究全过程梳理](RESEARCH_NARRATIVE.md) | 说明 / 分析 |
| — | [RETECO Track 1a — 研究日志（长期参考版）](RESEARCH_LOG.md) | 说明 / 分析 |
| — | [Dense–cross-encoder fusion for RETECO Track 1a, and a negative result on explicit temporal modelling](PAPER_DRAFT.md) | 说明 / 分析 |
| 20261121 | [Status after the reviewer's next-phase program (2026-11-21)](STATUS_20261121.md) | 说明 / 分析 |
| 20261121 | [Decision record, 2026-11-21 (second phase, reviewer plan m02980)](DECISIONS_20261121.md) | 说明 / 分析 |
| 20261120 | [Go / no-go decisions (2026-11-20)](DECISIONS_20261120.md) | 说明 / 分析 |
| 20261119 | [RETECO research update · 2026-11-19](RESEARCH_UPDATE_20261119.md) | 说明 / 分析 |
| 20261115 | [RETECO 下一阶段：融合感知的边界纠错](archive/FUSION_RESEARCH_20261115.md) | 说明 / 分析 |
| 20261110 | [交接便签：2026-11-10 13:20 暂停，18:00 恢复](archive/HANDOFF_20261110.md) | 说明 / 分析 |
