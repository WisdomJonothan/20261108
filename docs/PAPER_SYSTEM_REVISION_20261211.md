# From Candidate Evidence to the Final Top Ten in RETECO Track 1a

System paper working draft, December 2026

## Abstract

We present a retrieval system for temporally constrained questions in SemEval-2027 RETECO Track 1a. It combines dense retrieval, a domain-adapted cross-encoder, an explicit candidate expansion, and ordinal evidence judgments. Four ranked views select the final documents, followed by a single verified exchange at rank one. The system reaches **0.40674** domain-macro nDCG@10 on the released development set, up from **0.35810** for our initial dense and cross-encoder system. Of the **0.04864** gain, **0.03167** comes from judged relevant documents entering and leaving the top ten. Controlled studies then distinguish candidates available to the evidence reader, membership in the final ten, and position within that ten. Expanding the reader's shortlist creates judged headroom. Using a candidate's assigned pool slot in rank fusion makes many newly retrieved positives ineligible for the top ten even when promoted to first by the cross-encoder. Matching the edit count exposes losses from displacing earlier relevant results. Reusing candidates from the original retrieval route improves admissions at a fixed reading budget. An order intervention explains why some paired evidence judgments lose those gains. We release rankings, matched controls and inference costs.

## 1. Task and evaluation

Track 1a ranks documents from a supplied domain corpus for a complete query whose information need includes temporal conditions. TEMPO provides the benchmark and step annotations [@abdallah2026]. We use the organizer's deduplicated v1.1 release, which has 1,167,159 documents across 13 domains, 1,211 training questions and 519 development questions. The official metric averages binary nDCG@10 within each domain and then gives each domain equal weight. We use the step judgments to analyze evidence coverage alongside the query-level metric. The official system indexes the organizer corpus only. Independent data are used in research evaluations of frozen components and rankings. [Task description](https://datascienceuibk.github.io/RETECO/task.html) · [Dataset release](https://huggingface.co/datasets/DataScience-UIBK/RETECO-SemEval2027) · [Official evaluation protocol](https://datascienceuibk.github.io/RETECO/participate.html)

We report the maintained policy on development, where 49 distinct complete predictions had been recorded. New method selection uses TRAIN partitions grouped by shared positives or query family where applicable. Paired intervals describe variation within the evaluated set. Hidden test evaluation is pending. [Evaluation provenance](PAPER_VERSION_NOTE_20261130.md)

## 2. Retrieval and evidence grading

We retrieve 1,000 candidates per domain with mxbai-embed-large-v1. Fine-tuned title-query BGE reranks the first 100 using maximum window scores and equal-z fusion. Full-question BGE provides later comparisons, and BGE-base-en-v1.5 supplies a second dense index. [Baseline and checkpoint recipe](PAPER_4PAGE.md) · [Live inputs](SUBMISSION.md)

Qwen3-8B compares 99 documents to baseline rank five in both orders. Its comparison features and baseline score set the expanded order. Six early comparisons from the 18-comparison bank choose a protected head or directional fallback. A fitted reference policy uses two Qwen3-Reranker-4B excerpt views to select ten from 30. On the broader 60-document pool, Qwen3-Reranker-8B and Yuanbao-Reranker-0.6B nominate two outsiders from each half. [Reference and candidate routing](SUBMISSION.md#from-anchor-scores-to-a-ten-document-run)

Qwen3-4B-Instruct-2507 grades each of the ten retained and four nominated documents with the full question and up to two excerpts. Four rating tokens define an expected grade in [0, 3]. The evidence-first grader generates a quote and reason before scoring. The verified view uses its grade when the quote appears in the excerpt and the direct grade otherwise. Both views blend the grade with the original position. We fuse them with the reference and 8B pointwise rankings using offset-60 RRF [@cormack2009]. A verified candidate in positions 2–5 can become first if it is in the 8B top five, reaches a reasoned score of 2, and outgrades the incumbent by 0.5. [Prompts and thresholds](EVIDENCE_REASONER_20261125.md)

## 3. Development-set results

| System | Domain-macro nDCG@10 |
| --- | ---: |
| Organizer BM25 | 0.11470 |
| Dense retrieval | 0.29428 |
| Dense and zero-shot BGE | 0.32491 |
| Dense and fine-tuned BGE | 0.35810 |
| Expanded evidence system, pre-consensus reference | 0.39589 |
| Four-list consensus | 0.40400 |
| Four-list consensus with first-position exchange | **0.40674** |

From the fine-tuned BGE system to the maintained system, new positives contribute +.04782 and departing positives cost .01615, giving a net membership contribution of **+.03167**. Movement of retained positives gives **+.01697**. The paired shared-evidence interval for the total gain is [+0.03001, +0.06839], and all 13 domain means rise. This accounting covers the difference between the complete systems. The matched comparison from the pre-consensus reference to the four-list policy gives +.00811 [+0.00426, +0.01224]. The subsequent head exchange adds +.00274 [−0.00408, +0.00976] while keeping the same ten document IDs. [Released-run attribution](PAPER_VERSION_NOTE_20261130.md#where-the-released-official-dev-score-came-from-december-3) · [Matched evidence stages](EVIDENCE_REASONER_20261125.md#combine-rankings-across-evidence-views)

Domain-macro annotated step coverage rises from **65.65%** for the pre-consensus reference to **66.99%** for the maintained configuration. At the same 14-document budget, the explanation-first grader with 50% rank blending scores .40059 by itself, versus .38815 with direct grading and .39536 with the quotation-check fallback. Quote provenance, relevance to the whole query and coverage of the annotated steps provide complementary diagnostics of the evidence decisions. [Score and coverage controls](EVIDENCE_REASONER_20261125.md#official-dev-with-the-rule-fixed-on-training) · [Maintained coverage](EVIDENCE_REASONER_20261125.md#let-two-scorers-justify-a-change-at-rank-one)

## 4. Why candidate gains and ordering gains differ

An earlier comparison on the same 519 dev topics motivated the controlled interventions. The full-question cross-encoder scores .3152 on its own, versus .2765 for the title-query model. Under the same equal-weight standardized dense fusion, the full-question score is .3443 and the title-query score is .3575. The earlier matched-pool and score-profile analyses show that standalone ranking quality and the contribution of that ranking to the combined system can diverge. [Earlier fusion comparison and controls](PAPER_4PAGE.md#56-a-better-cross-encoder-is-not-a-better-system)

For a query with binary labels, the difference between two nDCG@10 scores equals the discounted gain of entering positives, minus the old discounted gain of departing positives, plus the gain from moving retained positives. All terms use the same ideal DCG from the complete query judgments. The identity holds for each query and therefore after domain averaging. It lets us test whether a proposed intervention expands access to relevant documents, admits more of them, or uses the same ten more effectively. [Per-query implementation and released rankings](PAPER_VERSION_NOTE_20261130.md#where-the-released-official-dev-score-came-from-december-3)

**Access.** On 351 training-side queries, expanding 14 candidates to 60 adds **0.10024** [0.07418, 0.12935] to ideal single-admission gain with rank one protected. Actual same-bank gains are **+.00072** on 109 questions, **+.01267** on 242 and **+.00041** on 183. On the 242, 135 newly read positives yield 23 nominations and nine admissions. Net membership contributes **+.01312**. Without the single IOTA query the gain is **+.00577**. At 14 reads, uncovered-clause selection finds 61 relevant outsiders and scores .27891. Mean-rank selection finds 54 and scores .28065. [Width, allocation and confirmation](READING_CONFIRMATION_20261212.md) · [183-query confirmation](SUPPORT_DISJOINT_WIDTH_20261212.md)

Across all 1,211 RETECO TRAIN queries, expanding the raw mxbai pool from 30 to 100 adds **.15698** to label-guided ideal nDCG@10 and **.00928** to the held-out BGE fusion. The fused top tens add 63 positives and lose 25. BGE alone adds 186 and loses 254, and the previously retained positives contribute **−.01696** through rank changes. The nested pools share the logits and use the same per-pool fusion rule. [Width controls and attribution](DEEP_CUTOFF_BGE_20261213.md#observed-effect-of-the-original-candidate-width)

**Membership.** At depth ten in each of four lists, (c) appearances receive at least (c/70) under offset-60 RRF, while (c-1) appearances receive at most ((c-1)/61). Thus vote count strictly orders groups before the head swap. Subtracting the first excluded rank's credit (1/71) per appearance removes the fixed credit for membership and preserves comparisons within each vote-count group. On 506 training-side queries, that change admits 179 lower-count documents. Seven are judged relevant, and 14 relevant documents depart. Net membership contributes −.00182 and changes to retained positives contribute +.00074. The overall change is −.00108 [−.00360, +.00111]. [Frozen ballots and controls](TRUNCATED_RRF_CUTOFF_20261211.md)

A fixed-pool intervention gives each newly retrieved positive first place in the cross-encoder ranking in turn, preserving the other CE comparisons. Among **131** added positives across 1,022 RETECO TRAIN questions, **1** can enter the fusion top ten using its assigned candidate slot and **49** can enter using its actual best retrieval-source rank. The same test on independent BRIGHT gives **0** and **17** out of **124**. This conditional reachability measures the effect of the retrieval vote on a single promotion. In a separate maintained-system replay with the same sixty document grades and **336** exchanges per policy on 183 TRAIN questions, allowing substitutions at all ten ranks instead of the last three reduces nDCG@10 by **.02394**. Both policies add **13** relevant documents. Full-range substitution removes **27** relevant incumbents versus **10** with tail-only access. [Single-promotion audit](OFFICIAL_QUERY_GUIDANCE_RETRIEVAL_20261212.md#matched-window-results-on-1022-train-questions) · [Equal-count evidence replacements](FULL_HEAD_EVIDENCE_BUDGET_20261212.md#matched-budget-results)

**Position.** In an exploratory matched crossing, keep the original ten IDs and order them with the modified score. This gives +.00068 [−.00018, +.00181] on native TRAIN. Keeping the original order rule while allowing modified membership gives −.00174 [−.00407, +.00014]. In a new comparison on the maintained 183-topic TRAIN panel, restricting which document pairs can invert reduces new relevance-order errors from 49 to 20 at the same 317 inversions, and increases nDCG@10 by +.00833 against the mean-grade ordering control. The original order remains slightly ahead. [Exact inversion-budget comparisons](FIXED_TEN_INVERSIONS_20261212.md#results-on-fixed-membership) [Membership-by-order crossing](TRUNCATED_RRF_CUTOFF_20261211.md#follow-up-crossing-membership-and-order)

A second replay keeps the same ten documents and CE scores and compares using native retrieval ranks with using slots assigned by the candidate budget. On 183 TRAIN discovery queries, the best native rank from either retrieval list raises nDCG@10 by **+.00576** [−.00070, +.01301] when we reorder only the original ten. Rank-one crossings account for **+.00528** of that gain. A single swap of the nominated first document gives **+.00577**, with seven corrected and two displaced positives at rank one. This is a fixed-score diagnostic on the training-side discovery cohort. [Source-rank and first-place replay](SOURCE_RANK_FUSION_20261212.md#rank-one-replay)

**Selecting the entrant.** With four candidates and the same number of rank-ten edits per domain, Yuanbao gains **+.00205** [+.00056, +.00381] on 1,022 RETECO TRAIN questions by mixing new and previously retrieved candidates instead of prioritizing new ones. The parallel BRIGHT gain is **+.00161** [+.00044, +.00281]. Using the same mixed candidates, replacing BGE with Yuanbao changes native nDCG@10 by **−.00007**. Among the 25 steps newly covered by mixed Yuanbao in RETECO, 23 are supplied by documents accessible to the original retriever. [Matched reading, admission and step coverage](CUTOFF_PROVENANCE_READER_20261212.md)

**Presentation in pair comparisons.** We hold the four candidates, excerpts, target roles, and batch shapes fixed while varying source pairing and target position. Moving the target to the end restores **+.00200** [+.00072, +.00357] under same-source pairing on RETECO and **+.00168** [+.00064, +.00277] on BRIGHT. Changing position under cross-source pairing changes scores by .00000 and −.00006. Same-source pair accuracy goes from 10/40 to 30/40 and from 12/45 to 35/45 on the two panels. The restored rankings are close to pointwise **(+.00018, −.00003)**. Prior work motivates testing order and answer-token placement [@qin2024; @tang2024order; @wei2024]. Our control shows how position interacts with retrieval provenance while holding the admission budget fixed. [Matched-position and inference-cost results](CUTOFF_PASSAGE_POSITION_20261212.md)

## 5. Independent checks

With membership fixed, revised ordering raises nDCG@10 by +.00427 [+.00209, +.00665] on 192 MuSiQue questions and +.00815 [−.00035, +.03234] on 42 temporal MultiHop-RAG questions [@trivedi2022; @tang2024]. On MuSiQue, moving the same 18 approved documents to third instead of first gives +.01188 [+.00514, +.01979]. [Membership and placement](TRUNCATED_RRF_CUTOFF_20261211.md) · [MuSiQue transfer](EXTERNAL_HEAD_TRANSFER_20261211.md)

On 1,384 BRIGHT questions [@su2025], the same fixed-membership source-rank replay improves collection-macro nDCG@10 by **+.00230** [+.00013, +.00466]. Removing seven lexically overlapping topics leaves **+.00227** [+.00005, +.00475]. Rank one contributes **+.00119**. The full ordering replay reuses the existing scores. [BRIGHT controls and overlap check](SOURCE_RANK_FUSION_20261212.md#matched-membership-and-order-results)

The BRIGHT width comparison uses the original corpus and all 12 collections. Expanding the raw mxbai pool from 30 to 100 raises label-guided ideal nDCG@10 by **.15394** and the RETECO-tuned BGE fusion by **.00837**. Excluding seven recognized overlap queries leaves a fused increase of **.00839**. [Independent width comparison](DEEP_CUTOFF_BGE_20261213.md#independent-bright-width-comparison)

With identical 30-document candidates, estimating the dense score spread from the top 100 and the BGE spread from the same 30 grades raises fused nDCG@10 by **.00281** on RETECO TRAIN and **.00274** on BRIGHT. A score-only prediction of the wide BGE spread gives **+.00323** and **+.00102** on the two tasks. The simpler scale change achieves the higher BRIGHT point estimate, with the same 30 BGE grades per query. [Fixed-cost calibration and overlap sensitivity](DEEP_CUTOFF_BGE_20261213.md#candidate-access-and-score-standardization)

A separate Qwen evidence diagnostic distinguishes relative preference from approval. A threshold fitted to thirteen authored RETECO claims raises balanced accuracy on 24 disjoint source pairs from **52.08% to 60.42%**. On natural MuSiQue support reversals, the same topical model prefers the supporting passage **80.22%** of the time. Transferring the RETECO threshold moves binary balanced accuracy from **64.24% to 51.52%**, as supporting-passage acceptance drops from **55.43% to 3.04%**. The diagnostic uses separate claim- and paragraph-level labels. [Independent support-boundary test](GROUNDED_ROLE_THRESHOLD_TRANSFER_20261213.md)

On QASPER [@dasigi2021], RETECO-trained query adaptation gains +.01169 within the supplied papers and −.00360 across the 416-paper pool. At a fixed expansion of 512 paragraphs, changing competitors shifts the gain by +.00611 [+0.00118, +0.01120]. [Same-question scope comparison](QASPER_CANDIDATE_GROWTH_20261205.md)

On the TIQ author test split, we use a fixed pool of **20,624** published evidence snippets to retrieve evidence for the main question and the implicit time constraint [@jia2024tiq]. Our mxbai encoder scores **.97382** nDCG@10 versus **.92924** for the merged lexical reference and covers both evidence roles in **97.05%** versus **93.15%** of top tens. Over the same dense hundred, native-trained BGE alone scores .94820, while equal-z fusion reaches **.98695** and **98.40%** both-role coverage. The pool consists of the authors' released evidence snippets. [Corpus, test predictions and independent scoring](TIQ_INDEPENDENT_RETRIEVAL_20261212.md)

## 6. Compute and reproducibility

The archived run averages 456 LLM decisions and 257,305 input tokens per query with all 18 intermediate comparisons. The six-comparison path corresponds to 432 decisions and 243,569 tokens. The full archive sums to 88.20 device-seconds per query, or 24.50 GPU-hours per thousand, with a single-device peak of 21.45 GiB. At an hourly price (p), this is (24.50p) per thousand. API charges are zero. [Stage timings and throughput](OFFICIAL_INFERENCE_COST_20261203.md)

The position study adds 6,117 inputs and 4,737,225 tokens in 477.84 synchronized seconds, with 4.42 GiB peak allocation. Archive replay reproduces all 5,190 dev positions. A 26-topic live rehearsal matches 1,560 8B scores, 20 final top-ten sets and 14 exact orders. All 13 domain exports pass format checks. [Archive and live verification](SUBMISSION.md) · [Joint live rehearsal](LIVE_CONSENSUS_CHAIN_20261211.md#live-result)

## References

[abdallah2026] Abdelrahman Abdallah, Mohammed Ali, Muhammad Abdul-Mageed, and Adam Jatowt. 2026. [TEMPO: A realistic multi-domain benchmark for temporal reasoning-intensive retrieval](https://arxiv.org/abs/2601.09523). arXiv:2601.09523.

[cormack2009] Gordon V. Cormack, Charles L. A. Clarke, and Stefan Büttcher. 2009. [Reciprocal rank fusion outperforms Condorcet and individual rank learning methods](https://cormack.uwaterloo.ca/cormacksigir09-rrf.pdf). SIGIR.

[dasigi2021] Pradeep Dasigi, Kyle Lo, Iz Beltagy, Arman Cohan, Noah A. Smith, and Matt Gardner. 2021. [A dataset of information-seeking questions and answers anchored in research papers](https://aclanthology.org/2021.naacl-main.365/). NAACL.

[jia2024tiq] Zhen Jia, Philipp Christmann, and Gerhard Weikum. 2024. [TIQ: A benchmark for temporal question answering with implicit time constraints](https://qa.mpi-inf.mpg.de/tiq/). Companion Proceedings of the ACM Web Conference.

[qin2024] Zhen Qin, Rolf Jagerman, Kai Hui, Honglei Zhuang, Junru Wu, Le Yan, Jiaming Shen, Tianqi Liu, Jialu Liu, Donald Metzler, Xuanhui Wang, and Michael Bendersky. 2024. [Large language models are effective text rankers with pairwise ranking prompting](https://aclanthology.org/2024.findings-naacl.97/). Findings of NAACL.

[su2025] Hongjin Su, Howard Yen, Mengzhou Xia, Weijia Shi, Niklas Muennighoff, Han-yu Wang, Haisu Liu, Quan Shi, Zachary S. Siegel, Michael Tang, Ruoxi Sun, Jinsung Yoon, Sercan O. Arik, Danqi Chen, and Tao Yu. 2025. [BRIGHT: A realistic and challenging benchmark for reasoning-intensive retrieval](https://arxiv.org/abs/2407.12883). arXiv:2407.12883.

[tang2024] Yixuan Tang and Yi Yang. 2024. [MultiHop-RAG: Benchmarking retrieval-augmented generation for multi-hop queries](https://arxiv.org/abs/2401.15391). arXiv:2401.15391.

[tang2024order] Raphael Tang, Crystina Zhang, Xueguang Ma, Jimmy Lin, and Ferhan Ture. 2024. [Found in the middle: Permutation self-consistency improves listwise ranking in large language models](https://aclanthology.org/2024.naacl-long.129/). NAACL.

[trivedi2022] Harsh Trivedi, Niranjan Balasubramanian, Tushar Khot, and Ashish Sabharwal. 2022. [MuSiQue: Multihop questions via single-hop question composition](https://aclanthology.org/2022.tacl-1.31/). Transactions of the Association for Computational Linguistics.

[wei2024] Sheng-Lun Wei, Cheng-Kuang Wu, Hen-Hsen Huang, and Hsin-Hsi Chen. 2024. [Unveiling selection biases: Exploring order and token sensitivity in large language models](https://aclanthology.org/2024.findings-acl.333/). Findings of ACL.
