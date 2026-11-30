# Query adaptation: related work and the precise current hypothesis

The result motivating the new experiment is a measured separation between improved first-stage nDCG and retained evidence availability. The native eight-epoch query adapter improves nDCG on both historical held panels but loses Recall@100 on one; higher-budget training loses Recall@100 on both. All document vectors are fixed. The complete registered curve and independent transfer are in [the result report](QUERY_ADAPTER_RESULTS_20261130.md).

| Primary work | Established contribution relevant here | Comparison in this project |
| --- | --- | --- |
| [Goswami et al., Query Drift Compensation, CoLLAs 2025](https://mlanthology.org/collas/2025/goswami2025collas-query/) | Studies compatibility between updated embedding models and previously indexed document vectors; uses query/document embedding distillation and query drift compensation. | Directly motivates retaining a matched embedding-distillation control. Query drift itself has prior work. Our current test uses single-stage RETECO-only fitting and measures per-step support preservation against aggregate-positive and distribution controls. |
| [Tamber et al., Teaching Dense Retrieval Models to Specialize, 2025](https://arxiv.org/abs/2502.19712) | Reports retrieval degradation under ordinary InfoNCE specialization and examines listwise teacher distillation and query augmentation. | Training degradation under specialization also has prior evidence. This project uses original official labels with no synthetic query augmentation, and tests one-sided preservation of previously attained evidence-step mass. |
| [Xiong et al., Multi-Hop Dense Retrieval, ICLR 2021](https://openreview.net/pdf?id=EMHoBG0avc1) | Develops efficient iterative retrieval for complex questions on HotpotQA and multi-evidence FEVER. | Evidence-aware retrieval has established methods. The current intervention keeps one query-model input and fixed document vectors, with explicit preservation controls and independent transfer. |
| [Zhao et al., BeamDR, NAACL 2021](https://aclanthology.org/2021.naacl-main.368/) | Composes queries with retrieval history and searches evidence chains using dense retrieval. | Iterative query/evidence composition is an alternative system design. It has its own inference budget; it is separate from the fixed single-query encoder test. |
| [Bai et al., M3, LREC-COLING 2024](https://aclanthology.org/2024.lrec-main.947/) | Combines objectives in a recursive multi-hop dense sentence retriever, evaluated on FEVER. | Mixed losses and recursive retrieval are established. The step-versus-positive floor contrast tests the specific supervision role with all other fitting settings fixed. |
| [Yun and Kim, Beyond One-Shot Expansion, CIKM 2026](https://arxiv.org/abs/2609.07050) | Uses training-free evidence-conditioned exploration, contrastive passage facets and coverage-aware selection, with MuSiQue, HotpotQA and 2WikiMultihopQA experiments. | Recent evidence/coverage-aware retrieval also has explicit precedents. This project tests a training penalty preserving evidence groups under a one-query inference budget, with its own component-transfer evaluation. |

The present method hypothesis is narrow and falsifiable: protecting each already-attained evidence-group probability separately may improve the ranking/availability tradeoff relative to protecting the aggregate positive set, a full candidate-score distribution, or the original query vector. The four controls make those alternatives concrete. A probability floor during fitting is a soft penalty; its effect on actual held-query support coverage is the measured outcome. [Protocol and pre-assessment amendment](EVIDENCE_PRESERVING_QUERY_PROTOCOL_20261130.md)

The comparison addresses the above primary sources; it is a targeted literature review rather than an exhaustive firstness claim. The experiment's value rests on the matched controls, inference cost and independent transfer. The frozen official submission system and external component results retain separate tables and roles.

## Update after the three-seed and fixed-CE confirmation

The [completed follow-up](QUERY_STABILITY_AND_FUSION_RESULTS_20261130.md)
retains ordinary, aggregate-positive and KL protection across three seeds.
KL has the highest first-stage external means. The next question concerns
how adapted retrieval contributes to final fusion while retaining evidence;
the step-specific gate remains failed. The following primary-source
abstracts were checked on 2026-11-30:

| Primary source | Established contribution | Implication for our comparison |
| --- | --- | --- |
| [Zhang et al., HLATR, 2022](https://arxiv.org/abs/2205.10569) | Adds a lightweight list-aware transformer combining retrieval and reranking features. | Coupling stages has clear precedent; our empirical question concerns query adaptation under a fixed index/CE and must include simpler calibration controls. |
| [Maekawa et al., Align Then Adapt / ERA, revised August 2026](https://arxiv.org/abs/2604.03403) | Aligns a strong query embedder with a lightweight document embedder, then adapts query representations with limited labels without rebuilding the index. | Query-only index reuse is an established design. Our current evidence concerns retained support and its effect on the fixed downstream fusion. |
| [Wang et al., DEPT, August 2026](https://arxiv.org/abs/2608.17632) | Preserves document embeddings during unified query-expansion and retrieval training, with stable cached targets and index reuse. | Embedding preservation itself has close contemporary work. Compare the actual protected object, deployment budget and final ranking, rather than claiming preservation as a new general concept. |

These are targeted abstract-level comparisons; model-specific reproduction
of ERA/DEPT has not been performed. The immediate experimental requirement
is a final-ranking improvement over ordinary query training, KL protection
and calibration-only fixes, using shared candidate statistics and genuinely
held confirmation predictions. The completed round establishes the tradeoff
and its stability; it leaves this new method comparison as the next phase.
