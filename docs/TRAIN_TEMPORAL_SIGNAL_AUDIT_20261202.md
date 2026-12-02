# Train-only temporal supervision audit and next decisions

The fresh two-probe confirmation is now closed and reported separately. It shows a modest multi-hop improvement and a flat temporal-news result, with a sizeable normalization component. Keep its policy fixed; new angle, coefficient and threshold searches on those fresh labels are excluded.

We next audited the existing official **training** annotations, without accessing dev/test. The 1,211 questions include 1,017 with query temporal events and 1,158 with time anchors. Among 4,381 positive-document annotations, 3,187 have temporal events, 3,761 have time mentions and 2,579 have at least one estimated time-scope endpoint. Both endpoints are present for 1,970. All referenced documents exist in the released corpus.

Literal source grounding is high for time mentions: **14,220 / 14,657 = 97.0%** normalized strings appear in their document. Temporal signals match **15,559 / 16,613 = 93.7%**. Event descriptions match **4,922 / 10,164 = 48.4%**, which is consistent with many being paraphrases rather than source spans. Literal matching measures grounding only; it does not establish correct event alignment, time interpretation or relevance. Estimated document scope is not automatically a validity interval for every statement in that document.

This supports a concrete next preparation task: construct provenance-preserving training examples with the raw question, an existing gold document, its literally grounded time spans and explicit annotation type/confidence. Audit query-event versus document-event correspondence before any relation label or temporal negative is assigned. Preserve distinct roles for event paraphrases, literal time expressions and estimated document scope. Human-auditable examples should precede training, rather than treating all dates as interchangeable constraints.

Older project experiments already tested organizer summaries, temporal query views, step supervision, model adaptation, longer contexts and pair comparisons. In particular, the early summary retrieval experiment mostly favored complete questions; 4B longer continuous evidence also underperformed its matched excerpt control. These are recorded boundaries, not missing experiments to rerun automatically. A new temporal-supervision experiment needs an explicit difference in its learning signal and a same-budget control against the existing model.

## Novelty check against recent work

[Difficulty-Gated Fusion of Reasoning Views for Temporal Retrieval](https://arxiv.org/abs/2608.08940) already combines temporal reasoning reformulations using per-query score-distribution features and a small learned gate on TEMPO. Thus reasoning-view fusion, score-shape features and query-specific weights are prior work, not standalone novelty claims for this project. Our new candidate/reference factorial instead measures how changing candidates affects both evidence availability and the effective fusion scale; the fresh test gives its empirical boundary. Benchmark versions, splits and retrievers differ, so absolute numbers from that paper are not matched comparisons.

[Adaptive Retrieval for Reasoning](https://aclanthology.org/2026.acl-long.1734/) already uses reasoning plans to drive selective retrieval during reranking. Calling retrieval of missing evidence a new general architecture would overlap this prior. Any next method must show a distinct, tested contribution such as reliable event-to-evidence supervision, rather than renaming adaptive retrieval.

The immediate work is annotation-grounding and correspondence preparation. This audit is not a trained method or a new score. Keep the competition system, independent benchmarks, privileged training annotations and deployable query/document inputs explicitly separate.

Reproduce with `python scripts/audit_train_temporal_guidance.py --output results/analysis/train_guidance_signal_audit_20261202.json`. The output preserves per-domain counts and SHA-256 of each training-guidance source. No corpus text is published by this audit.
