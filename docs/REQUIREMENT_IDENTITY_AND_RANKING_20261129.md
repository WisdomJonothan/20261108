# Requirement identity, evidence retention and retrieval ranking

A strong retriever can place a useful document first and still admit a plausible replacement that answers a different requirement. This study tests what can be established from exact requirement annotations, what can be learned from available ranking scores, and how a matched language model assigns requirements to natural passages. It keeps the candidate universe fixed and distinguishes document relevance from the step identities supported by a ranking prefix. [Fixed protocols and amendments](REQUIREMENT_IDENTITY_PROTOCOL_20261129.md) · [Earlier official whole-system check](NATURAL_EVIDENCE_AND_EXCHANGE_20261129.md)

## An exact result for binary retrieval judgments

Write `S(d)` for the set of known requirements supported by document `d`. For a proposed swap between incumbent `i` and challenger `j`, a prefix changed by the swap has old support `K ∪ S(i)` and new support `K ∪ S(j)`. Here `K` is the contribution of the same retained documents at that prefix. Each evidence identity is counted once.

Suppose each document with a nonempty annotated support set is judged relevant under binary qrels. If identity preservation and count preservation disagree on an action, some changed prefix has lost at least one old identity while its total count has stayed at least as high. It must therefore also have gained an identity. Losing an identity requires a nonempty `S(i)` and gaining one requires a nonempty `S(j)`. Both documents are relevant, which makes their swap nDCG-neutral. Under this condition, preserving identities can change early evidence even when it has no advantage over preserving counts for blocking binary nDCG losses. A policy could select a different runner-up after removing a neutral edit, so this statement concerns individual actions. The converse implication from relevance to a nonempty step set is needed to protect every relevant incumbent and is empirical.

A harmful rank-one swap can pass both checks when its judged-relevant incumbent has no recorded step. At a later rank it can also pass when the earlier retained documents already cover the incumbent's steps. In the latter case, losing another source with the same role can harm binary nDCG even though the prefix retains every recorded requirement. This difference follows from the distinct objects rewarded by nDCG and coverage. It applies to the single exchange defined here. [Official scoring and temporal coverage](https://datascienceuibk.github.io/RETECO/evaluation.html)

## RETECO label audit on complete archived training rankings

Use all 883 training-side topics, 804 of which have step qrels. Among the 3,216 first-four positions for those 804 topics, 583 have both a positive document judgment and a recorded step, 48 have a positive judgment without a step, and 2,585 have neither. No step-bearing document is qrel-nonpositive in these positions. The agreement is about the released labels. A missing annotation is not a statement that the document fails to provide evidence. [All candidate actions and provenance](../results/analysis/reteco_requirement_retention_20261129.json.gz)

| Action space | Beneficial | Harmful | Harmful blocked by either gold guard | Additional neutral blocks from exact identity | Useful blocked |
| --- | ---: | ---: | ---: | ---: | ---: |
| Swap rank one with two through four | 327 | 511 | **479** | **28** | 0 |
| Swap rank two with three or four, retain rank one | 188 | 291 | **233** | **14** | 0 |

The 32 harmful first-position actions that pass exact preservation split into 18 on questions with no step judgments and 14 with a relevant incumbent that has no recorded step. For second position the corresponding 58 split into 11 with no question-level step judgments, 16 with a relevant incumbent lacking step judgments, and **31 whose incumbent's steps are already supplied by rank one**. The last group is an observed difference between complete evidence coverage and binary ranking. The 28 and 14 further vetoes preserve actual early step IDs without changing nDCG for those actions.

| Fixed candidate policy with privileged annotations | Rank-one edits | Rank-two edits |
| --- | ---: | ---: |
| Maintained domain-macro nDCG@10 | 0.30827 | 0.30827 |
| Best gain in discounted first appearances of steps | 0.37393 | 0.32094 |
| Same objective with per-prefix count guard | 0.37393 | 0.32094 |
| Same objective with per-prefix identity guard | 0.37393 | 0.32094 |
| Exact qrel oracle | 0.38344 | 0.32405 |

The step objective and both guards give identical per-query nDCG. The identity guard decreases selected edits from 263 to 253 at rank one and from 157 to 150 at rank two. The dropped edits all have zero nDCG effect. On the original learned exchanges for the two separately held training panels, both perfect guards block 17 of 21 harmful actions and none of the 38 beneficial actions. They improve the original learned macro from 0.29644 to 0.30280 and from 0.30287 to 0.31097. These are annotation-based counterfactuals, not deployed-system results. The training-side topics have earlier project exposure.

## Can the old features learn that protection?

Use the same archived features, original proposed swaps and train-only domain exclusion for two logistic guards. The only difference in fitting is the target label, either any annotated step or ordinary binary relevance. A third comparator rejects the same number of proposals as the step guard within each domain using the smallest original predicted gain. This preserves the fitted policy, candidate list and input budget. Evaluate on 242, 191 and the separate 165 History questions. [Predictions, outcomes and cost](../results/analysis/reteco_step_veto_20261129.json.gz)

| Training-side population | Frozen exchange | Step-supervised guard | Relevance-supervised guard | Quota-matched guard |
| --- | ---: | ---: | ---: | ---: |
| 242 topics | 0.29644 | 0.29632 | 0.29644 | 0.29644 |
| 191 topics | 0.30287 | 0.30287 | 0.30287 | 0.30287 |
| 165 History topics | 0.32998 | 0.32998 | 0.32998 | 0.32998 |

The step-supervised guard removes exactly one exchange in the 242-topic panel, a helpful action. The −0.00012 difference from the frozen exchange has interval [−0.00036, 0]. Both learned guards let every harmful exchange pass at the fixed probability threshold. As a threshold-free diagnostic, the soft risk `p(incumbent support) × (1 − p(candidate support))` has harm-versus-help AUCs of 0.603, 0.757 and 0.711 for step supervision. The matched relevance targets yield 0.623, 0.767 and 0.733. The History values contain three harmful actions. Presence supervision over the already available relevance and overlap features leaves the key discrimination problem unresolved. Fitting takes 1.83 CPU seconds and predicting the 598 cases takes 0.61 CPU seconds, with zero new neural inputs. The source-label audit takes 1.23 CPU seconds before saving the archive.

## Natural multi-evidence source assignment on MuSiQue

The development file is too small after source-overlap checks. Use the pinned public MuSiQue-Ans v1.0 train file for this separate evaluation. Apply the fixed source-disjoint filter before obtaining predictions, with 51 three-hop and 43 four-hop topics. The 188 root-support paragraphs are distinct and do not coincide with the annotated supporting paragraphs of the 336 earlier scored MuSiQue queries. The model receives the two original root requests and authentic original text, with no released answers or support indices. Both methods use Qwen2.5-1.5B-Instruct and the same four option-rotated inputs per passage. They differ in predicting support for one request at a time or making a single four-way judgment about both requests. The comparison receives the known root decomposition, a privilege of this external diagnosis. [MuSiQue paper](https://aclanthology.org/2022.tacl-1.31/) · [Population and decision protocol published before external grading](https://github.com/WisdomJonothan/20261108/blob/82ae4b95bcb10c5163fd89ffe2a17b46657602b7/docs/REQUIREMENT_IDENTITY_PROTOCOL_20261129.md) · [External scores and ranks](../results/analysis/musique_requirement_identity_20261129.json.gz)

On the two author-marked source paragraphs, the strict score requires each root independently to prefer the correct source. A separate forced-assignment score chooses the one-to-one pairing with the larger sum of its two source scores. This score gives the selector the guarantee that the two gold sources occupy different roles. Row values average the three-hop and four-hop groups equally.

| Evidence classifier | Both sources chosen correctly | Correct forced assignment | Individual root accuracy |
| --- | ---: | ---: | ---: |
| Independent support judgments | 29.21% | 91.79% | 63.62% |
| Joint role judgments | **59.83%** | 86.16% | 79.42% |
| Lexical BM25 by role | **96.08%** | **100.00%** | **98.04%** |

The joint output improves the strict metric by **30.62 percentage points** [19.54, 42.07]. In raw counts, the two methods choose the correct source for both requests on 27 and 56 of 94 topics. The two requests prefer the same source or contain a tie on 66 and 37 topics respectively. Each method reverses both sources on one topic. For the independent scores, the large gain under forced assignment indicates a strong relative signal obscured by the preference for one passage overall. The joint output reduces that conflict but does not beat independent scores under the forced assignment guarantee.

An exploratory lexical information audit recomputes BM25 using only the same 118-word excerpts and titles shown to both models, and replicates the **96.08%** strict and **100%** forced scores. It gets 90.63% strict with excerpt body alone and 46.79% with title alone. Success on these available-decomposition questions is often recoverable from surface cues in the actual paragraph. This provides a strong low-cost comparator for any claim about identifying the specific request a document answers. [Lexical controls and restricted action ceiling](../results/analysis/musique_role_lexical_audit_20261129.json.gz)

## Ranking the 20 author-provided MuSiQue candidates

Begin with BM25 on the two root requests and all 20 original paragraphs. Preserve the first document and permit one exchange from ranks three or four into rank two. A separate condition protects the modal support identities in the top two. No gold-seeded diagnostic document outside the first four affects any method's rankings.

| Fixed ranking arm | Role-targeted nDCG@10 | Both roots at rank two | Exchanges | Root sources added / lost |
| --- | ---: | ---: | ---: | ---: |
| **BM25 starting order** | **0.76984** | **31.71%** | 0 | 0 / 0 |
| Independent support | 0.76465 | 31.17% | 52 | 18 / 21 |
| Independent with identity guard | 0.76465 | 31.17% | 51 | 17 / 20 |
| Joint support | 0.75870 | 24.56% | 62 | 18 / 27 |
| Joint with identity guard | 0.75870 | 25.72% | 60 | 17 / 26 |
| Exact oracle on the same swap space | 0.79686 | 46.17% | — | — |

The primary ranking contrast, joint with protection versus independent without protection, is **−0.00595** [−0.01593, +0.00391]. The change against BM25 is −0.01114 [−0.02371, +0.00134]. The rank gate fails. Both author-marked root sources are in the first four on 57 of 94 topics and the oracle improves the initial rank by up to +0.02701 on this action space. The observed failure concerns source scoring and editing, with positive room under the same action budget. It repeats a separation seen in earlier work here. Higher accuracy in a controlled pair comparison can coexist with worse retrieval on the candidates that a system actually encounters. [Official system evidence](NATURAL_EVIDENCE_AND_EXCHANGE_20261129.md#registered-check-on-all-519-official-dev-queries)

## Inference cost and replication details

All new neural scores use the local RTX 4060 Laptop GPU and frozen Qwen model. A model input is a complete scored prompt. Two GPU batches cover the four ranking candidates. Token counts use the attention mask including special tokens, and timing covers active tokenization and synchronized inference. The guarding rules reuse the corresponding probabilities and require no additional forward. External API charges are zero. GPU-hours per thousand give the same illustrative dollar costs at USD 1 per GPU-hour. BM25 ranking and the pre-existing RETECO system have separate costs.

| MuSiQue model stage | Inputs / forwards per question | Input tokens | Seconds | Peak MiB | Questions/s | GPU hours per 1,000 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Independent ranking prompts | 16 / 2 | 3,647 | 0.580 | 3,142 | 1.72 | 0.16104 |
| Joint ranking prompts | 16 / 2 | 4,111 | 0.629 | 3,157 | 1.59 | 0.17467 |
| Independent including diagnostic extras | 17.79 / 2.39 | 4,103 | 0.662 | 3,199 | 1.51 | 0.18386 |
| Joint including diagnostic extras | 17.79 / 2.39 | 4,619 | 0.717 | 3,213 | 1.40 | 0.19910 |

The same number of label rotations yields about 12.7% more input tokens for the joint ranking prompts. The two gold-source comparison adds 42 passage reads across all 94 topics. Preparation takes 5.60 s and checkpoint load takes 25.99 s. The profiler records incremental open-loop cost for the compared stage, with exact per-query records in the archive.

The native ranks are from the three fifth-ranker prepared inputs with a concatenated rank digest of `710ca2d39e5600c934e21d46638b38bc4b8c958a7e3eca8593971419eadcc5a1`. Use the pinned MuSiQue train file for new evidence and the earlier author-format dev file for prior source exclusion. The new training-file SHA-256 is `83a75b1e11e4e9bb8f8308e72ac40ca617ae4431b3a0d955b61cab259248490a`. Rebuild the earlier cache as documented. [Pinned MuSiQue train](https://huggingface.co/datasets/dgslibisey/MuSiQue/resolve/c8f4f8c9465fb69d31a8eae894c3fd509c4ca321/musique_ans_v1.0_train.jsonl) · [Native features](EVIDENCE_PREVIEW_ROUTING_20261129.md#reproduce) · [Previous external preparation](BALANCED_EVIDENCE_TRANSFER_20261129.md)

```text
python scripts/audit_requirement_retention.py --inputs inputs-450.json.gz inputs-242.json.gz inputs-191.json.gz --data data/track1_tempo --predictions results/analysis/factorized_head_outcomes_20261129.json.gz --output retention.json.gz
python scripts/replay_step_supervised_veto.py --prepared native-preview.json.gz --data data/track1_tempo --old-panels results/analysis/factorized_head_outcomes_20261129.json.gz --history results/analysis/reteco_history_exchange_20261129.json.gz --output veto.json.gz
python scripts/eval_joint_requirement_support.py prepare --source musique-train.jsonl --prior-source musique-dev.jsonl --previous results/analysis/balanced_evidence_musique_20261129.json.gz results/analysis/reference_depth_musique_20261129.json.gz results/analysis/frozen_external_stack_20261129.json.gz results/analysis/preview_routing_musique_bm25_20261129.json.gz results/analysis/pair_external_transfer_20261129.json.gz --labels roots-truth.json.gz --output roots-inputs.json.gz
python scripts/eval_joint_requirement_support.py score --prepared roots-inputs.json.gz --model models/qwen --output roots-ranks.json.gz
python scripts/eval_joint_requirement_support.py evaluate --scores roots-ranks.json.gz --labels roots-truth.json.gz --output roots-eval.json.gz
python scripts/eval_joint_requirement_support.py lexical-audit --source musique-train.jsonl --prepared roots-inputs.json.gz --scores roots-eval.json.gz --output roots-lexical.json.gz
```

Independent recomputation with the competition starter kit verifies 4,415 possible native swaps, the source step-identity changes and 2,990 native veto scores. A separate replay verifies the 188 original-root references in the independent corpus and 470 external scores. The competition checkpoint remains the 0.40674 validated dev system and the present study uses no new official dev or hidden test judgments.
