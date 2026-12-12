# Grounded training pairs and temporal-class audit

Prepared **4,381 annotation rows covering 4,354 unique query–document pairs**, all verified positive in official train qrels. There are 27 extra annotation rows for existing pairs; 13 repeated pairs carry different annotation content. Keep these provenance records, but collapse repeated query–document pairs before any model fit so annotation multiplicity does not become an accidental training weight.

Of the annotation rows, 3,705 have at least one literally grounded time mention and 2,451 have at least one literally grounded event phrase. Private records retain the full question, normalized source document, exact span offsets, annotation type/confidence, organizer query anchors/events and the original estimated scope. **No new temporal relation, entailment or contradiction label is assigned.** Public manifests contain IDs, counts and hashes; the corpus text stays local. A deterministic 39-pair review sheet supplies three high-confidence, source-grounded examples per domain. Preparation is complete; the 39 examples have not all received semantic adjudication.

Initial reading exposes concrete differences that an undifferentiated date-overlap rule would erase:

- `bitcoin/124303_10`: the query refers to an exchange's bankruptcy event, while the document names operating years. Event identification supplies the connection between the query and calendar time.
- `bitcoin/120047_45`: query time concerns retention after a blockchain reorganization; document annotations also contain software version numbers. Version evidence and retention duration have different roles.
- `bitcoin/95978_92`: `0x00000000` and `0xFFFFFFFF` are literally grounded but are bit-field values, not calendar dates. High literal grounding therefore supports provenance, not annotation-type accuracy.
- `law/104884_831`: the question concerns a transfer deadline; the document says “Next Business Day.” This is a duration/business-calendar relation, not matching two absolute years.
- `law/110164_812`: publication year and author death date play distinct roles in copyright duration. Keeping event identity matters before applying an interval comparison.

These are qualitative training examples and motivation for correspondence auditing, not a newly scored method or automatically correct negative-generation rules. The task spans several temporal reasoning operations; a model should not learn that every number in a relevant document represents the query's required time.

The companion descriptive audit joins **existing** adapted-query dense/BGE/fusion ranks on the 242/191 historical training panels to the organizer's train taxonomy. For event localization, fusion exceeds dense by +0.05258 / +0.12950. For time-period contextualization, the changes are +0.11249 / −0.02104. Cross-period change queries likewise give +0.07793 / −0.01013. Each number is a within-class domain macro; the domain mix and sample size differ across panels. These results favor reporting the full breakdown rather than selecting a temporal-class gate from these reused questions. No classifier, fusion coefficient or checkpoint was fitted in this audit.

The practical next supervision question is whether distinguishing an event's role from its time expression improves ranking over a matched ordinary relevance objective. Before a fit, correspondence examples need validated relation targets; literal string matches and positive relevance alone do not supply those targets. Meanwhile, the independent full-window 4B teacher experiment is measuring whether a stronger semantic scoring signal already exists without new training.

Reproduce preparation with `python scripts/prepare_grounded_time_pairs.py`; it preserves an existing private packet rather than overwriting it. Reproduce descriptive profiles with `python scripts/profile_native_temporal_classes.py`. All inputs here are official **train**, separate from official dev/test and the completed independent benchmark confirmation.

## Source review across all thirteen domains

Review the first example of each domain in the previously fixed 39-row sample. Record the smallest available span supporting the role and the original query scope. This is a single Codex review of source text, with a small purposive sample and no inter-reviewer estimate. All **13** query–document pairs remain official TRAIN positives. The public record retains identifiers, hashes, offsets, scope notes, and role codes. The source documents remain local. A separate check verifies **14** exact spans against the source packet and confirms official qrels. [Source review and scope notes](../results/analysis/grounded_role_review_13_20261213.json)

| Reviewed role | Count |
| --- | ---: |
| Evidence explicitly supports a requested query component | 6 |
| Historical example with narrower scope than the question | 2 |
| Relevant method or advice with the requested timing unresolved | 2 |
| Date of a requested reference event | 1 |
| Related timing quantity | 1 |
| Numeric identifier | 1 |

For example, Hydra's development report dates a status statement, the diving-bell text dates a written account, and the statement about the next business day concerns funds availability. The scope is part of the evidence label. The Air China passage's 261/2004 is a regulation identifier. These examples give separate training targets for evidence role and overall retrieval relevance.

The pilot writes one explicitly supported claim and one nearby unsupported claim for each reviewed excerpt. Both claims use the same source text. Some swap dates across events, while others exchange the relevant quantity or turn a historical example into a general rule. This is an authored claim-support diagnostic rather than another score for the original RETECO queries. Lock the excerpts and claims before inference. Compare the publisher's topical instruction with a prompt that explicitly asks for evidence of the claimed event and its time relation. Run a factual-support prompt without temporal wording on the same pairs as a third control. [Claim contrast lock](../results/analysis/grounded_role_claims_lock_20261213.json.gz) · [Generic support control](../results/analysis/grounded_role_generic_lock_20261213.json.gz)

| Qwen3-Reranker-0.6B instruction | Supported claim scores higher | Supported claims above the yes/no boundary | Unsupported claims above the same boundary |
| --- | ---: | ---: | ---: |
| Topic relevance | 12/13 | 13/13 | 12/13 |
| Event and time support | 11/13 | 13/13 | 12/13 |
| Generic factual support | 10/13 | 13/13 | 12/13 |

The natural yes/no boundary here is equal logits for yes and no. Good pair preference coexists with high approval scores for both claims. The role-specific prompt changes some margins and does not improve pair accuracy in this pilot. The Monero prompt with the wrong receipt time scores higher under all three instructions. The same-source contrast provides a controlled test of whether a model favors the correct event–time relation. Collecting a larger, independently reviewed claim sample is the next step before fitting a support gate. [Measured topical and temporal judgments](../results/analysis/grounded_role_claims_results_20261213.json.gz) · [Generic factual control](../results/analysis/grounded_role_generic_results_20261213.json.gz)

The three arms use **78** binary decisions and **22,029** prompt tokens on the RTX 4060 Laptop, with **5.87 seconds** for tokenization and synchronized scoring. They average **6** inputs, **1,695** tokens, and **.451 seconds** per source example, at **2.21 examples per scoring second**. The measured scoring workload is **.125 GPU-hours per 1,000 examples** with **1.21 GiB** peak allocated and **1.30 GiB** peak reserved memory. The two separate processes together take **89.19 wall seconds** including fresh loads and model hashing. Paid API calls are zero.

```bash
python scripts/verify_grounded_role_review.py --source "$PRIVATE_REVIEW" --data "$RETECO_DATA" \
  --labels results/analysis/grounded_role_review_13_20261213.json
python scripts/eval_grounded_role_claims.py run --source "$PRIVATE_REVIEW" \
  --review results/analysis/grounded_role_review_13_20261213.json \
  --frozen results/analysis/grounded_role_claims_lock_20261213.json.gz \
  --model "$QWEN3_RERANKER_06B" --output "$WORK/claim-scores.json.gz"
```

Substitute the generic support lock and a fresh destination to repeat that control.

The remaining **26** sources have now been reviewed and yield **43** verified evidence spans. The next comparison froze the three yes/no boundaries on the original thirteen, then measured the additional native source pairs and natural MuSiQue evidence roles. The original document-level qrels remain the official relevance labels. [Follow-up, independent transfer and costs](GROUNDED_ROLE_THRESHOLD_TRANSFER_20261213.md)
