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
