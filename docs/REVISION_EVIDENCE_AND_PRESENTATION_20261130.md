# Real revisions, evidence attention and source presentation

The earlier role-assignment experiment found that surface lexical clues alone solved much of a multi-evidence source choice. This study uses human-annotated cases where two passages come from the same Wikipedia article and have almost the same wording. A second experiment keeps the evidence criterion fixed and changes whether passage support is judged jointly or separately. The RETECO side checks how often an analogous intervention can act on the competition system's archived candidates. [Prior requirement identity study](REQUIREMENT_IDENTITY_AND_RANKING_20261129.md) · [Native evaluation](https://datascienceuibk.github.io/RETECO/evaluation.html)

## Real edits and a matched placebo on VitaminC

Use 120 held-out test articles and the authors' 240 distinct time-bearing claims with all 480 original claim-passage verdicts. Each case has a complete two-by-two crossing. Each claim has a unique supporting version, and the correct version switches for the other claim. All displayed wording is from author records marked `real`. The sampling metadata and exact input digest were fixed before scoring. The protocol was published before external grading. No release metadata or candidate labels are sent to the scorer. This is a fixed-candidate source-choice study on the independent corpus. [VitaminC paper](https://aclanthology.org/2021.naacl-main.52/) · [Data release](https://huggingface.co/datasets/tals/vitaminc/tree/be6febb761b0b2807687e61e0b5282e459df2fa0) · [Protocol at 23d3e73](https://github.com/WisdomJonothan/20261108/blob/23d3e737805658b68a2de9e326413d0937fefea6/docs/REVISION_EVIDENCE_PROTOCOL_20261129.md)

All model arms present both complete original excerpts. The real intervention brackets the smallest interval of aligned words covering the differences. The placebo brackets equally many words from a nearby unchanged alignment. Each arm scores both passage placements and both answer-number mappings. The method averages four logit margins in the original source order. Strict paired accuracy requires both original claims to choose their correct sources, with ties counting as failure. Claim accuracy gives half credit to ties. The forced one-to-one diagnostic compares the sum of both signed margins with zero and supplies the knowledge that the two claims have different supporting sources.

| Evidence scoring condition | Both claims right | Claim accuracy | Forced assignment | Correct on every layout |
| --- | ---: | ---: | ---: | ---: |
| **Unmarked paired choice** | **50.00%** | **71.04%** | **82.50%** | 2.08% |
| Exact edit focus | 46.67% | 67.50% | 80.00% | 1.67% |
| Unchanged-span placebo | 42.50% | 68.13% | 80.83% | 1.67% |
| BM25 | 34.17% | 59.38% | 36.67% | — |
| Exact calendar overlap | 20.83% | 54.58% | 22.50% | — |

Exact edit focus changes strict paired accuracy by **+4.17 percentage points** [−2.50, +10.83] against the same-width placebo and **−3.33 points** [−8.33, +1.67] against unmarked choice. The prespecified adoption gate fails. The two marked arms use the same number of original words in their brackets. Their token counts are measured separately because BPE boundaries can differ. [Exact outcomes, alignment geometry and margins](../results/analysis/vitaminc_real_revision_20261129.json.gz)

In the 39 cases with the same normalized calendar set in both versions, unmarked and edit-focused scoring both get 21 pairs right, and BM25 gets 16. The calendar comparator ties on all their claims. On 70 cases where the calendar comparator ties on both claims, unmarked choice gets 32 pairs right, edit focus 30 and BM25 17. In the 15 exact date-only claim changes, unmarked choice and calendar overlap each get 13 pairs right, and edit focus gets 12. These separately show that simple date cues can decide some cases and that semantic scoring helps when those cues are held equal. The stronger source-local focus itself did not improve the aggregate.

### Presentation sensitivity

For the unmarked arm define the four aligned margins in the fixed sequence of passage order and number mapping. The average is the balanced source preference. The two orthogonal contrasts measure the change in preference when the favored position or the answer token changes. On the 240 claims, the median magnitudes of those contrasts are **0.891** and **0.719** logits respectively, versus **0.219** for the balanced preference. On 220 claims the position contrast is larger than the latter, and on 206 the number contrast is larger. Factorial balancing yields meaningful averaged comparisons while exposing the risk of relying on one presentation.

## Fresh-page check of separate support judgments

Take 80 eligible cases from the development release after excluding every page in the test release. The follow-up protocol was fixed before inference on these different pages of the same corpus. No checkpoint updates, thresholds or document labels enter the new model calls. The `paired` arm reuses the unmarked comparison. The two focal arms use the same support question, ask about each passage in turn and rotate the two answer labels for it. They differ only in whether the alternate passage is visible beneath the focal passage. The isolated arm ranks by the difference in separately scored support. [Fresh cohort protocol](REVISION_PRESENTATION_PROTOCOL_20261130.md) · [Frozen predictions and claim costs](../results/analysis/vitaminc_revision_presentation_20261130.json.gz)

| Presentation | Both claims right | Claim accuracy | Forced assignment | Correct on every tested layout |
| --- | ---: | ---: | ---: | ---: |
| Compare both passages directly | 60.00% | 77.19% | 80.00% | 0.63% |
| Judge one passage with the other visible | 21.25% | 46.25% | 36.25% | 5.00% |
| **Judge each passage separately** | **60.00%** | **77.50%** | **82.50%** | **10.63%** |

The isolated-minus-context contrast is **+38.75 percentage points** [26.22, 52.50] in strict paired accuracy. The unmarked reference and isolation both get 48 of 80 pairs right. Their paired accuracy difference is 0.00 points [−10.00, +10.00], so the registered advancement gate does not pass. Stable, correct decisions across the tested layouts improve by **+10.00 points** [3.75, 16.88] for isolated verification against paired choice. The four layouts consist of two doc orders and two answer mappings in the paired arm, and four combinations of the two independently aligned support grades in the focal arms. If the same number mapping is required for both focal readings, the isolate is correct across both mappings on 70.00% of claims and the focal-context arm on 32.50%.

On the 45 cases where the calendar comparator ties for both claims, the isolated and focal-context scores are **62.22%** and **15.56%**, with a difference of +46.67 points [31.11, 62.22]. In the 27 cases with the same date sets, the corresponding scores are 59.26% and 18.52%. The paired reference scores 66.67% on the same-date set. A concrete example is the article on *Miracle at St. Anna*. Its two source versions differ in whether part of the story takes place in winter 1983 or winter 1984, with the release date and the World War II setting held constant. The isolated arm chooses both corresponding versions, while the focal-context arm reverses both. Adding another near-identical source can interfere with explicit attribution to the passage being judged. The conclusion concerns this fixed frozen model and focal prompt with the two versions present.

## RETECO applicability and an expanded candidate check

Take the same 883 original training-side rankings and the allowed swaps between rank one and ranks two through four. Use the first contiguous archived piece up to 166 words. Require 0.82 word alignment, a local changed block and the matched unchanged comparison as above. Eligibility looks only at the original text, with the temporal-scope parser used separately. A labeled oracle then chooses only among eligible swaps when computing nDCG. [Native action trace](../results/analysis/reteco_revision_applicability_20261129.json.gz)

| Allowed class | Eligible questions | Eligible actions | Questions with an improving swap | Oracle domain-macro nDCG@10 |
| --- | ---: | ---: | ---: | ---: |
| Existing order | — | — | — | 0.30827 |
| Any of the three permitted head swaps | 883 | 2,649 | 266 | 0.38344 |
| Aligned local edit | 31 | 33 | **0** | 0.30827 |
| Local edit on a date-bearing question | 16 | 17 | 0 | 0.30827 |
| Local edit on a parsed scoped question | 1 | 1 | 0 | 0.30827 |
| Parsed scope and different evidence date sets | 0 | 0 | 0 | 0.30827 |

The scope check identifies 390 queries with calendar words and 49 with a recognized numerical temporal interrogative. The fixed local-edit restriction leaves no useful first-position action in this population, compared with 266 on the full action set. The preregistered native inference threshold requires 25 scope-and-date-edit questions. These counts cover the archived excerpts and permitted pairs.

### Preserve the first nine and look for evidence outside the current ten

As a separate inventory, take the union of the archived candidate sources, with all original documents outside the current top ten. Use the existing 0.82 alignment threshold and fixed local-span rule against rank one and rank ten. Freeze eligible candidates before looking up train labels. Ask how much an ideal single admission at rank ten can improve the ranking, keeping positions one through nine fixed. The broad oracle allows any archived outsider. For positive-gain ties use the original archived order. Compare step coverage for the old and new top ten using the released training annotations. The public summary contains aggregate counts and scores. The union replay commands regenerate the complete local trace. [Archived-union admission summary](../results/analysis/reteco_revision_union_summary_20261129.json)

| Outside candidate scope | Eligible queries | Candidates | Queries with improving admission | Oracle domain-macro nDCG@10 |
| --- | ---: | ---: | ---: | ---: |
| Any archived outsider | 675 | 1,929 | **77** | **0.31939** |
| Aligned to rank one | 1 | 1 | 0 | 0.30827 |
| Aligned to rank ten | 14 | 15 | 0 | 0.30827 |
| Aligned to either | 15 | 16 | 0 | 0.30827 |

Under the unrestricted union, a single fixed-position admission has an optimistic **+0.01112** gain. Of the 74 improving topics with step annotations, 42 admit a document that adds a previously unseen step to the existing top ten. These numbers support a search for new evidence from other documents while protecting the strong head. Both exact alignment screens have zero upside in this archived population. The expanded experiment uses no new neural inputs. Its membership manifest SHA-256 is `562194e762abe97dcc982da22fc5f6d621d1ed3bc374a2e66764e652f76655c8`.

## Costs and reproducibility

Both VitaminC panels use local Qwen2.5-1.5B-Instruct on a laptop RTX 4060. A claim uses four input sequences in one batched forward. Times cover within-question prompt rendering, tokenization and synchronized GPU inference. Peak memory is allocated PyTorch memory. Costs are incremental, with zero API charges. The GPU-hour column gives the illustrative dollar cost per thousand at USD 1 per GPU-hour. [Model identification and hash](PAIR_OUTCOMES_AND_INTERVAL_EVIDENCE_20261129.md#reproduction)

| VitaminC test arm | Inputs / GPU forwards | Tokens per claim | Seconds per claim | Peak MiB | Claims/s | GPU h/1,000 claims |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Unmarked paired | 4 / 1 | 810 | 0.184 | 3,050 | 5.44 | 0.05110 |
| Exact edit focus | 4 / 1 | 820 | 0.176 | 3,051 | 5.70 | 0.04876 |
| Unchanged-span placebo | 4 / 1 | 826 | 0.176 | 3,051 | 5.70 | 0.04877 |
| Fresh panel, unmarked paired | 4 / 1 | 787 | 0.191 | 3,129 | 5.25 | 0.05293 |
| Fresh panel, focal with other evidence | 4 / 1 | 839 | 0.178 | 3,135 | 5.62 | 0.04947 |
| Fresh panel, isolated focal | 4 / 1 | 639 | 0.160 | 3,044 | 6.25 | 0.04447 |

Isolation reduces input tokens by 18.9% and measured model-stage time by 16.0% against paired choice on the fresh panel. The rank-ten candidate-union inventory takes 1.97 CPU seconds after loading the inputs, plus 0.13 seconds for grading.

The development and test source digests and frozen cohort are in the protocol. The presentation preparation reverses the roles of the two input path flags, using the authors' test file solely for exclusion and the dev file as the fresh evaluation source. Rebuild the previous three fifth-ranker input archives with the original RETECO data. Rerun to fresh paths. The independent audit reconstructs all 800 author judgments from the original releases, checks exact marker widths and held source pages, and recomputes the native oracle gains with the competition starter kit. [Frozen native source inputs](FIFTH_RANKER_20261127.md)

```text
python scripts/eval_revision_evidence.py prepare --development dev.jsonl --test test.jsonl --truth revision-truth.json.gz --output revision-inputs.json.gz
python scripts/eval_revision_evidence.py score --prepared revision-inputs.json.gz --model models/qwen --output revision-ranks.json.gz
python scripts/eval_revision_evidence.py evaluate --scores revision-ranks.json.gz --truth revision-truth.json.gz --output revision-result.json.gz
python scripts/eval_revision_evidence.py prepare --development test.jsonl --test dev.jsonl --max-cases 80 --truth presentation-truth.json.gz --output presentation-inputs.json.gz
python scripts/eval_revision_presentation.py score --prepared presentation-inputs.json.gz --model models/qwen --output presentation-ranks.json.gz
python scripts/eval_revision_presentation.py evaluate --scores presentation-ranks.json.gz --truth presentation-truth.json.gz --output presentation-result.json.gz
python scripts/audit_revision_applicability.py prepare --inputs inputs-450.json.gz inputs-242.json.gz inputs-191.json.gz --output native-revisions.json.gz
python scripts/audit_revision_applicability.py evaluate --prepared native-revisions.json.gz --data data/track1_tempo --output native-revision-grades.json.gz
python scripts/audit_revision_applicability.py union-prepare --inputs inputs-450.json.gz inputs-242.json.gz inputs-191.json.gz --output native-union.json.gz
python scripts/audit_revision_applicability.py union-evaluate --prepared native-union.json.gz --data data/track1_tempo --output native-union-grades.json.gz
```

The competition reference remains **0.40674** on official dev. The present experiments use the official training side for the native oracle check and two separate author-held source sets for the external comparisons.

## Archive scope clarification

The original union used the same-ten archive for all 191 reserve questions. Those questions are included in the reported macro and have zero outside opportunities in that cache. The 77 improvable topics and the 42 with an additional annotated step all come from the 450 and 242 panels. The later admission replay supplements the same 191 queries with previously frozen outside offers and reports that separate pool's results. [Reserve pool provenance](TAIL_PROOF_RESERVE_AMENDMENT_20261130.md) · [Admission replay](INDEPENDENT_EVIDENCE_TAIL_20261130.md)
