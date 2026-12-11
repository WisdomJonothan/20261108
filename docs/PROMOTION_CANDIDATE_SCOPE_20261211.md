# Where does one-document promotion lose its headroom?

The best placement of a single approved nominee adds .00269 to the 506-query TRAIN ranking, whereas an ideal single promotion among all 14 graded documents reaches .45643 from .28712. Distinguish the effect of nomination and approval from the available evidence budget. Use the same output ranking and progressively widen the set from which one document may be chosen. [Approved-candidate placement](PROMOTION_LANDING_20261211.md) · [Prior direct promotion ceiling](CONSENSUS_PROMOTION_20261211.md)

## Frozen diagnostic

- Use the same 506 cross-fit and 186 disjoint RETECO TRAIN questions. The nested sets are the nominee if approved by the generic pinned 4B judge, the first-place nominee before approval, the original 14 graded documents, the graded set plus the first 100 archived mxbai documents, and the graded set plus the first 1,000. On the 109- and 242-question subpanels with preserved 60-document manifests, also report a separate same-question comparison of the graded set, wide shortlist, and wide shortlist plus dense top 100. Each wider set retains all candidates from its narrower comparator.
- For each set compare three prespecified action spaces. Allow one promotion to any earlier rank. Allow one admission of an outsider at rank two or below. Allow one admission of an outsider at rank eight or below. Preserve the order of the other documents and allow no change. Under binary judgments, a relevant candidate's gain is nondecreasing as it crosses more incumbents. The exact oracle can score one legal destination, the earliest one, for each possible positive. Measure which queries can improve, changes from the original list, and the incremental gain between nested candidate sets. Reproduce the known approved and 14-document ceilings.
- On the independent temporal MultiHop-RAG and MuSiQue cohorts, hold the same nomination and generic approval fixed, then compare against the entire 100-document pool shared by the tuned and zero-shot BGE fusions. These experiments use each dataset's own labels, denominator and official study strata. They do not use the native 14-document grader.
- Lock the source hashes, query IDs and ordered candidate-set digest before these calculations. The primary native diagnostic is the incremental ceiling from candidates outside the 14 graded documents when rank one stays protected. The counterpart on the external sets is the incremental ceiling from candidates outside the original nomination. Compute shared-evidence and topic-family intervals with the same paired resampling as the placement study. The native comparison holds official dev out. Every figure is a label-informed bound for the specified action space.

## Results

The table gives the **nDCG@10 gain over the current ranking** for one label-selected promotion. The first column of gains allows moving a retained document or adding an outsider. The other two require one outsider and retain the original first or first seven results, respectively.

| RETECO TRAIN cohort and available nominees | Any promotion | Admit at rank 2–10 | Admit at rank 8–10 |
| --- | ---: | ---: | ---: |
| 506, approved | .00269 | .00000 | .00000 |
| 506, nominated before approval | .00303 | .00000 | .00000 |
| 506, all graded | .16931 | .03093 | .01682 |
| 506, graded plus dense 100 | .31137 | .15167 | .08005 |
| 506, graded plus dense 1,000 | .39542 | .21801 | .11436 |
| 186, approved or nominated | .00000 | .00000 | .00000 |
| 186, all graded | .18377 | .04125 | .02130 |
| 186, graded plus dense 100 | .29419 | .14263 | .07457 |
| 186, graded plus dense 1,000 | .39484 | .22597 | .11712 |

Keeping rank one fixed and adding dense 100 to the proof set increases the one-admission ceiling by **+.12074** [+.10105, +.14180] on the 506 and **+.10138** [+.08072, +.12369] on the 186, with paired shared-evidence/topic-family intervals. The number of questions with a beneficial admission goes from **71 to 273** and **28 to 96**, respectively. In an exploratory count, the larger set supplies an eligible positive for **104/165** and **34/57** cases with zero nDCG in the current top ten. Both the prior approved ceiling and the .45643 graded-promotion ceiling on the 506 are reproduced. [Frozen inputs](../results/analysis/promotion_candidate_scope_lock_20261211.json) · [Per-query bounds and bootstrap intervals](../results/analysis/promotion_candidate_scope_results_20261211.json.gz)

On the 351 queries with a preserved 60-document shortlist, the protected admission ceiling rises by **+.10024** [+.07418, +.12935] when widening beyond the graded set to that shortlist. Adding the dense top 100 afterward brings another **+.03367** [+.01759, +.05389]. About three quarters of the total incremental ceiling in that nested comparison are therefore already inside the shortlist. The first test of a new evidence budget can reuse the archived pointwise scores on all 60 documents. Its measured effect must come from actual candidate decisions.

| Independent dataset | Current nDCG@10 | Approved protected gain | Nominated protected gain | Full pool protected gain | Full pool minus nominated |
| --- | ---: | ---: | ---: | ---: | ---: |
| MultiHop-RAG temporal subset, 42 | .75513 | .00000 | .00000 | .08353 | .08353 [.00000, .13526] |
| MuSiQue, 192 | .68863 | .00000 | .00154 | .09419 | .09265 [.06873, .11792] |

The approved edit selects a candidate already in the head in all beneficial approved cases. The full pool can admit a useful outsider on **14** temporal news questions and **61** MuSiQue questions. These are independent-dataset upper bounds using their original relevance judgments and fixed pools. They show how much opportunity the nomination can miss at fixed retrieval depth.

The study adds zero neural calls, prompt tokens, GPU time or API charges. Scoring the five views and paired resampling take about **3.38 CPU seconds** after source loading and verification. A separate exhaustive implementation checks **8,928** per-query bounds, including all graded and nominated sets and a fixed domain sample of deeper candidate sets.

## Reproduction

The dense TRAIN TREC inputs remain in the local experiment archive. The lock records each full file's SHA-256 and the joint ordered candidate digest.

```bash
python scripts/audit_promotion_candidate_scope.py freeze --archive-dir results/analysis \
    --train-runs "$reteco/runs" --output "$work/promotion-candidate-scope-lock.json"
python scripts/audit_promotion_candidate_scope.py score --archive-dir results/analysis \
    --train-runs "$reteco/runs" --data-root "$data" \
    --lock "$work/promotion-candidate-scope-lock.json" \
    --output "$work/promotion-candidate-scope-results.json.gz"
```
