# Keep the entrant fixed and vary which old result leaves

The rank-eight trials fix an entrant's position and replace the previous occupant. A direct promotion preserves the relative order of the other documents and drops the last result. Both put the same entrant at rank eight, but one may discard evidence the other keeps. Add a third edit that moves the old eighth document to tenth, keeps the ninth document at ninth, and drops the old tenth. This edit and the ordinary insertion preserve the same document set. Their difference isolates the ranking cost of shifting the retained results. [Fixed rank-eight judgments](RETAINED_EVIDENCE_PAIR_20261211.md) · [Previous direct promotion](DIRECT_PROMOTION_20261211.md)

## Frozen comparison

- Use the same 351 RETECO TRAIN reserve queries and four frozen mean-rank offers. The primary action uses the entrant chosen by the existing direct-relevance 4B arm. A second native replay uses the already frozen contribution arm's entrant. Each replay keeps the original abstentions. Keep both reserves and the equal-domain pooled population. Neither the official dev nor the test split participates.
- Run the same edits at rank eight on the 192 MuSiQue and 42 temporal MultiHop-RAG queries. Use the first frozen mean-rank offer and admit it if its summed ranks across the two existing score streams are strictly better than those of the old eighth document. This external admission rule uses each corpus's existing untuned and tuned fusion lists. External outputs retain their own evaluation units and labels.
- Compare direct replacement, insertion with a shift, and moving the rank-eight incumbent to the boundary. Evaluate a fourth rule that defaults to replacement. It can change the displacement only if both frozen score streams prefer the alternate output. For each stream use the difference in discounted reciprocal source rank over the edited positions. When both alternatives qualify, choose the one with the largest minimum predicted improvement across streams. Break ties in favor of ordinary insertion. The entrant and its position stay fixed in all four arms.
- Freeze all four output lists and their sources before joining labels. Check that insertion and moving the incumbent retain the same document IDs and therefore the same top-ten coverage. Measure nDCG@10, gained and lost steps or support documents, and which actions trade a new support item for an old one. Compare against leaving the list unchanged and report a label-informed route-only bound while holding admissions fixed. Separately enumerate the three edits for all four offers and report their label-informed ceilings at ranks three and eight, with an unchanged option. This latter analysis quantifies gains available if nomination improves. A support-preserving bound may admit new evidence but must keep every original step or support ID.
- Evaluate confidence intervals with the established shared-support grouping and RETECO topic-family links. Advance the adaptive rule only if it improves over every fixed route on both native reserves and has a positive pooled interval against direct replacement. External comparisons are exploratory on existing cohorts. Report additional model calls, prompt tokens and GPU cost alongside measured CPU replay costs.

## Same-entrant results

| Population and entrant decision | Admitted | Unchanged nDCG@10 | Replace eighth | Insert at eighth | Move eighth to tenth | Adaptive | Best route with labels |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RETECO TRAIN 109, direct 4B | 35 | .29703 | .29458 | .29142 | .29131 | .29453 | .29813 |
| RETECO TRAIN 242, direct 4B | 72 | .27935 | .28077 | .28235 | .28232 | .28077 | .28294 |
| RETECO TRAIN pooled 351, direct 4B | 107 | .27339 | .27401 | .27518 | .27510 | .27400 | .27674 |
| RETECO TRAIN pooled 351, contribution 4B | 41 | .27339 | .27579 | .27630 | .27629 | .27573 | .27641 |
| MultiHop-RAG temporal 42, mean ranks | 1 | .75513 | .75513 | .75513 | .75513 | .75513 | .75513 |
| MuSiQue 192, mean ranks | 14 | .68863 | .68940 | .68937 | .68940 | .68940 | .68940 |

With the contribution judge's 41 native admissions, all three fixed edits gain **three annotated steps**. Direct replacement drops **three**, while both edits retaining the eighth document drop **zero**. The same two edits with the direct judge's 107 admissions drop **four** steps versus **two** for replacement. Thus the evidence cost of retaining rank eight depends on which entrant policy acts. The same direct admissions produce **11** nDCG losses with insertion and **8** when the eighth document moves to the boundary, with identical step effects. For these two rankings, the only positional difference is an exchange of the original eighth and ninth documents at positions nine and ten. Its exact nDCG effect depends on those two old judgments and the adjacent discount difference. The replay verifies this identity for every changed list.

For the primary direct judge, the adaptive rule changes the displacement on **22 of 107** admissions. Its pooled contrast against replacing eighth is **−.000006** [−.000102, +.000083] and it falls short of the frozen advancement rule. The pooled insertion advantage over replacement is **+.00117** [−.00251, +.00668], with opposite point estimates across the reserves. The external mean-rank rule permits only 15 admissions across two datasets, with one measured positive nDCG change on MuSiQue. [Frozen ranks and provenance](../results/analysis/displaced_evidence_predictions_20261211.json.gz) · [Per-query effects and intervals](../results/analysis/displaced_evidence_results_20261211.json.gz)

## What better nomination can reach

| Four frozen offers and optional abstention | Best rank-three edit gain | Best rank-eight edit gain |
| --- | ---: | ---: |
| RETECO TRAIN reserve 109 | +.02548 | +.01624 |
| RETECO TRAIN reserve 242 | +.01832 | +.01239 |
| RETECO TRAIN pooled 351 | +.01906 | +.01287 |
| MultiHop-RAG temporal 42 | +.02965 | +.01870 |
| MuSiQue 192 | +.02795 | +.01785 |

Holding the 4B direct entrant fixed, perfect route choice adds **.00273** over replacement on RETECO. When choice from all four offers is available, the rank-eight bound rises to **+.01287** over unchanged. Within that bound, perfect route choice improves over fixed insertion by only **.00004**. This shifts the practical emphasis to judging which candidate should enter. Requiring preservation of every labeled step leaves the best native ceiling unchanged at both destinations on the 328 annotated questions. In independent temporal news, preserving support lowers the fixed rank-three insertion bound on two queries, while direct replacement preserves the entire **+.02965** ceiling. For native and external data, these are bounds within their own four offers and relevance labels.

An independent reconstruction checks all **4,329** rankings and **9,360** bound values, including their step gains and losses. The replay adds zero model calls, prompt tokens, GPU time and paid API charges. Freezing rankings takes **0.71 CPU seconds** after imports. Scoring, including shared-support resampling, takes **3.67 CPU seconds** before writing the final artifact. The native entrant judgments reuse the previously timed 4B runs. [Measured entrant-judgment cost](RETAINED_EVIDENCE_PAIR_20261211.md#pinned-4b-results)

## Reproduction

```bash
python scripts/audit_displaced_evidence.py freeze --archive-dir results/analysis \
    --output "$work/displaced-evidence-predictions.json.gz"
python scripts/audit_displaced_evidence.py score --archive-dir results/analysis \
    --data-root "$data" --predictions "$work/displaced-evidence-predictions.json.gz" \
    --output "$work/displaced-evidence-results.json.gz"
```
