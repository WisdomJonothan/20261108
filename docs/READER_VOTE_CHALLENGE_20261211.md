# Test a protected tenth-slot challenge from a reader-specific vote

Two matched evidence readers can find distinct relevant documents, yet merging their votes can leave those documents outside the final ten. Identify which additional candidates would enter if a reader's vote were duplicated. Let either reader challenge the tenth result with these candidates only. Test if the direct grades can arbitrate the challenge without also adopting the duplicate vote's changes elsewhere in the ranking. This is an exploratory replay on the same 109 official TRAIN questions and sixty excerpts used for the matched comparison. [Matched readers and the vote-count trace](MATCHED_WIDE_READER_MODELS_20261211.md#where-the-8b-only-admissions-disappeared)

## Results on the 109 TRAIN questions

The baseline and all three policies use the same four source rankings and the same 149 offers on 89 questions. The 4B-exclusive path supplies 63 offers and six judged positives. The 8B-exclusive path supplies 86 offers and eight judged positives. The source ballots and all decisions were committed at `ead00e4` before joining the labels. [Frozen predictions](../results/analysis/reader_vote_challenge_predictions_20261211.json.gz) · [Per-query evaluation](../results/analysis/reader_vote_challenge_results_20261211.json.gz)

| Rule | Macro nDCG@10 | Helpful | Harmful | Tied edits | Abstentions |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mixed fusion | .29131 | — | — | — | — |
| Nominating reader's margin | .29205 | 6 | 1 | 69 | 33 |
| Mean of the two margins | .29314 | 5 | 1 | 60 | 43 |
| Smaller of the two margins | .29176 | 1 | 1 | 47 | 60 |

The primary unanimity rule changes nDCG by **+.00045** [−.00407, +.00574] with shared-support resampling. Its difference against the mean-margin control is **−.00139** [−.00287, −.00027]. Requiring both readers to prefer the challenger reduces helpful edits from six to one. The two policies each harm one question. The registered rule falls short of the advancement threshold. The mean-margin change is **+.00184** [−.00288, +.00723].

The qrel-selected upper bound is **.30056** if only rank ten can change and **.30126** if the edit can be at ranks eight to ten. These correspond to **+.00925** and **+.00996** over mixed fusion with this exact nomination set. Thus a larger gain requires more reachable relevant offers, a broader edit space, or better initial rankings. The separately restricted rank-ten oracle scores .29535 for 4B offers and .29652 for 8B offers. These values include abstention on every query.

Replay and scoring take 0.16 and 0.24 seconds respectively, including archive reads and paired intervals. There are zero additional model calls, prompt tokens, GPU seconds and paid API calls. An independent binary computation reproduces all 872 query-policy scores, including the oracle scores.

## Freeze

- Start from four RRF60 lists with one 4B and one 8B evidence ballot, plus the original upstream and pointwise ballots. The input order, scores, fusion and excerpt budget stay fixed. A candidate must be outside the mixed top ten, appear in exactly one position-aware evidence ballot, and enter the top ten when that ballot replaces the other. Keep 4B and 8B offers symmetric. Preserve ranks one through nine and allow one replacement of rank ten or abstention.
- For every offer and for the tenth incumbent, reuse the two direct ordinal grades standardized on their original fourteen shared documents. Form each reader's offer-minus-incumbent difference. Maximize the smaller difference and require it to be strictly positive, so the two readers both prefer the offer. Compare to maximizing the nominating reader's difference and to maximizing the mean difference. Each arm has the same one-slot budget and positive decision threshold. Resolve exact ties by the original candidate order. Freeze offers and decisions before reading TRAIN qrels for the replay.
- Score all 109 questions with equal weight across the four domains. Count relevant entries, relevant departures and unchanged judgments. Report exact oracle ceilings for the same nominations at rank ten and the best replacement of ranks eight, nine or ten, with at most one edit. Report the rank-ten ceilings for each originating reader. The ceilings use labels to pick actions and describe how much improvement this action set can express.
- Advance the unanimity rule only if it improves mixed fusion by at least .005, the paired shared-support interval has a positive lower bound, and it beats both threshold-matched controls. Any positive result needs a disjoint follow-up before using it for competition model selection. Additional inference, prompt tokens, GPU time and paid API cost are zero. Track CPU replay time.

```
python scripts/audit_reader_vote_challenge.py freeze --matched "$MATCHED" \
  --reference "$FOUR_B" --output "$WORK/challenge-predictions.json.gz"
python scripts/audit_reader_vote_challenge.py score --predictions "$WORK/challenge-predictions.json.gz" \
  --data-root "$DATA_ROOT" --output "$WORK/challenge-results.json.gz"
```
