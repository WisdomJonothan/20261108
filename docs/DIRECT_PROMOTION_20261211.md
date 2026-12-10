# Choosing a final position for one document

In the earlier study, most judged positives that consensus could promote entered at rank nine or ten. Here a policy can choose a position in the final ranking directly. It promotes at most one document from the original 14 graded candidates and preserves all other documents' relative order. An outsider displaces the document that ends up eleventh. [Upstream promotion and its reachable ranks](CONSENSUS_PROMOTION_20261211.md)

## Protocol frozen before scoring

- Reuse the 506 RETECO TRAIN questions and the same 13 leave-one-domain-out logistic fits. Evaluate a separate 186-question archival population with the four archived voting lists, original verification flags and fixed head rule. Verify disjoint query IDs. The calibration for each target domain uses no questions, judgments or examples from that domain on either panel. The 186 have appeared in prior research and informed the upstream reference system. Their labels remain outside the new calibration and policy selection.
- Compare three action sets: the preceding two-vote promotion; a direct move limited to the same document and destination attainable under the two-vote promotion; and a direct move to any earlier final position. All three see the same signals and candidates. The restricted direct arm copies the promoted document and its resulting destination only. It preserves the other documents' original relative order. Changes in this arm isolate reordering of other documents, and the unrestricted arm additionally changes destination access. Keep a rank-one-protected direct arm as a diagnostic, with legal destinations rank two through ten.
- For each action set, apply the preceding study's two fixed objectives with identical held-out document probabilities. The pair objective considers the proposed document and the original occupant of its target position. The full-list objective values every discounted position that changes. Both abstain if the best predicted gain is nonpositive. The unrestricted direct full-list arm is the only candidate for advancement. A restricted arm cannot be selected based on its result.
- Report domain-macro nDCG@10, separate contribution from positive admissions, departures and shifts of retained positives, and separate results for each training panel. Use paired intervals clustered by shared positive and query family within domain. Begin the scoring step after freezing and fingerprinting all explicit rankings. The direct full-list rule advances only with a positive change over the current ranking on each of the three 506-question panels, positive direct-minus-matched-full change on the 506 and 186, and a positive cluster interval lower bound against the current rank on the 186. Official dev is outside this experiment.
- Record incremental model calls, input tokens, runtime, and memory. The 14 evidence grades and existing model outputs are reused in every arm.

## Results

| One-promotion policy | 506 previously studied TRAIN topics | Disjoint 186 TRAIN topics |
| --- | ---: | ---: |
| Current final rank | .28712 | .33821 |
| Edit both evidence votes, full-list value | .29242 | .33735 |
| Edit output directly, matched destinations, pair value | .28708 | .33637 |
| Edit output directly, matched destinations, full-list value | **.30216** | .33557 |
| Edit output directly, unrestricted destinations, pair value | .28698 | .33132 |
| Edit output directly, unrestricted destinations, full-list value | .28660 | .33665 |
| Edit output directly, protect rank one, full-list value | .28834 | .33313 |

On the 506 questions, preserving the other documents' relative order at the same reachable destinations improves full-list promotion by **+.00974** over editing the two votes, with a shared-positive and topic-family interval **[+.00258, +.01434]**. The effect is **−.00178** [−.00482, +.00069] on the disjoint 186. Unrestricted destinations lower the 506 score by **.01556** [−.02332, −.00771] relative to the matched destinations. Against the current ranking, the unrestricted policy is **−.00052** on the 506 and **−.00157** on the 186. It fails the registered advancement criterion. [Frozen rankings](../results/analysis/direct_promotion_predictions_20261211.json.gz) · [Per-panel and per-question results](../results/analysis/direct_promotion_results_20261211.json.gz)

Opening the full range changes which documents the policy chooses as well as where it puts them. In an exploratory accounting of the fixed outputs, the unrestricted policy chooses rank one **180** times on the 506 questions, compared with **17** for the matched policy. Changes to the selected document account for **−.01226** of the 506 difference. The same document with a changed destination accounts for **−.00284**. On the 186, those two contributions are **+.00464** and **−.00356**. Thus the negative contribution from moving the same document to a different position occurs in both populations. The document-choice contribution varies by population. This analysis partitions observed differences and does not randomize the chosen document or destination. [Action counts and additive accounting](../results/analysis/direct_promotion_results_20261211.json.gz)

The unrestricted policy admits more discounted relevant evidence than it loses to departures on both populations. Its reordering of retained positives offsets that gain. The most important separable checks in a future promotion policy are whether it can select the right document and whether its evidence supports the destination under the rest of the ranked list.

Prediction for the eight edited arms takes **4.62 CPU seconds** across 692 questions, or **6.68 ms per question** and **about 150 questions per CPU-second**. The 13 fits take **0.65 seconds** in total. Peak process working set is **537 MiB**. There are zero additional model calls, prompt tokens, GPU hours or paid API charges. These timings reuse the existing grades.

## Reproduction

```bash
python scripts/audit_direct_promotion.py --step predict --archive-dir results/analysis \
    --data-root "$data" --prior results/analysis/consensus_promotion_predictions_20261211.json.gz \
    --predictions "$work/direct-promotion-predictions.json.gz"
python scripts/audit_direct_promotion.py --step evaluate --archive-dir results/analysis \
    --data-root "$data" --prior results/analysis/consensus_promotion_predictions_20261211.json.gz \
    --predictions "$work/direct-promotion-predictions.json.gz" --output "$work/direct-promotion-results.json.gz"
```

An independent binary nDCG calculation reproduced all 6,228 scores and the additions, departures and retained-position accounting for the unrestricted full-list rule.
