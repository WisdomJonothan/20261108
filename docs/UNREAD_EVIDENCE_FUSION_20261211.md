# Distinguish unread documents from documents ranked below the cutoff

The evidence grader reads fourteen documents and passes on ten. The same absent entry in a ballot can mean either a document was read and ranked lower or the reader never saw it. Any document present in a truncated list beats both kinds of absent document in the standard pairwise fusion control. This experiment measures the effect of using the actual reading boundary in the same comparisons. Pairwise aggregation of partial rankings is established. The intervention here uses the known exposure of the subsequent evidence reader and measures its effect at the final top-ten boundary. [Rank aggregation survey](https://www.ijcai.org/proceedings/2024/915) · [Prior truncated RRF experiment](TRUNCATED_RRF_CUTOFF_20261211.md)

## Fixed protocol before scoring

- Reuse all 506 archived RETECO TRAIN questions in the original 155-, 109- and 242-question panels. Reconstruct the maintained four ballots and the final ranking. The two evidence ballots share the same 14 judged-by-model candidate IDs. The two upstream ballots are frozen. Every policy uses exactly the same union of visible document IDs and the same archived scores. The comparison does not change the competition configuration or use official dev/test judgments.
- Give a ballot one vote for the earlier document of a pair. For the ordinary control, a listed candidate beats an unlisted candidate and two unlisted candidates tie. In the treatment, an evidence ballot abstains if either member of the pair is outside its actual read set. A read document below the evidence ballot cutoff still loses to a listed document in that ballot. Leave both upstream ballots' pair comparisons unchanged. No score threshold, labels or tuning enter the mask.
- The primary test edits at most one position in the maintained final ranking. Compare every outsider in the fixed union with each document at positions 8–10. Select a challenger with the largest strictly positive vote margin, break ties in favor of the greatest incumbent rank number, then use the archived full RRF order to choose the candidate. Use the same rule with and without the exposure mask. The secondary global test orders the union by pairwise majority wins minus losses and breaks ties by the same sum of truncated input rank positions as the existing pairwise aggregation. Run the original verified head rule after the global aggregation. The original final rank is the zero-edit reference for both tests.
- Repeat the same mask contrast separately on 192 MuSiQue and 42 temporal MultiHop-RAG questions, using a simulated fourteen-document read budget on the archived full output. Use frozen dense and zero-shot BGE fusion as the two upstream votes. The restricted tuned BGE fusion sees the dense top ten and the highest four zero-shot fused results outside it. Its vote passes on the ten highest candidates in that fixed read set. Compare policies with the same three ballots. These are independent corpus diagnostics under constructed partial exposure. The native and independent study populations have previous project exposure.
- Write all predictions and fingerprints before joining any relevance judgments. Measure domain-macro native nDCG@10, independent nDCG under the existing dataset aggregations, paired shared-support intervals, and admissions, departures and retained-positive positions. Measure affected pairs and action counts, including how many actual admissions came from outside the reader's scope. Advance the primary protected edit only if it gains at least +.005 over the maintained ranking, has a positive lower paired bound over ordinary protected pairwise aggregation, and has a positive difference over that control on at least one independent dataset. Report all outcomes. The read budgets, rule and ranking cutoff are fixed. There is no new model inference.

## Results

| Dataset | Original RRF60 | One protected edit, ordinary | One protected edit, exposure mask | Global majority, ordinary | Global majority, exposure mask |
| --- | ---: | ---: | ---: | ---: | ---: |
| RETECO TRAIN, 506 | .28712 | .28633 | .28617 | .28734 | .28757 |
| MuSiQue, 192 | .68207 | .68207 | .68207 | .69666 | .69670 |
| MultiHop-RAG temporal, 42 | .73902 | .73902 | .73902 | .76223 | .76223 |

The protected native mask changes vote margins on 228 queries and raises the number of edits from 53 to 154. It admits 106 candidates outside the reader's scope, ten of them judged positive, and displaces twelve judged positives with those 106 decisions. The complete set of 154 edits admits 11 positives and displaces 15. It changes nDCG@10 by **−.00016** [−.00153, +.00131] relative to the ordinary edit and **−.00095** [−.00272, +.00074] relative to the maintained ranking. The advancement rule fails. With a fixed 14-read budget, the test lets unread documents contest admission. The independent evidence required for useful admission is the remaining bottleneck in this policy. [Frozen query rankings](../results/analysis/unread_evidence_fusion_predictions_20261211.json.gz) · [Attribution and paired intervals](../results/analysis/unread_evidence_fusion_results_20261211.json.gz)

The protected arms have identical per-query scores on both independent corpora. The exposure mask changes some pair margins for 19 MuSiQue questions and zero temporal MultiHop-RAG questions under their constructed read sets. The secondary ordinary global majority improves over RRF60 by **+.01459** [+.00822, +.02206] and **+.02321** [+.00150, +.07244] respectively. On native TRAIN the corresponding change is **+.00022** [−.00147, +.00217]. Compare full and budgeted reads with additional fixed rank-fusion controls before interpreting the global effect.

Replay and scoring take 1.37 and 1.49 CPU seconds. Added model calls, input tokens, GPU time and paid API cost are zero. The public data allow checks of protected positions, allowed entrants and every score movement.

```bash
python scripts/audit_unread_evidence_fusion.py freeze --archive results/analysis \
  --output "$WORK/unread-evidence-ranks.json.gz"
python scripts/audit_unread_evidence_fusion.py score --archive results/analysis --data-root "$DATA_ROOT" \
  --predictions "$WORK/unread-evidence-ranks.json.gz" --output "$WORK/unread-evidence-results.json.gz"
```
