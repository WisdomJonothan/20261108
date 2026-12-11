# Trace final-rank variation to the evidence reader and ranking inputs

The label-free live rehearsal preserved the full front ten on 14 of 26 topics. Six final orders changed on topics with the same ordered fourteen-document evidence inputs. This follow-up recomputes the production decision with inputs and scores crossed, so the source of disagreement can be localized before changing the live pipeline. [Observed rehearsal](LIVE_CONSENSUS_CHAIN_20261211.md#live-result)

## Fixed analysis

- Reproduce all 26 archived and live rankings independently with the deployed fusion and head rule. Verify all 1,560 wide-list 8B scores against the original archive. Use the pinned rehearsal lock as the identity and reference for the 26 comparisons. No relevance judgments or new model calls enter this audit.
- On the 24 topics with the same set of fourteen evidence documents, cross the original versus live reference ranking and evidence-document order with the original versus live evidence scores. Keep document IDs and the wide score vector fixed in all four cells. This isolates changes passed into final fusion from new evidence scores. The original and live sides both use the maintained inference rule.
- On the 17 topics with identical reference and evidence order, independently substitute original or live direct grades, explanation-based grades and quotation verification flags. Recompute all eight combinations. Record rank and set changes, the number of original disagreements repaired when restoring one field, and changes to the verified head exchange. This is a replay of the computational decision. The analysis does not attribute a changed grade to a specific kernel or model condition.

## Results

Both end-to-end rankings replay exactly for all 26 questions, and all 1,560 wide-list 8B scores match the original archive. On the 24 questions with matched evidence membership, changing only the three evidence scoring fields changes seven final top-ten orders. Changing only the reference and evidence order changes three. Changing both changes ten. These are differences from the original top-ten order within the shared evidence sets.

On the 17 questions with the same ordered reference and evidence inputs, six final top-ten orders change. The intervention below replaces one score field at a time with its archived value and keeps the remaining fields from the live run.

| Archived evidence fields restored | Original order recovered among the six changes |
| --- | ---: |
| Direct grades | 1 |
| Explanation-based grades | 4 |
| Quote verification | 0 |
| Explanation-based grades and quote verification | 5 |
| All three | 6 |

Across the 238 matched document observations, 113 direct grades, 85 explanation-based grades and two quote flags change. The mean absolute changes in direct and explanation-based grades are .01310 and .02726, respectively. The explanation-based grades are the first stage to check when reproducing the live combined pipeline. The archive preserves grades and verification flags. The live capture also preserves generated responses, which allow a follow-up to distinguish variation in text generation from variation when scoring that text. This rank audit takes no new model calls, input tokens, GPU time or paid API calls. [Per-topic crossed ranks and input hashes](../results/analysis/live_consensus_chain_score_attribution_20261211.json.gz)

## Reproduction

Use the retained working directory from the completed [26-topic rehearsal](LIVE_CONSENSUS_CHAIN_20261211.md#reproduction).

```bash
python scripts/audit_live_chain_score_attribution.py --work "$WORK" \
  --archive results/analysis --lock results/analysis/live_consensus_chain_lock_20261211.json \
  --output "$WORK/score-attribution.json.gz"
```
