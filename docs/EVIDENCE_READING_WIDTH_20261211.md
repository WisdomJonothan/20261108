# How much can a wider evidence reader recover on the same shortlist?

The previous 351-question RETECO TRAIN audit added .10024 to the judged one-admission ceiling by widening the eligible evidence set from the existing fourteen reads to the preserved sixty-candidate shortlist. The gain came from known relevant documents already in the shortlist. Reallocating two of the original fourteen reads on two other TRAIN splits gave small changes in observed nDCG. This experiment tests the next boundary with the same scoring model and explicit reading costs. [Candidate ceiling](PROMOTION_CANDIDATE_SCOPE_20261211.md) · [Fixed-budget comparison](GRADE_BUDGET_REALLOCATION_20261211.md)

## Frozen protocol

- Begin with the same 109 official TRAIN reserve questions, spanning history (60), hsm (23), politics (23) and genealogy (3). Macro-average these four domains equally. Preserve the original ordered fourteen assessed documents, the original upstream and pointwise votes, and the archived final ranking. Append the remaining documents in their original order within `wide60`. Read the original question and document text with the same dispersed excerpt selector and instruction as the archived grader. The same query IDs also serve as paired units for the intervals. The disjoint 242-question confirmation covers 13 domains. Official dev and test stay outside the experiment.
- Use Qwen3-4B-Instruct-2507 at revision `cdbee75f17c01a7cc42f958dc650907174af0554`, BF16, left padding, batch eight, and at most 80 generated tokens. First score all sixty with direct ordinal ratings. Then score the original fourteen and all sixty using the archived sequence of direct rating, generation and post-generation rating. Score the fourteen separately to measure narrow cost and to check whether batch shape changes the matched fourteen scores or decisions. Infer once at width sixty and replay the nested fourteen and thirty prefixes from those same scores to hold all shared measurements fixed.
- For each width, sort evidence votes by standardized ordinal score plus standardized logarithmic position prior. Standardize on the original fourteen in every arm, with the original positions unchanged. Keep each vote at ten items. Keep the original two other votes, RRF offset 60 and verified head check for three-pass scoring. The direct-only arm applies the same RRF structure with identical direct ratings in both evidence votes and omits the quote-dependent head check. Compare within each scoring mode. Record evidence votes on their own as a diagnostic for consensus effects.
- The primary comparison is the matched three-pass sixty versus fourteen under fixed scaling. Report domain-macro nDCG@10, positive admissions and departures, nDCG attributable to admissions, departures and retained positions, the judged oracle and evidence-step changes. Also report the paired comparison to the separately run fourteen, the archived run, the thirty prefix and the direct-only counterparts. Freeze rankings and document scores before reading qrels. Report paired 95% intervals clustered by shared positive document or query family. Require a point gain of at least +.010 in the primary comparison with a positive lower bound before attempting the locked 242-question confirmation. Use the same grading settings on the confirmation. Independent datasets have their own frozen candidates and evaluations.
- Separately time synchronized, resumed per-domain inference segments to obtain average seconds per question, throughput and GPU-hours per thousand for actual live widths. Count individual model decisions and their unpadded input tokens, and preserve peak allocated and reserved GPU memory. Nested rankings replayed at width thirty have model-call and token counts from the corresponding prefixes. The separate full and fourteen executions give the measured time and memory comparisons. The locally hosted models have zero per-request API charges.

## Evidence flow diagnostics frozen during inference

For each newly read document outside the corresponding fourteen-document final ten, follow every judged positive through the evidence votes and final membership. The first state is exposure through the wider read. The second is appearance in either evidence ballot. The final state is inclusion in the fused top ten. Record the two input votes separately since they can also admit a document. Track annotated steps absent from the fourteen-document final ten through the same document groups. These are exact counts within the tested candidates. They distinguish a grade that never generated a vote from a vote that fusion did not retain.

As a secondary same-cost check for three-pass scoring, combine the wide reasoned ballot with the narrow verified ballot, and cross their depths the other way. Reuse all sixty grades in both crossed arms, including the identical final head rule, and leave both original upstream votes unchanged. This checks whether preserving one of the original evidence ballots keeps stronger incumbents while the other expresses the widened read. The primary comparison and advancement threshold remain those above.

## Reproduction

Use the archived shortlist and official TRAIN inputs to recreate the private inference packet and public candidate lock. Set `DATA_ROOT`, `WORK` and `MODEL` to the corpus, a fresh working directory and the verified local checkpoint directory `Qwen3-4B-Instruct-2507-cdbee75`. Select an appropriate inference accelerator for the three scoring runs.

```bash
python scripts/audit_evidence_reading_width.py prepare --archive-dir results/analysis \
  --data-root "$DATA_ROOT" --work "$WORK" --panel reserve-109 --output "$WORK.lock.json.gz"

python scripts/eval_evidence_reasoner.py score --manifest "$WORK/width-60.json" \
  --data-root "$WORK/corpus" --model "$MODEL" --batch-size 8 --max-new-tokens 80 \
  --track-cost --direct-only --checkpoint "$WORK/direct-60" --output "$WORK/direct-60.json"

for width in 14 60; do
  python scripts/eval_evidence_reasoner.py score --manifest "$WORK/width-$width.json" \
    --data-root "$WORK/corpus" --model "$MODEL" --batch-size 8 --max-new-tokens 80 \
    --track-cost --checkpoint "$WORK/reasoned-$width" --output "$WORK/reasoned-$width.json"
done

python scripts/audit_evidence_reading_width.py predict --lock "$WORK.lock.json.gz" \
  --full "$WORK/reasoned-60.json" --narrow "$WORK/reasoned-14.json" --output "$WORK/predictions.json.gz"
python scripts/audit_evidence_reading_width.py evaluate --data-root "$DATA_ROOT" \
  --predictions "$WORK/predictions.json.gz" --output "$WORK/results.json.gz"
```

For the direct-only comparison, replace the full measurements with `direct-60.json` and omit the narrow measurements in `predict`. The code retains the document-grade values and ranked document IDs without publishing query or document text. [109-question candidate lock](../results/analysis/evidence_reading_width_109_lock_20261211.json.gz) · [242-question confirmation candidate lock](../results/analysis/evidence_reading_width_242_lock_20261211.json.gz)
