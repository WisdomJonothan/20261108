# Compare majority fusion at two reader budgets on independent corpora

The partial-exposure replay improved two independent corpora when every vote uses ordinary global pairwise majority. Its exposure mask has little effect there, and the native gain is small. This follow-up compares majority with established simple alternatives using the same candidate IDs and voters. It is registered after the MuSiQue and MultiHop-RAG results under the fourteen-read baseline became known. It adds an independently sourced full-corpus BRIGHT test of the same recipe. [Initial exposure experiment](UNREAD_EVIDENCE_FUSION_20261211.md) · [Prior full-corpus BRIGHT pipeline](BRIGHT_FULL_PIPELINE_RESULTS_20261203.md) · [Pairwise and positional fusion methods](https://www.ijcai.org/proceedings/2024/915)

## Fixed follow-up before scoring

- Use the same 192 MuSiQue and 42 temporal MultiHop-RAG questions, and the 1,384-query BRIGHT full-corpus archive with separately scored core retrieval. Use the frozen dense, zero-shot BGE fusion, and RETECO-tuned BGE fusion from the matched candidate pool. On BRIGHT, use only the frozen dense retrieval condition. The primary BRIGHT report omits the seven preidentified overlapping or nearly overlapping RETECO questions. Report all 1,384 as a sensitivity. Existing benchmark results are part of the project record.
- Use two read budgets. At fourteen, reproduce the previous rule of keeping the dense top ten and using the four highest zero-shot fused candidates outside those ten. The tuned vote is its best ten among those fourteen. At one hundred, its vote is its archived top ten. Dense and zero-shot votes remain their original top ten at both budgets. At either budget, every fusion policy sees the same three lists and has the same observed union.
- Compare RRF60, RRF2, truncated Borda and ordinary global majority exactly as previously defined in the code. Use the same stable tie ordering. Carry the earlier fourteen-read RRF60 and majority ranks forward exactly on MuSiQue and MultiHop-RAG. Evaluate separate dataset metrics and report all eight cells. Primary contrasts are majority against each simple alternative at fourteen on BRIGHT. Report the full-budget contrast and how the majority-versus-RRF60 gain changes with budget. Use paired shared-document intervals with the archived corpus identities, and keep rows with no relevant retrieved candidates.
- The external result can motivate a new held-out native comparison only if majority beats all three simple alternatives in the 1,377-row BRIGHT primary set at fourteen reads and beats the previous RRF60 by at least .005 with lower shared-support bound above zero. A consistent positive direction versus RRF60 must also hold at one hundred reads on BRIGHT. This rule tests wider transfer of a standard rank-aggregation rule. No qrel-informed parameters and no new model calls enter the replay. Rankings for every cell are frozen before this follow-up reads any judgments.

## Results

| Independent corpus | Read budget for tuned BGE | RRF60 | RRF2 | Truncated Borda | Pairwise majority |
| --- | ---: | ---: | ---: | ---: | ---: |
| MuSiQue, 192 | 14 | .68207 | .68926 | .68063 | **.69666** |
| MuSiQue, 192 | 100 | .68118 | .68834 | .67896 | **.69573** |
| MultiHop-RAG temporal, 42 | 14 | .73902 | .74892 | .74690 | **.76223** |
| MultiHop-RAG temporal, 42 | 100 | .73902 | .74892 | .74690 | **.76223** |
| BRIGHT overlap-removed, 1,377 | 14 | .15342 | .15467 | .15347 | **.15606** |
| BRIGHT overlap-removed, 1,377 | 100 | .15389 | .15493 | .15464 | **.15675** |

Pairwise majority has the highest point estimate in all six dataset-budget settings. At fourteen reads its gain over RRF60 is **+.01459** [+.00822, +.02206] on MuSiQue, **+.02321** [+.00150, +.07244] on temporal MultiHop-RAG and **+.00264** [+.00102, +.00445] on BRIGHT. RRF2 is the strongest simple alternative on all three. The corresponding gains against RRF2 are **+.00740** [+.00316, +.01242], **+.01331** [−.00094, +.03813] and **+.00139** [+.00015, +.00294]. The major differences survive full-budget scoring for each corpus. All reported intervals use the paired shared-support procedure. [Frozen rankings](../results/analysis/pairwise_fusion_read_budget_predictions_20261211.json.gz) · [Dataset-specific metrics and intervals](../results/analysis/pairwise_fusion_read_budget_results_20261211.json.gz)

The majority-versus-RRF60 gain at fourteen and one hundred reads differs by less than .00023 on every corpus. This isolates a consistent ranking-aggregation benefit across the two read budgets. The full BRIGHT 1,384-question sensitivity at fourteen is **+.00264**, matching the main estimate to five decimals. BRIGHT clears the direction and confidence checks and falls short of the predeclared .005 effect threshold, so this experiment grants no advancement decision. The native RETECO exposure experiment and the competition evaluation keep separate scores. [Native and independent exposure results](UNREAD_EVIDENCE_FUSION_20261211.md#results)

The post-result attribution uses the same frozen rankings. At both widths, every relevant document in the MuSiQue and temporal MultiHop-RAG top tens is retained when switching from RRF60 to majority. All observed gain on those datasets comes from the new positions of those positives. On BRIGHT at fourteen, two positives enter and six leave. Their net contribution is **−.00025**, offset by **+.00289** from reordering retained positives. At one hundred, the corresponding contributions are **+.00025** and **+.00261**. Every query's sum matches its observed score difference. This replicates the project's distinction between improving access to relevant documents and using the existing top ten effectively. [Attributed outcomes](../results/analysis/pairwise_fusion_read_budget_results_20261211.json.gz)

Prediction and scoring took 4.66 and 5.29 CPU seconds. Both budgets replay existing inference. The additional model calls, input tokens, GPU seconds and paid API cost are zero. The fourteen-read comparison simulates scope by restricting the archived vote, so it does not measure hardware savings from limiting the reranker.

## Reproduction

Use the BRIGHT label packet from the original full-pipeline evaluator, which validates its pinned examples and ranking files before exporting per-query grades. The two other corpora retain their previously frozen label sources.

```bash
python scripts/audit_pairwise_fusion_read_budget.py freeze --archive results/analysis \
  --previous results/analysis/unread_evidence_fusion_predictions_20261211.json.gz \
  --output "$WORK/pairwise-budget-rankings.json.gz"
python scripts/audit_pairwise_fusion_read_budget.py score --archive results/analysis \
  --predictions "$WORK/pairwise-budget-rankings.json.gz" --bright-labels "$BRIGHT_GRADED_PACKET" \
  --output "$WORK/pairwise-budget-results.json.gz"
```
