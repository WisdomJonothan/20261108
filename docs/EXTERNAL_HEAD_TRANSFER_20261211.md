# Text-gated promotions on held-out retrieval collections

The native experiment found that two-document judgments reject some harmful first-place moves. The temporal instruction gave a smaller improvement over always moving the candidate than the generic prompt. This study reuses the same pinned 4B checkpoint, the two prompts and the exact approval rule on independent retrieval collections. [Native TRAIN experiment](HEAD_EVIDENCE_GATE_20261211.md)

## Frozen comparison

- Use the same 42 temporal MultiHop-RAG questions and the same 192 MuSiQue 2-, 3-, and 4-hop questions as the archived RETECO-pipeline transfer study. Reuse the original mxbai candidate pools and tuned and zero-shot BGE fusion rankings. The tuned fusion is the unchanged reference. It is the transferred RETECO retrieval and BGE pipeline, with external corpora and queries. The 4B experiment adds one edit to that pipeline. These collections have been used in earlier research, and no external labels are used to pick nominees, excerpts, prompts, checkpoints, or thresholds. [Transfer inputs](BOUNDARY_MULTIHOP_REPLICATION_PROTOCOL_20261203.md) · [MultiHop-RAG](https://arxiv.org/abs/2401.15391) · [MuSiQue](https://aclanthology.org/2022.tacl-1.31/)
- In zero-shot fusion order, inspect its top ten. Offer the first document that ranks at least one position higher there than in tuned fusion and is outside the tuned top three. The unchanged first document is the comparison incumbent. Keep every question in the denominator. If no proposal passes the rank rule, retain the tuned ranking under all policies. Neither candidate is replaced after text scoring.
- Read the same original query and the same dispersed excerpts for the two candidates under both prompts. Use the pinned Qwen3-4B-Instruct-2507, BF16, batch 16, both candidate presentation orders and strict agreement with mean challenger probability above .5. Match the exact comparison for both destinations. Test inserting the chosen nominee at third or first, preserving the other documents' relative order. Include always-move controls for both positions and the unchanged reference. Measure seven rankings per question.
- Primary outcome is the within-question change in binary nDCG@10 for temporal versus generic decisions at rank one on the 42 temporal queries. Report the comparison at rank three, each against unchanged, and the rank-three versus rank-one contrast using the same approvals. MuSiQue is a separate transfer check. Report recall@10 and full-support retrieval on each population, and distinguish incoming and displaced positives from shifts in retained positives. Use source-component bootstrap intervals with equal hop-stratum weighting on MuSiQue and a single query stratum for news. No combined score is computed.
- Assign any favorable effects to these fixed cohorts. Hold competition data outside this comparison. Log candidate identities, rank proposals, weight hashes, logical calls, physical batches, input tokens, time, memory and the implied GPU-hours per thousand. Freeze predictions before joining external judgments.

## Frozen input coverage

The nomination rule offers a document on **40/42** MultiHop-RAG questions and **190/192** MuSiQue questions. In the tuned fusion, 37 news nominees and 177 MuSiQue nominees start at ranks 4–10. The remaining 3 and 13 come from ranks 11–100. Every nominee starts below both tested destinations. Both locks preserve all original question IDs and source ranking hashes. [News lock](../results/analysis/multihop_news_external_head_transfer_lock_20261211.json) · [MuSiQue lock](../results/analysis/musique_external_head_transfer_lock_20261211.json)

## Results

| Fixed policy | MultiHop-RAG temporal subset, 42 | MuSiQue, 192 |
| --- | ---: | ---: |
| Tuned fusion reference | .75513 | .68863 |
| Always move to rank 1 | .61151 | .54238 |
| Always move to rank 3 | .74676 | .69100 |
| Generic approval, rank 1 | .76384 | .67742 |
| Generic approval, rank 3 | .75801 | .68930 |
| Temporal approval, rank 1 | .75513 | .68562 |
| Temporal approval, rank 3 | .75513 | .68960 |

On the temporal news subset, the generic prompt approves three moves and the temporal prompt approves zero. The registered rank-one contrast, temporal minus generic, is **−.00871** with a shared-support 95% interval **[−.03491, .00000]**. Generic rank one raises the point estimate by .00871 over unchanged [ .00000, +.03491]. Generic rank three gains .00287 [.00000, +.00623] and has two helpful moves and zero harmful moves, compared with two helpful and one harmful at rank one. Both prompts' approved rankings retain .87302 recall@10 and .66667 full-support retrieval. [News probabilities](../results/analysis/multihop_news_external_head_transfer_4b_20261211.json) · [News results and 20 support components](../results/analysis/multihop_news_external_head_transfer_results_20261211.json.gz)

On MuSiQue, the generic and temporal prompts approve 18 and 9 moves. With the same 18 generic approvals, changing the destination from rank one to rank three raises nDCG@10 by **.01188** [+.00514, +.01979]. Harmful moves drop from 14 to 3, and helpful moves stay at 4. At rank one the temporal prompt improves on generic approval by .00819 [+.00119, +.01603] and remains .00302 below unchanged. At rank three its gain over unchanged is **+.00097** [+.00017, +.00196], a secondary comparison. The unchanged and four approval arms all have .70833 recall@10 and .36979 full-support retrieval. [MuSiQue probabilities](../results/analysis/musique_external_head_transfer_4b_20261211.json) · [MuSiQue results and 117 support components](../results/analysis/musique_external_head_transfer_results_20261211.json.gz)

For each candidate, moving to rank one or rank three yields exactly the same top-ten member set. Their score difference comes entirely from the positions of positive documents. The always-move control quantifies the cost of overpromoting these candidates. At rank one its nDCG falls by .14362 on news and .14625 on MuSiQue. Changing the destination to third reduces this loss to .00837 on news and gives a .00237 gain on MuSiQue. The location effect is pronounced under identical generic approvals on MuSiQue, and the corresponding news interval crosses zero. These results use pointwise intervals and previously studied cohorts. A separate arithmetic implementation reproduced all **1,638** nDCG, recall, full-support, and ranking-change calculations from the frozen outputs.

## Incremental cost

Per-question quantities include the two questions in each collection that need no pair scoring. Each approved destination reuses the same judge output. The timings are resident-stage wall clocks on an RTX 3090. Checkpoint setup takes 4.89 seconds for news and 4.99 seconds for MuSiQue. The existing retrieval and BGE work is reused. No paid API calls are made.

| Dataset and prompt | Logical prompts / batch forwards per question | Input tokens per question | Seconds per question | Questions / GPU-second | GPU-hours / 1,000 | Peak allocated / reserved MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MultiHop-RAG, generic | 1.90 / .119 | 1,392 | .232 | 4.32 | .0643 | 8,735 / 10,030 |
| MultiHop-RAG, temporal | 1.90 / .119 | 1,468 | .228 | 4.39 | .0633 | 8,782 / 11,536 |
| MuSiQue, generic | 1.98 / .125 | 619 | .128 | 7.79 | .0356 | 8,575 / 9,748 |
| MuSiQue, temporal | 1.98 / .125 | 698 | .138 | 7.25 | .0383 | 8,626 / 10,396 |

At GPU-hour rate *p*, the incremental cost per thousand is the corresponding GPU-hour figure multiplied by *p*.

## Reproduction

For each collection set `dataset` to `multihop_news` or `musique`. Set `external` to the directory containing the original benchmark files used by the December 3 transfer check. The prepare and inference commands use the existing query inputs and canonical corpus export.

```bash
python scripts/eval_external_head_gate.py prepare --dataset "$dataset" \
    --archive "results/analysis/boundary_replication_${dataset}_rankings_20261203.json.gz" \
    --query-inputs "$query_inputs" --corpus "$corpus" \
    --fixture "$work/transfer.private.json" --output "$work/transfer-lock.json"
python scripts/audit_head_evidence_gate.py infer \
    --fixture "$work/transfer.private.json" --lock "$work/transfer-lock.json" \
    --model "$qwen_4b" --pinned --output "$work/transfer-4b.json"
python scripts/eval_external_head_gate.py evaluate --dataset "$dataset" \
    --archive "results/analysis/boundary_replication_${dataset}_rankings_20261203.json.gz" \
    --lock "$work/transfer-lock.json" --predictions "$work/transfer-4b.json" \
    --label-lock results/analysis/probe_bge_confirmation_lock_20261202.json \
    --external "$external" --output "$work/transfer-results.json.gz"
```
