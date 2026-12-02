# A model-specific optimistic bound on document-tail retrieval

The frozen dense index represents the document's first 512 tokens, while the CE reads later windows. We tested this input asymmetry cheaply before building another large index. On the same 433 historical official-TRAIN questions, encode the known-positive documents' additional windows only; retain every unmarked document's old score. This is an explicitly **label-informed upper screening bound**, not a system prediction or competition result.

| Historical TRAIN panel | Original Recall@100 | Fresh-head-only control | Optimistic tail Recall@100 | Paired change, 95% interval |
|---|---:|---:|---:|---|
| 242 questions, 13 domains | 0.641702 | 0.641745 | 0.652195 | +0.010493 [+0.003777, +0.018315] |
| 191 questions, 8 domains | 0.659538 | 0.659538 | 0.690116 | +0.030579 [+0.017060, +0.045880] |

The corresponding candidate-oracle nDCG@10 changes are +0.008036 / +0.027218. Original top100 **membership** replays correctly on all 433 queries. Fresh-head numerical drift accounts for only +0.000043 / 0 recall. The tail effect is measurable, but the registered +0.05 improvements in both panels and +0.04 above fresh-head controls are not reached. Close this exact 16-view expansion; do not spend hours constructing its full index.

The bound has a simple interpretation. Positive documents have the same enhanced scores in the optimistic and hypothetical complete index. In the complete index, unmarked documents can also improve from their tails. Adding that competition can only push the marked positives lower relative to this optimistic calculation. Thus the screen bounds Recall@100 for this fixed old-head-plus-tail-max policy under the existing judgments. It does not cover other embedding models, window policies or trained aggregators. The official dev reference remains 0.40674178.

Preparation contains 1,441 distinct positive documents and 2,645 windows, including 1,204 tail windows. Thirteen documents reach the fixed character cap and 29 reach the content-token cap. Inputs remain the old cached heads plus at most sixteen windows of 510 content tokens with two special tokens, stride384. No model fitting or generated text is involved.

Successful inference on the RTX 4060 Laptop GPU used **2,645 encoder inputs, 83 batch forwards, 974,450 actual / 1,295,616 padded input tokens, 96.69 scoring seconds**, and peak allocated/reserved **1,072.31 / 1,592 MiB**. The encoder driver took 112.57 seconds after starting model setup. Cached queries were reused, so there are zero new query-encoder calls and no generative prompts or outputs. These are costs of a privileged offline diagnostic with shared positive documents, not deployment cost per question. An initial tokenizer API compatibility attempt loaded the model but made zero forwards; its startup time was not separately measured. The successful implementation checks the BERT special-token convention explicitly.

Next absolute-score work changes the full first-stage representation using a separately locked reasoning-trained retriever. The twelve-collection BRIGHT transfer continues with its original four cells and no policy selection. All original indexes and model results are retained.

Artifacts: `analysis/dense_prefix_screen_{preparation,inference,results}_20261202*`, with the actual result packet named `dense_prefix_screen_20261202.json.gz`. The result retains all per-query cosine controls, complete diagnostic top100 lists, domains, source fingerprints and timing. It is never exported as a competition run.
