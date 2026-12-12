# Independent transfer to TIQ's implicit temporal evidence

The WWW 2024 TIQ benchmark supplies one or more author snippets for the main question and one snippet for the implicit temporal constraint, drawn from Wikipedia or Wikidata. Its original metric evaluates question answers. We define a separate snippet retrieval task to test whether the RETECO ranking components can bring both evidence roles near the front of an independent ranked list. [Authors' release](https://qa.mpi-inf.mpg.de/tiq/) · [TIQ benchmark paper](https://doi.org/10.1145/3589335.3651895) · [Pinned source](https://github.com/zhenjia2017/TIQ/tree/c86eb7728e008e3fcc84fc454ee5c336468a9b2b/benchmark/tiq_with_original_format)

Build a single fixed corpus from the author-published evidence snippets across all 10,000 questions. Deduplicate by NFKC-normalized, casefolded and whitespace-collapsed text. Keep the original text for indexing. No per-query relation, author role, associated answer, explicit timestamp metadata, or split membership goes into the searchable index. The document identifiers are opaque content hashes. The question record supplies only question ID and question text. The held association file supplies which snippets support each role. The pool defines a closed-corpus transfer diagnostic with positives and background snippets from the author release. It uses the author's evidence provenance and a custom retrieval corpus.

Evaluate all 2,000 author test questions. Freeze all rankings before joining the held evidence associations. Report nDCG@10 treating either annotated role as evidence, Recall@100, and whether the first ten or hundred contain at least one snippet for each role. Report the after, before and during subgroups and a sensitivity restricted to questions whose main and constraint snippet sets do not overlap. A single snippet can satisfy both roles when the author annotation places it in both. Treat the role retrieval metric as distinct from the author's question-answering performance.

Use a no-training lexical reference with word and character TF-IDF and an alternating merged list. Keep the corpus, query text and evaluation split fixed when producing actual mxbai and native-trained dual reranking predictions. Use the same candidate budget in comparisons that change the reader or fusion. This discovery-free transfer introduces no external training data, documents or labels into the official RETECO system. Keep original source text files local and publish aggregate lineage, experimental code, hashes and metrics.


## Fixed lexical reference

The pinned author release yields **20,624** distinct snippets. All 2,000 author test questions retain both labeled roles, and the two sets of snippets are distinct on every question. The official relation counts are 1,324 during, 395 after, and 281 before.

| Test retrieval | nDCG@10 | Recall@100 | Both evidence roles in first ten | Both roles in first hundred |
| --- | ---: | ---: | ---: | ---: |
| Word TF-IDF | .90464 | .98382 | 87.10% | 97.10% |
| Character TF-IDF | .91495 | .98248 | 87.50% | 96.75% |
| Alternating lexical lists | .92924 | .99090 | 93.15% | 98.45% |

The merged lexical run retrieves both roles within ten on 94.43% of after questions, 93.24% of before questions and 92.75% of during questions. This high lexical reference quantifies the difficulty of the released snippet pool, where the questions were generated from the corresponding evidence. It provides a baseline for project-model transfer with a common fixed corpus. The outcome is specific to the pooled snippet retrieval diagnostic.

Corpus preparation took **2.08 elapsed seconds** and lexical retrieval **32.62 elapsed seconds**, or **16.31 milliseconds per test question**. CPU retrieval time was **30.34 seconds**. There were zero neural inputs, prompt or generation tokens, GPU time, or paid API use. Independent pytrec_eval reproduced all **6,000** nDCG values.

[Corpus and split hashes](../results/analysis/tiq_retrieval_pool_20261212.json.gz) · [Lexical ranking freeze](../results/analysis/tiq_lexical_test_prediction_lock_20261212.json.gz) · [Lexical scores and temporal subgroups](../results/analysis/tiq_lexical_retrieval_test_20261212.json.gz) · [Preparation and evaluation](../scripts/prepare_tiq_retrieval_transfer.py)


## Native dense transfer

The original mean-pooled mxbai checkpoint, using the unchanged RETECO query prefix, retrieves the full fixed snippet corpus at **.97382 nDCG@10**, **.99575 Recall@100**, and **97.05%** both-role coverage in the first ten. Across the same queries, those scores improve over the merged lexical reference by **+.04459 nDCG@10**, **+.00485 Recall@100**, and **3.90 percentage points** of both-role coverage. Both roles are present somewhere in the first hundred on **99.15%** of the test set. The first-ten role coverage is 98.48% on after, 98.22% on before, and 96.37% on during. An independent check reproduces all 2,000 nDCG scores and both role cutoffs. This is a result on the independent, pooled TIQ snippet task.

On the RTX 4060 Laptop, query encoding uses **one input per query**, averaging **33.10 tokens**, with **125 batches**, **66,192** input tokens and **7.66 seconds** in total. This is **3.83 milliseconds per query**, **261** queries per encoding second, and about **.00106 GPU-hours per 1,000 queries** for encoding. Additional mean search latency is **0.505 milliseconds** per query. Peak encoder allocation is **830.13 MiB**. Corpus indexing is a separate one-time step. There were no generated tokens or paid API requests. The native BGE transfer below uses the same dense hundred and unchanged equal-z fusion.

[Dense ranking freeze and model hashes](../results/analysis/tiq_dense_test_prediction_lock_20261212.json.gz) · [Independent dense scores](../results/analysis/tiq_dense_retrieval_test_20261212.json.gz)


## Native reranking on the same dense hundred

| Frozen ranking over the same 100 snippets | nDCG@10 | Both roles in the first ten |
| --- | ---: | ---: |
| Native mxbai | .97382 | 97.05% |
| Native-trained BGE alone | .94820 | 94.20% |
| Equal-z dense and BGE | .98695 | 98.40% |

Equal-z fusion adds **+.01313 [+.01055, +.01596]** and **1.35 percentage points** of both-role coverage [+.80, +1.95] relative to dense. BGE alone changes the score by **−.02562 [−.03141, −.01994]**. Fusion improves all three relation groups, with nDCG@10 gains of **+.01071**, **+.01143** and **+.01421** for after, before and during. Recall@100 and both-role coverage@100 are identical across these policies. This ranking transfer demonstrates that the native reranker contributes in combination even where its independent ranking loses to the dense encoder, within this TIQ snippet pool.

Reranking uses **200,059** native BGE window inputs in **8,000** batches, with **10,628,920** input tokens. A test question takes **100.03** input sequences and **5,314.46** tokens on average. Mean synchronized per-query scoring time is **0.3388 seconds**, throughput is **2.95 queries per scoring second**, and peak allocation is **1,285.8 MiB** on the RTX 4060 Laptop. The comparable reranking cost is **0.0941 device-hours per thousand questions**. The archived elapsed process clock includes an explicit pause and is retained in the ledger. Generation and paid API cost are zero.

Coverage@10, coverage@100, Recall@100 and all **6,000** nDCG values are independently reproduced. The fitted model, rankings, and judgments are held in separate stages. [Native pipeline prediction lock and resource ledger](../results/analysis/tiq_native_transfer_test_prediction_lock_20261212.json.gz) · [Paired outcomes and intervals](../results/analysis/tiq_native_transfer_retrieval_test_20261212.json.gz)
