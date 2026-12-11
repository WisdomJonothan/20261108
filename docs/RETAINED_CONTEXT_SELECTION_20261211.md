# Selecting two retained documents for a rank-eight judgment

The fixed first-two context from the original 4B comparison represents 262 of the 484 annotated evidence instances available in the nine retained results. The best two-document choice by labels represents 481. Test how much of this gap can be closed with the existing judge scores and the question text. Extractive context compression and reasoning-aware context selection provide related methods for question answering. The outcome here is representation of evidence already present in a frozen retrieval list at the input of a replacement decision. [Prior rank-eight experiment](RETAINED_EVIDENCE_PAIR_20261211.md) · [EXIT](https://arxiv.org/abs/2412.12559) · [IterCOMP](https://arxiv.org/abs/2608.13588)

## Frozen comparison

- Keep the same 351 RETECO TRAIN questions, original rank-eight incumbent and four offers, and nine retained documents. For each retained document use the same best query-matched 112-word window as in the original context prompt. Every selector returns exactly two distinct documents in original rank order. Use no authored step instructions during selection.
- Compare the original first two, the two strongest existing evidence grades, and weighted query-term union coverage. Use the original verified reasoned grade when available and the direct grade otherwise. Convert the grades to rank percentiles among the nine retained documents. Weight query terms by `1 + log(10/(1 + document frequency))` on the nine windows. Split the question at its existing sentence punctuation. Keep fragments with at least three content terms and use the whole query as a fallback. A document's score for a fragment is the fraction of its weighted terms in the window, multiplied by the document's grade percentile.
- For each pair, take the maximum of its two document scores for each fragment. Test averaging these maxima and, as the main arm, dividing each maximum by the best score for that fragment across all nine before averaging. Use only fragments with nonzero full-set scores in the latter average. Resolve ties by the sum of the grade percentiles and then original document order. The normalization protects fragments with weak lexical matches across the whole result list. The cost is one 36-pair enumeration per query.
- Apply the same selection to the 42 temporal MultiHop-RAG and 192 MuSiQue questions using their frozen tuned and zero-shot BGE orderings. Use their reciprocal-rank consensus as the relevance prior and the same nine retained positions. Evaluate each archive's judged support documents as distinct evidence units. These are independent transfer diagnostics with each dataset's own labels and strata.
- Freeze the two-document IDs before reading annotation support. Measure the fraction of available evidence represented in the chosen pair, domain-macro on native queries with retained labeled support and with the established strata on the independent data. Report the pooled raw count, a label-informed best pair, and the count of candidates whose apparent novelty is fully covered by omitted retained documents. A live follow-up for the main arm requires positive gains over grade-only selection in both native reserves and a positive shared-evidence interval over that control on the pooled population. Keep the original live 4B decision protocol fixed. The document-level measure credits evidence anywhere in selected documents and is an upper bound for their visible excerpts.

## Results

| Cohort | Original first two | Grade only | Term union | Raw clause | Normalized clause |
| --- | ---: | ---: | ---: | ---: | ---: |
| RETECO TRAIN reserve 109 | .34061 | .30761 | .27371 | .32397 | .32655 |
| RETECO TRAIN reserve 242 | .47795 | .51749 | .42128 | .57293 | .52124 |
| RETECO TRAIN pooled 351 | .45395 | .50862 | .40751 | .56473 | .51025 |
| MultiHop-RAG temporal subset, 42 | .62698 | .65079 | .59127 | .69048 | .69048 |
| MuSiQue, 192 | .75310 | .76654 | .69985 | .78155 | .78155 |

The main normalization adds **+.00163** [−.08406, +.08289] over grade-only selection on the pooled native sample and the preregistered continuation criterion fails. The raw step count for the main selector is **237** out of 484, versus **262** for the original pair and **481** for the label-informed best pair. Raw-clause selection represents 232 steps even though it has the best domain macro. Omitting the single IOTA query changes the normalized-clause gain over the original pair from **+.05630** to **−.02235**. Report both aggregations to show the effect of small domains. [Frozen pairs](../results/analysis/retained_context_selection_predictions_20261211.json.gz) · [Per-query outcomes and shared-evidence intervals](../results/analysis/retained_context_selection_results_20261211.json.gz)

On the independent data, raw and normalized clauses choose the same pair on all 234 questions. The lexical parser finds exactly one qualifying fragment on **225/234** external questions and on **1/351** native questions. On MuSiQue, the selected pairs gain **+.02845** [+.00394, +.05284] against the original two and **+.01501** [−.00731, +.03839] against the grade-only control. On the temporal news panel, the corresponding contrasts are **+.06349** [.00000, +.13000] and **+.03968** [.00000, +.08497]. These are gains in retained support representation using the frozen external retrieval lists. The native evidence gap remains large even with more elaborate clause weighting. [Separate transfer results](../results/analysis/retained_context_selection_results_20261211.json.gz)

Preparation and selection take 45.62 seconds of CPU-side elapsed time including local corpus reads and hashes for 585 questions. Scoring and paired intervals take 1.71 seconds. The comparison adds zero model calls, input tokens, GPU time and API cost. Native candidate pairs use approximately 202–215 visible words depending on selector. The live follow-up keeps the same context token budget and changes how many retained sources it represents.

## Reproduction

```bash
python scripts/audit_retained_context_selection.py freeze --archive-dir results/analysis \
    --data-root "$data" --external-root "$canonical_external_root" \
    --external-queries "$reserved_external_topics" --output "$work/context-pairs.json.gz"
python scripts/audit_retained_context_selection.py score --archive-dir results/analysis \
    --data-root "$data" --predictions "$work/context-pairs.json.gz" \
    --output "$work/context-pair-results.json.gz"
```
