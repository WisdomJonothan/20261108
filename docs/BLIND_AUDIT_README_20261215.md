# Blinded relevance audit (two independent annotators)

This package contains **two independent annotation sheets** (annotator A and
annotator B) for the same disputed query-document pairs. Each sheet is in a
different random order. Do not look at the other annotator's sheet or at any
method/rank information until both sheets are complete.

For each row, read the query and the document title/text and fill `grade`:
- 0 = not relevant
- 1 = partially relevant (contains some useful information but does not directly answer)
- 2 = relevant (directly addresses the query)

Judge only the document against the query. Do not use the document's dataset,
rank, method, or any external labels. Leave `grade` blank for any item you
cannot judge and note it in your return message.

Required fields to return: the same CSV with `grade` filled. Keep `item_id`
unchanged. A separate adjudication key maps item IDs to dataset/query/document
and disputed-document provenance; it must not be given to annotators, and it
is not inside this zip.

This is a prepared package, not a completed human audit. No human labels are
present in the sheets. The 189 disputed pairs cover only 63 independent
queries and were selected as targeted disputes (not a random sample), so they
can support case-level review but cannot estimate a dataset- or corpus-level
false-negative/unjudged rate.
