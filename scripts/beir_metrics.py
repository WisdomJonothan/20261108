"""BEIR / trec_eval-compatible nDCG@10.

The external BEIR datasets are graded (NFCorpus has grades 1 and 2), so the
gain must follow trec_eval's ``ndcg_cut`` definition: the qrels grade is used
directly as the gain, not expanded as ``2**grade - 1``.  The latter is the
common exponential-gain variant and is kept only as a sensitivity check.

Reference: trec_eval ``m_ndcg_cut.c`` -- "Gain values are the relevance values
in the qrels file" and ``sum += gain / log2(i + 2)``.
"""
from __future__ import annotations

import math


def dcg(grades, exponential: bool = False):
    total = 0.0
    for i, grade in enumerate(grades):
        if not grade:
            continue
        gain = (2.0 ** grade - 1.0) if exponential else float(grade)
        total += gain / math.log2(i + 2)
    return total


def ndcg_at_10(ranking, rel, exponential: bool = False):
    """trec_eval ndcg_cut.10; ``rel`` maps doc id -> graded relevance."""
    grades = [rel.get(doc, 0.0) for doc in ranking[:10]]
    ideal = sorted(rel.values(), reverse=True)[:10]
    denominator = dcg(ideal, exponential=exponential)
    if denominator <= 0:
        return 0.0
    return dcg(grades, exponential=exponential) / denominator
