"""Shared helpers for fixed-budget global candidate selection.

All rankings are restricted to the first-stage mxbai top-100.  E5 and BM25
ranks are read from their own top-100 reports; a document outside a report
contributes zero to truncated reciprocal-rank fusion.  Evaluation uses linear
gain nDCG@10 with the full official qrels.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from depth_analysis_common import load_json, ndcg10


def rows_by_qid(path):
    return {str(r["qid"]): r for r in load_json(Path(path))["rows"]}


def score_map(row):
    return {str(d): float(s) for d, s in zip(row["docs"], row["bge"])}


def rank_map(row):
    return {str(d): i + 1 for i, d in enumerate(row["docs"])}


def triple_rrf_scores(docs, e5rank, bmrank):
    """Standard truncated RRF over mxbai, E5 and BM25.

    This is the corrected definition: a missing rank contributes zero.  The
    mxbai rank is the document's 1-based position in ``docs``.
    """
    return np.asarray(
        [
            1.0 / (60.0 + i + 1)
            + (1.0 / (60.0 + e5rank[d]) if d in e5rank else 0.0)
            + (1.0 / (60.0 + bmrank[d]) if d in bmrank else 0.0)
            for i, d in enumerate(docs)
        ],
        dtype=float,
    )


def legacy_rrf_scores(docs, e5rank, bmrank):
    """Historical E5+BM25 RRF with a 1000-rank fallback.

    Kept only to audit the old table and its decomposition.  New methods use
    :func:`triple_rrf_scores`.
    """
    return np.asarray(
        [
            1.0 / (60.0 + e5rank.get(d, 1000))
            + 1.0 / (60.0 + bmrank.get(d, 1000))
            for d in docs
        ],
        dtype=float,
    )


def top_indices_by_score(scores, k, candidates=None):
    candidates = list(range(len(scores))) if candidates is None else list(candidates)
    ordered = sorted(candidates, key=lambda i: (-float(scores[i]), i))
    return ordered[:k]


def tail_selection(docs, e5rank, bmrank, count=10, legacy=False, head=30):
    """Select ``count`` tail documents from mxbai ranks 31--100."""
    tail = list(range(head, min(100, len(docs))))
    if legacy:
        scores = legacy_rrf_scores(docs, e5rank, bmrank)
    else:
        scores = triple_rrf_scores(docs, e5rank, bmrank)
    return top_indices_by_score(scores, count, tail)


def global_selection(docs, e5rank, bmrank, k):
    """Select k documents from the mxbai top-100 by standard three-way RRF."""
    scores = triple_rrf_scores(docs, e5rank, bmrank)
    return top_indices_by_score(scores, k, list(range(min(100, len(docs)))))


def two_way_rrf_scores(docs, e5rank):
    """Standard truncated mxbai+E5 RRF; missing E5 rank contributes zero."""
    return np.asarray(
        [
            1.0 / (60.0 + i + 1)
            + (1.0 / (60.0 + e5rank[d]) if d in e5rank else 0.0)
            for i, d in enumerate(docs)
        ],
        dtype=float,
    )


def protected_selection(docs, e5rank, bmrank, k, head, method="three_way_rrf"):
    """Protect mxbai ranks 1..head and select k-head from ranks head+1..100.

    ``method='sequential'`` is the ordinary mxbai top-k baseline regardless of
    ``head``.  ``two_way_rrf`` uses mxbai+E5 and ``three_way_rrf`` uses all
    three retrievers.  The head documents are guaranteed to enter the
    candidate set; final ordering is still decided by the fused scores.
    """
    if not (0 <= head <= k <= 100):
        raise ValueError(f"invalid protected-head budget: k={k}, head={head}")
    if method == "sequential":
        return list(range(k))
    if method == "two_way_rrf":
        scores = two_way_rrf_scores(docs, e5rank)
    elif method == "three_way_rrf":
        scores = triple_rrf_scores(docs, e5rank, bmrank)
    else:
        raise ValueError(f"unknown selection method: {method}")
    head_pool = list(range(head))
    tail_pool = top_indices_by_score(scores, k - head, list(range(head, min(100, len(docs)))))
    return head_pool + tail_pool


def _report_is_qwen(path, report):
    text = (
        str(Path(path).name)
        + " "
        + str(report.get("protocol", ""))
        + " "
        + str(report.get("reranker", ""))
    ).lower()
    return "qwen" in text


def audit_reranker_pair(bge_path, qwen_path, max_equal_rows=0):
    """Fail loudly when a Qwen report was passed as the BGE report.

    The earlier marginal-utility pilot accidentally used Qwen scores in both
    slots.  This guard checks both the report metadata/path and the actual
    pairwise score vectors, so a silent cache swap cannot recur.
    """
    bge = load_json(Path(bge_path))
    qwen = load_json(Path(qwen_path))
    if _report_is_qwen(bge_path, bge):
        raise ValueError(f"BGE slot received a Qwen report: {bge_path}")
    if not _report_is_qwen(qwen_path, qwen):
        raise ValueError(f"Qwen slot did not receive a Qwen report: {qwen_path}")
    br = {str(r["qid"]): r for r in bge.get("rows", [])}
    qr = {str(r["qid"]): r for r in qwen.get("rows", [])}
    compared = equal_rows = 0
    max_diff = 0.0
    for qid in sorted(set(br) & set(qr)):
        bm = score_map(br[qid])
        qm = score_map(qr[qid])
        common = sorted(set(bm) & set(qm))
        if not common:
            continue
        diffs = [abs(bm[d] - qm[d]) for d in common]
        compared += 1
        max_diff = max(max_diff, max(diffs))
        if max(diffs) <= 1e-9:
            equal_rows += 1
    if compared == 0:
        raise ValueError("no overlapping (query, document) scores to audit")
    if equal_rows > max_equal_rows:
        raise ValueError(
            f"BGE and Qwen reports have {equal_rows}/{compared} identical rows; "
            "suspected cache/model mix"
        )
    return {
        "bge_path": str(bge_path),
        "qwen_path": str(qwen_path),
        "queries_compared": int(compared),
        "identical_rows": int(equal_rows),
        "max_abs_score_difference": float(max_diff),
        "bge_report_protocol": str(bge.get("protocol", bge.get("reranker", ""))),
        "qwen_report_protocol": str(qwen.get("protocol", "")),
    }


def e5_term(docs, e5rank):
    return np.asarray(
        [20.0 / (19.0 + e5rank[d]) if d in e5rank else 0.0 for d in docs],
        dtype=float,
    )


def pool_ndcg(docs, dense, rerank, pool, rel, e5rank=None, stats=None, topk=10):
    """Fuse and evaluate a candidate pool.

    ``stats`` optionally gives the document indices used to estimate the
    means and standard deviations.  It defaults to the evaluated pool.  The
    statistics are always applied to ``pool``; this is what makes the
    candidate-set and calibration axes separable in the decomposition.
    """
    pool = list(pool)
    stats = pool if stats is None else list(stats)
    md = float(np.mean(dense[stats]))
    sd = float(np.std(dense[stats], ddof=0))
    mr = float(np.mean(rerank[stats]))
    sr = float(np.std(rerank[stats], ddof=0))
    fused = (dense[pool] - md) / (sd if sd else 1.0) + (rerank[pool] - mr) / (
        sr if sr else 1.0
    )
    if e5rank is not None:
        fused = fused + e5_term([docs[i] for i in pool], e5rank)
    order = np.argsort(-fused, kind="stable")[:topk]
    return ndcg10([docs[pool[i]] for i in order], rel)


def bootstrap(values, draws=10000, seed=20261214):
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(draws, len(values)))
    means = values[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    p = 2.0 * min(float((means <= 0).mean()), float((means >= 0).mean()))
    return {
        "mean": float(values.mean()),
        "ci95": [float(lo), float(hi)],
        "p_bootstrap": float(min(1.0, p)),
        "queries": int(len(values)),
    }


def stratified_bootstrap(diffs_by_dataset, draws=10000, seed=20261215):
    """Paired stratified bootstrap with equal dataset weights.

    ``diffs_by_dataset`` maps dataset name to an array of per-query paired
    differences.  Rerankers must already be averaged per query (or the caller
    can supply per-reranker arrays separately).  Each bootstrap replicate
    resamples queries within each dataset independently and averages the
    dataset means with equal weight, so dataset size does not determine the
    macro estimand.
    """
    datasets = sorted(diffs_by_dataset)
    if not datasets:
        raise ValueError("stratified_bootstrap requires at least one dataset")
    arrays = [np.asarray(diffs_by_dataset[d], dtype=float) for d in datasets]
    if any(len(a) == 0 for a in arrays):
        raise ValueError("stratified_bootstrap requires non-empty dataset arrays")
    rng = np.random.default_rng(seed)
    boot = np.zeros(int(draws), dtype=float)
    for a in arrays:
        idx = rng.integers(0, len(a), size=(int(draws), len(a)))
        boot += a[idx].mean(axis=1) / float(len(arrays))
    observed = float(np.mean([float(a.mean()) for a in arrays]))
    lo, hi = np.percentile(boot, [2.5, 97.5])
    p = 2.0 * min(float((boot <= 0).mean()), float((boot >= 0).mean()))
    return {
        "mean": observed,
        "ci95": [float(lo), float(hi)],
        "p_bootstrap": float(min(1.0, p)),
        "queries": int(sum(len(a) for a in arrays)),
        "n_datasets": int(len(datasets)),
        "per_dataset_queries": {d: int(len(a)) for d, a in zip(datasets, arrays)},
        "unit": "query-with-rerankers-averaged",
        "stratified_by_dataset": True,
        "equal_dataset_weights": True,
    }


def mean_or_none(values):
    values = list(values)
    return float(np.mean(values)) if values else None
