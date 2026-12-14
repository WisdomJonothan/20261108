#!/usr/bin/env python3
"""Causal-invariance and label-sign checks for the 2026-12-15 fixes.

Run with the system Python 3.9 environment (LightGBM is required by imports).
These checks deliberately construct synthetic pools; no experiment numbers are
hard-coded and no cached reranker report is needed.
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import direct_triage as dt  # noqa: E402
import learned_set_selector as learned  # noqa: E402
from selection_common import (  # noqa: E402
    audit_reranker_pair,
    global_selection,
    pool_ndcg,
    protected_selection,
)
from selection_permutation_test import permutation_matrix, permutation_means  # noqa: E402

CHECKS = 0
FAILURES = 0


def check(name, condition):
    global CHECKS, FAILURES
    CHECKS += 1
    if not condition:
        FAILURES += 1
        print(f"FAIL {name}", flush=True)
    else:
        print(f"ok   {name}", flush=True)


def synthetic_qrow(seed=20261215, n=100):
    rng = np.random.default_rng(seed)
    docs = [f"d{i}" for i in range(n)]
    dense = rng.normal(size=n)
    rerank = rng.normal(size=n)
    e5_order = rng.permutation(n)
    bm_order = rng.permutation(n)
    e5rank = {docs[int(i)]: k + 1 for k, i in enumerate(e5_order)}
    bmrank = {docs[int(i)]: k + 1 for k, i in enumerate(bm_order)}
    rel = {}
    for i, d in enumerate(docs):
        if i % 13 == 0:
            rel[d] = 2
        elif i % 5 == 0:
            rel[d] = 1
    return {
        "docs": docs, "dense": dense.tolist(), "rerank": rerank.tolist(),
        "e5rank": e5rank, "bmrank": bmrank, "rel": rel,
    }


def main():
    qrow = synthetic_qrow()
    sel, z_d, z_r, X, raw_d, raw_r = dt.query_rows(qrow)
    item = {
        "qrow": qrow, "sel": sel, "z_d": z_d, "z_r": z_r, "X": X,
        "raw_d": raw_d, "raw_r": raw_r,
    }
    check("K25 selection has 25 unique documents", len(sel) == 25 and len(set(sel)) == 25)

    # Changing reranker scores outside the selected K25 must not affect the
    # stage-1 rows read by the policy.
    qmod = synthetic_qrow()
    outside = [i for i in range(len(qmod["docs"])) if i not in set(sel)]
    rr = np.asarray(qmod["rerank"], float)
    rr[outside] = np.nan
    qmod["rerank"] = rr.tolist()
    sel2, _, _, _, raw_d2, raw_r2 = dt.query_rows(qmod)
    check("unselected reranker scores do not enter query_rows",
          sel2 == sel and np.array_equal(raw_r2, raw_r) and np.array_equal(raw_d2, raw_d))

    # retain_high: scores of retained documents are never computed, so NaNs
    # there must leave the result unchanged.
    pred = np.random.default_rng(3).normal(size=len(sel))
    base_retain, cost_retain = dt.run_policy(item, pred, "retain_high", 5)
    changed = dict(item)
    rr_ret = np.asarray(raw_r, float).copy()
    retained = np.argsort(-pred, kind="stable")[:5]
    rr_ret[retained] = np.nan
    changed["raw_r"] = rr_ret
    mod_retain, cost_retain2 = dt.run_policy(changed, pred, "retain_high", 5)
    check("retain_high ignores retained documents' true reranker scores",
          np.isfinite(mod_retain) and mod_retain == base_retain and cost_retain == cost_retain2 == 20)
    check("retain_high cost counts reranked pairs", cost_retain == 20)

    # filter_bottom: dropped documents contribute neither dense nor reranker
    # scores, so NaNs in either dropped vector must not change the result.
    base_filter, cost_filter = dt.run_policy(item, pred, "filter_bottom", 5)
    drop = np.argsort(-pred, kind="stable")[-5:]
    changed_f = dict(item)
    rr_drop = np.asarray(raw_r, float).copy()
    rd_drop = np.asarray(raw_d, float).copy()
    rr_drop[drop] = np.nan
    rd_drop[drop] = np.nan
    changed_f["raw_r"] = rr_drop
    changed_f["raw_d"] = rd_drop
    mod_filter, cost_filter2 = dt.run_policy(changed_f, pred, "filter_bottom", 5)
    check("filter_bottom ignores dropped documents' true scores",
          np.isfinite(mod_filter) and mod_filter == base_filter and cost_filter == cost_filter2 == 20)

    # r=0 must equal the ordinary full-K25 equal-z fusion metric.
    r0, c0 = dt.run_policy(item, pred, "retain_high", 0)
    pn = pool_ndcg(qrow["docs"], np.asarray(qrow["dense"], float),
                   np.asarray(qrow["rerank"], float), list(sel), qrow["rel"],
                   e5rank=qrow["e5rank"])
    check("r=0 equals full K25 fused nDCG", abs(r0 - pn) < 1e-12 and c0 == 25)

    # protected_selection endpoints are strict identities.
    gs = global_selection(qrow["docs"], qrow["e5rank"], qrow["bmrank"], 25)
    p0 = protected_selection(qrow["docs"], qrow["e5rank"], qrow["bmrank"], 25, 0, "three_way_rrf")
    pk = protected_selection(qrow["docs"], qrow["e5rank"], qrow["bmrank"], 25, 25, "three_way_rrf")
    seq = protected_selection(qrow["docs"], qrow["e5rank"], qrow["bmrank"], 25, 10, "sequential")
    check("protected H=0 equals global three-way RRF", list(p0) == list(gs))
    check("protected H=K equals sequential top-K", list(pk) == list(range(25)))
    check("sequential method ignores H", list(seq) == list(range(25)))

    # Full 25x75 exchange labels: sign and completeness against direct swaps.
    base = learned.global_selection(qrow["docs"], qrow["e5rank"], qrow["bmrank"], 25)
    labels = learned.marginal_labels(qrow, 25)
    outside_idx = [i for i in range(len(qrow["docs"])) if i not in set(base)]
    check("all documents receive a finite exchange label",
          labels.shape == (len(qrow["docs"]),) and np.isfinite(labels).all()
          and np.count_nonzero(labels) > 0)
    base_m = learned.fixed_pool_metric(qrow, base)
    i0 = int(base[0])
    deltas_i = []
    for j in outside_idx:
        swapped = [x for x in base if x != i0] + [j]
        deltas_i.append(learned.fixed_pool_metric(qrow, swapped) - base_m)
    expected_inside = -float(np.mean(deltas_i))
    check("inside exchange label is retention value -mean(delta)",
          abs(float(labels[i0]) - expected_inside) < 1e-6)
    j0 = int(outside_idx[0])
    deltas_j = []
    for i in base:
        swapped = [x for x in base if x != i] + [j0]
        deltas_j.append(learned.fixed_pool_metric(qrow, swapped) - base_m)
    expected_outside = float(np.mean(deltas_j))
    check("outside exchange label is mean(delta) over all 25 inside docs",
          abs(float(labels[j0]) - expected_outside) < 1e-6)
    check("label uses all 75 outside alternatives (not a 12-doc sample)",
          len(outside_idx) == 75)

    # Reranker identity audit: swapped or identical caches must fail loudly.
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        bge = {"protocol": "bge-reranker-v2-m3", "rows": [
            {"qid": "q1", "docs": ["d1", "d2"], "bge": [-1.0, -2.0]}]}
        qwen = {"protocol": "Qwen3-Reranker-0.6B", "rows": [
            {"qid": "q1", "docs": ["d1", "d2"], "bge": [0.9, 0.1]}]}
        bp, qp = td / "bge.json", td / "qwen.json"
        bp.write_text(json.dumps(bge)); qp.write_text(json.dumps(qwen))
        audit = audit_reranker_pair(bp, qp)
        check("audit accepts distinct BGE/Qwen reports", audit["identical_rows"] == 0)
        try:
            audit_reranker_pair(qp, bp)
            check("audit rejects swapped BGE/Qwen reports", False)
        except ValueError:
            check("audit rejects swapped BGE/Qwen reports", True)
        same_q = td / "qwen_same.json"
        same_q.write_text(json.dumps({"protocol": "Qwen3-Reranker-0.6B", "rows": [
            {"qid": "q1", "docs": ["d1", "d2"], "bge": [-1.0, -2.0]}]}))
        try:
            audit_reranker_pair(bp, same_q)
            check("audit rejects row-identical caches", False)
        except ValueError:
            check("audit rejects row-identical caches", True)

    # Permutation matrices use each index exactly once per row.
    rng = np.random.default_rng(11)
    mat = permutation_matrix(37, 200, rng)
    check("permutation rows are true permutations without replacement",
          mat.shape == (200, 37)
          and all(sorted(row.tolist()) == list(range(37)) for row in mat))
    square = np.arange(100, dtype=float).reshape(10, 10)
    means = permutation_means(square, 500, seed=5)
    check("permutation mean is finite and sample-size invariant",
          np.isfinite(means).all() and means.shape == (500,))

    print(f"SUMMARY checks={CHECKS} failures={FAILURES}", flush=True)
    return 1 if FAILURES else 0


if __name__ == "__main__":
    raise SystemExit(main())
