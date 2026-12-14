"""Independent checks for the 2026-12-15 two-stage protocol and E1 decomposition.

Run from the repository root:
    python scripts/test_two_stage_selection.py
"""
from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

from depth_analysis_common import ndcg10  # noqa: E402
from selection_calibration import all_primary  # noqa: E402
from two_stage_decomposition import decompose  # noqa: E402
from two_stage_selector import (  # noqa: E402
    baseline_indices,
    final_order,
    support,
    two_stage_indices,
)

CHECKS = 0
FAILURES = 0


def check(condition, message):
    global CHECKS, FAILURES
    CHECKS += 1
    if not condition:
        FAILURES += 1
        print("FAIL:", message)
    else:
        print("ok:", message)


def load_gz(name):
    with gzip.open(ROOT / "results" / "analysis" / name, "rt", encoding="utf-8") as f:
        return json.load(f)


def naive_pool_protocol(row, stage1_k=25, k=15):
    """Recompute one query without calling the implementation helpers."""
    docs = [str(d) for d in row["docs"]]
    dense = np.asarray(row["dense"], dtype=float)
    e5 = {str(d): int(r) for d, r in row["e5rank"].items()}
    bm = {str(d): int(r) for d, r in row["bmrank"].items()}
    rrf = []
    for i, d in enumerate(docs):
        rm = i + 1
        s = 1.0 / (60.0 + rm)
        if d in e5:
            s += 1.0 / (60.0 + e5[d])
        if d in bm:
            s += 1.0 / (60.0 + bm[d])
        rrf.append((d, i, s))
    ordered = sorted(rrf, key=lambda x: (-x[2], x[1]))[:stage1_k]
    idx1 = [x[1] for x in ordered]
    md = dense[idx1]
    mu = md.mean()
    sd = md.std(ddof=0)
    z = (md - mu) / (sd if sd else 1.0)

    def p(r):
        return 20.0 / (19.0 + r) if 1 <= r <= 100 else 0.0

    s2 = [z[j] + p(e5.get(docs[idx1[j]], 0)) + p(bm.get(docs[idx1[j]], 0)) for j in range(len(idx1))]
    o2 = sorted(range(len(idx1)), key=lambda j: (-s2[j], j))[:k]
    idx2 = [idx1[j] for j in o2]
    # Restore original top-100 index order for final scoring.
    idx2 = sorted(idx2)
    md2 = dense[idx2]
    mr2 = np.asarray(row["rerank"], dtype=float)[idx2]
    zd = (md2 - md2.mean()) / (md2.std(ddof=0) if md2.std(ddof=0) else 1.0)
    zr = (mr2 - mr2.mean()) / (mr2.std(ddof=0) if mr2.std(ddof=0) else 1.0)
    fused = [zd[j] + zr[j] + p(e5.get(docs[idx2[j]], 0)) for j in range(len(idx2))]
    # tie break stable at top-100 index order
    order = sorted(range(len(idx2)), key=lambda j: (-fused[j], idx2[j]))
    return [docs[idx2[j]] for j in order]


def main():
    sel = load_gz("two_stage_selection_20261215.json.gz")
    dec = load_gz("two_stage_decomposition_20261215.json.gz")

    # Constants and support function.
    check(sel["constants"] == {"stage1_k": 25, "k": 15, "rrf_k": 60}, "constants stage1=25, k=15, rrf=60")
    check(abs(support(1) - 1.0) < 1e-15, "P(1)=1")
    check(abs(support(19) - 20.0 / 38.0) < 1e-15, "P(19)=20/38")
    check(abs(support(100) - 20.0 / 119.0) < 1e-15, "P(100)=20/119")
    check(support(101) == 0.0 and support(0) == 0.0, "P out of range is zero")

    # Headline table: the stated user table is the average of BGE and Qwen.
    avg = sel["reranker_average"]["datasets"]
    targets = {
        "fiqa": (0.48785, 0.49297, 956, 61, 63),
        "nfcorpus": (0.40626, 0.40576, 1225, 109, 112),
        "scifact": (0.77269, 0.77521, 313, 7, 2),
    }
    for ds, (b, t, n, g, l) in targets.items():
        c = avg[ds]
        check(abs(c["baseline_ndcg"] - b) < 6e-5, f"{ds} baseline target")
        check(abs(c["two_stage_ndcg"] - t) < 6e-5, f"{ds} two-stage target")
        check(c["counts"]["two_stage_relevant"] == n, f"{ds} relevant count")
        check(c["counts"]["gained"] == g and c["counts"]["lost"] == l, f"{ds} gained/lost")
    check(abs(avg_macro(sel)["baseline_ndcg"] - 0.55560) < 6e-5, "macro baseline")
    check(abs(avg_macro(sel)["two_stage_ndcg"] - 0.55798) < 6e-5, "macro two-stage")
    outcomes = sel["query_outcomes_two_reranker_average"]
    check((outcomes["improved"], outcomes["degraded"], outcomes["unchanged"]) == (150, 212, 909),
          "query outcomes 150/212/909")
    check(outcomes["same_relevant_set_queries"] == 1032, "same relevant set count 1032")
    check(abs(outcomes["same_relevant_set_contribution_to_macro"] + 0.002124686748177143) < 1e-12,
          "same relevant set contribution -0.00212")

    # BGE/Qwen are distinct and the table is their average.
    bge = sel["datasets"]["fiqa"]["bge"]
    qwen = sel["datasets"]["fiqa"]["qwen"]
    check(abs(bge["baseline"]["mean"] - 0.488542) < 6e-5, "FiQA BGE baseline")
    check(abs(bge["two_stage"]["mean"] - 0.495598) < 6e-5, "FiQA BGE two-stage")
    check(abs(qwen["baseline"]["mean"] - 0.487149) < 6e-5, "FiQA Qwen baseline")
    check(abs(qwen["two_stage"]["mean"] - 0.490333) < 6e-5, "FiQA Qwen two-stage")
    check(abs((bge["two_stage"]["mean"] + qwen["two_stage"]["mean"]) / 2 - 0.49297) < 6e-5,
          "FiQA two-stage is average of rerankers")

    # Examples from the user's description.
    ex = sel["examples"]
    check("9556" in ex and "4188" in ex, "examples 9556/4188 present")
    check(all(v == 0 for v in ex["9556"]["bge"]["baseline_ranks"].values()),
          "9556 missed by BGE baseline")
    check(all(v == 0 for v in ex["9556"]["qwen"]["baseline_ranks"].values()),
          "9556 missed by Qwen baseline")
    check(ex["9556"]["bge"]["two_stage_ranks"]["37040"] == 1, "9556 BGE two-stage rank 1")
    check(ex["9556"]["qwen"]["two_stage_ranks"]["37040"] == 1, "9556 Qwen two-stage rank 1")
    check(ex["4188"]["bge"]["baseline_ranks"]["468108"] == 7, "4188 BGE baseline rank 7")
    check(ex["4188"]["qwen"]["baseline_ranks"]["468108"] == 8, "4188 Qwen baseline rank 8")
    check(ex["4188"]["bge"]["two_stage_ranks"]["468108"] == 11, "4188 BGE two-stage rank 11")
    check(ex["4188"]["qwen"]["two_stage_ranks"]["468108"] == 14, "4188 Qwen two-stage rank 14")

    # Independent protocol recomputation on two primary queries.
    primary = all_primary()
    for ds in ("fiqa", "nfcorpus", "scifact"):
        rows = primary[f"{ds}::bge"]["queries"]
        for qid in sorted(rows)[:2]:
            row = rows[qid]
            naive = naive_pool_protocol(row)
            got = final_order(row, two_stage_indices(row))
            check(naive == got, f"{ds}/{qid} independent final order")
            # Stage-1 membership: top 25 RRF over the mxbai top-100.
            docs = [str(d) for d in row["docs"]]
            e5 = {str(d): int(r) for d, r in row["e5rank"].items()}
            bm = {str(d): int(r) for d, r in row["bmrank"].items()}
            s1 = []
            for i, d in enumerate(docs):
                s = 1.0 / (60.0 + i + 1)
                if d in e5:
                    s += 1.0 / (60.0 + e5[d])
                if d in bm:
                    s += 1.0 / (60.0 + bm[d])
                s1.append((i, s))
            want = sorted(s1, key=lambda x: (-x[1], x[0]))[:25]
            pool25 = two_stage_indices  # use stage-1 helper indirectly
            from two_stage_selector import stage1_indices
            check(stage1_indices(row) == [i for i, _ in want], f"{ds}/{qid} independent stage-1 top25")
            # Baseline is plain two-way RRF top-15.
            s2 = []
            for i, d in enumerate(docs):
                s = 1.0 / (60.0 + i + 1)
                if d in e5:
                    s += 1.0 / (60.0 + e5[d])
                s2.append((i, s))
            want2 = [i for i, _ in sorted(s2, key=lambda x: (-x[1], x[0]))[:15]]
            check(baseline_indices(row) == want2, f"{ds}/{qid} independent baseline top15")
            check(ndcg10(naive, row["rel"]) >= 0.0 and len(got) == 15, f"{ds}/{qid} final pool size/ndcg")

    # E1 decomposition values, identity, and examples.
    dm = dec["reranker_average"]["macro"]
    check(abs(dm["new"] - 0.01017) < 6e-5, "decomposition new +.01017")
    check(abs(dm["removed"] + 0.00396) < 6e-5, "decomposition removed -.00396")
    check(abs(dm["shared"] + 0.00383) < 6e-5, "decomposition shared -.00383")
    check(abs(dm["total"] - 0.00238) < 6e-5, "decomposition total +.00238")
    check(abs(dm["total"] - (dm["new"] + dm["removed"] + dm["shared"])) < 1e-12, "macro decomposition identity")
    for ds, v in {"fiqa": -0.00473, "nfcorpus": -0.00442, "scifact": -0.00233}.items():
        got = dec["reranker_average"][ds]["shared"]
        check(abs(got - v) < 6e-5, f"{ds} shared contribution {v}")
    check(dec["identity"]["failures"] == 0, "no per-query decomposition failures")
    check(dec["identity"]["checked_queries"] == 2542, "2542 reranker-query cells checked")
    check(dec["identity"]["max_abs_error"] < 1e-12, "decomposition max abs error <1e-12")
    check((dec["query_outcomes"]["improved"], dec["query_outcomes"]["degraded"],
           dec["query_outcomes"]["unchanged"]) == (150, 212, 909),
          "decomposition query outcomes")
    check(dec["same_relevant_set"]["queries"] == 1032, "decomposition same relevant set 1032")
    check(abs(dec["same_relevant_set"]["contribution_to_macro_average"] + 0.002124686748177143) < 1e-12,
          "decomposition same-relevant contribution")

    # Fresh decomposition on a sample must match the stored per-query row.
    for ds in ("fiqa", "nfcorpus", "scifact"):
        rows = primary[f"{ds}::bge"]["queries"]
        for qid in sorted(rows)[:2]:
            fresh = decompose(rows[qid])
            stored = dec["per_dataset"][ds]["bge"]["per_query"][qid]
            check(abs(fresh["total"] - stored["total"]) < 1e-12,
                  f"{ds}/{qid} stored decomposition total")
            check(abs(fresh["identity_error"]) < 1e-12, f"{ds}/{qid} fresh identity")
            check(fresh["new"] + fresh["removed"] + fresh["shared"] == fresh["total"],
                  f"{ds}/{qid} exact arithmetic identity")

    print(f"CHECKS={CHECKS} FAILURES={FAILURES}")
    return 1 if FAILURES else 0


def avg_macro(sel):
    return sel["reranker_average"]["macro"]


if __name__ == "__main__":
    raise SystemExit(main())
