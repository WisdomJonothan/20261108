"""E4: why do shared relevant documents lose top-10 rank under two-stage selection?

For each query we compare the standard two-way RRF top-15 baseline with the
fixed-budget two-stage top-15 selection under the same final fusion.  We
identify shared relevant documents that leave the top-10 and the top-10
entrants that cross above them.  Entrants are classified as

* new relevant: newly selected document with a positive qrel;
* new explicit non-relevant: newly selected document judged 0 (none of the
  three official test qrels has explicit zeros; the count is kept as zero);
* new unjudged: newly selected document absent from the test qrels (it may be
  relevant or irrelevant; E5 investigates this separately);
* shared promoted: document already in the baseline pool but ranked outside
  the baseline top-10.

A separate normalization flag compares the actual pool-z ranking with the
fixed top-100 score ranking on the *same* two-stage pool.  Shared documents
that are top-10 under fixed scores but outside the top-10 under pool-z are
flagged as normalization-induced.

Run:
    python scripts/shared_ranking_causes.py
"""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from depth_analysis_common import dcg, ndcg10
from selection_calibration import all_primary
from selection_common import bootstrap
from two_stage_selector import (
    DATASETS,
    RERANKERS,
    baseline_indices,
    final_order,
    two_stage_indices,
)

USER_CAUSES_HEADLINE = {
    "note": "Official test qrels contain only positive grades, so judged non-relevant and unjudged cannot be separated without additional annotation; E5 handles that question.",
}


def _discount(rank: int) -> float:
    return 1.0 / float(np.log2(rank + 1)) if 0 < rank <= 10 else 0.0


def _top10_set(order):
    return {str(d) for d in order[:10]}


def _ranks(order):
    return {str(d): i + 1 for i, d in enumerate(order)}


def analyze_query(row):
    base_pool = baseline_indices(row)
    ts_pool = two_stage_indices(row)
    base_order = final_order(row, base_pool)
    ts_order = final_order(row, ts_pool)
    base_fix = final_order  # alias for clarity
    # Fixed top-100 scoring on the two-stage pool (same final fusion formula,
    # statistics estimated on all mxbai top-100 documents).
    from two_stage_axes import rank_variant
    ts_fixed = rank_variant(row, ts_pool, "fixed100_z")
    base_fixed = rank_variant(row, base_pool, "fixed100_z")
    docs = [str(d) for d in row["docs"]]
    rel = {str(d): int(g) for d, g in row["rel"].items()}
    ideal = sorted(rel.values(), reverse=True)[:10]
    idcg = dcg(ideal)

    rb = _ranks(base_order)
    rt = _ranks(ts_order)
    rtf = _ranks(ts_fixed)
    rbf = _ranks(base_fixed)
    base_pool_set = {docs[i] for i in base_pool}
    ts_pool_set = {docs[i] for i in ts_pool}
    base_rel = {d for d in base_pool_set if rel.get(d, 0) > 0}
    ts_rel = {d for d in ts_pool_set if rel.get(d, 0) > 0}
    shared_rel = sorted(base_rel & ts_rel)
    base10 = _top10_set(base_order)
    ts10 = _top10_set(ts_order)
    entrants = sorted(ts10 - base10)
    leavers = sorted(base10 - ts10)

    # Entrant taxonomy.
    entrant_info = {}
    for d in entrants:
        if d in ts_pool_set and d not in base_pool_set:
            member = "new"
        else:
            member = "shared"
        if rel.get(d, 0) > 0:
            qclass = "relevant"
        elif d in rel:
            qclass = "explicit_nonrelevant"
        else:
            qclass = "unjudged"
        entrant_info[d] = {
            "membership": member,
            "qrel_class": qclass,
            "base_rank": int(rb.get(d, 0)),
            "two_stage_rank": int(rt.get(d, 0)),
            "base_pool": d in base_pool_set,
            "two_stage_pool": d in ts_pool_set,
        }

    # Shared relevant documents leaving the top-10 and/or changing rank.
    shared_rows = []
    for d in shared_rel:
        g = int(rel[d])
        b_contrib = g * _discount(int(rb.get(d, 0))) / idcg if idcg else 0.0
        t_contrib = g * _discount(int(rt.get(d, 0))) / idcg if idcg else 0.0
        delta = t_contrib - b_contrib
        base10_flag = d in base10
        ts10_flag = d in ts10
        # Entrants above this shared doc in the two-stage final ranking.
        above = [e for e in entrants if rt.get(e, 10**9) < rt.get(d, 10**9)]
        flags = {
            "new_relevant": any(entrant_info[e]["membership"] == "new" and entrant_info[e]["qrel_class"] == "relevant" for e in above),
            "new_explicit_nonrelevant": any(entrant_info[e]["membership"] == "new" and entrant_info[e]["qrel_class"] == "explicit_nonrelevant" for e in above),
            "new_unjudged": any(entrant_info[e]["membership"] == "new" and entrant_info[e]["qrel_class"] == "unjudged" for e in above),
            "shared_promoted": any(entrant_info[e]["membership"] == "shared" for e in above),
        }
        above_details = []
        for e in above:
            above_details.append({
                "doc": e,
                **entrant_info[e],
                "base_rank": int(rb.get(e, 0)),
                "two_stage_rank": int(rt.get(e, 0)),
            })
        # Did this doc leave the top-10, and would fixed100 scoring on the
        # same two-stage pool have kept it in the top-10?
        left_top10 = base10_flag and not ts10_flag
        fixed_keeps_top10 = bool(rtf.get(d, 10**9) <= 10)
        fixed_base_keeps_top10 = bool(rbf.get(d, 10**9) <= 10)
        priority = "none"
        if left_top10:
            if flags["new_relevant"]:
                priority = "new_relevant"
            elif flags["new_explicit_nonrelevant"]:
                priority = "new_explicit_nonrelevant"
            elif flags["new_unjudged"]:
                priority = "new_unjudged"
            elif flags["shared_promoted"]:
                priority = "shared_promoted"
            else:
                priority = "normalization_or_other"
        shared_rows.append({
            "doc": d,
            "grade": g,
            "base_rank": int(rb.get(d, 0)),
            "two_stage_rank": int(rt.get(d, 0)),
            "fixed100_two_stage_rank": int(rtf.get(d, 0)),
            "fixed100_base_rank": int(rbf.get(d, 0)),
            "base_contrib": float(b_contrib),
            "two_stage_contrib": float(t_contrib),
            "change_contrib": float(delta),
            "left_top10": bool(left_top10),
            "fixed100_keeps_top10": fixed_keeps_top10,
            "normalization_induced_drop": bool(left_top10 and fixed_keeps_top10),
            "flags": flags,
            "primary_cause": priority,
            "above_entrants": above_details,
        })

    # Entrants that entered top-10; class totals.
    entrant_counts = {
        "new_relevant": 0,
        "new_explicit_nonrelevant": 0,
        "new_unjudged": 0,
        "shared_promoted": 0,
    }
    for d, e in entrant_info.items():
        if e["membership"] == "new" and e["qrel_class"] == "relevant":
            entrant_counts["new_relevant"] += 1
        elif e["membership"] == "new" and e["qrel_class"] == "explicit_nonrelevant":
            entrant_counts["new_explicit_nonrelevant"] += 1
        elif e["membership"] == "new" and e["qrel_class"] == "unjudged":
            entrant_counts["new_unjudged"] += 1
        elif e["membership"] == "shared":
            entrant_counts["shared_promoted"] += 1

    leaver_rows = [r for r in shared_rows if r["left_top10"]]
    # nDCG loss of shared relevant docs; the total shared contribution is the
    # E1 "shared" term (all rank changes including within-top-10 movement).
    shared_contrib_total = float(sum(r["change_contrib"] for r in shared_rows))
    dropped_loss = float(sum(max(0.0, -r["change_contrib"]) for r in leaver_rows))
    norm_drop_loss = float(sum(max(0.0, -r["change_contrib"]) for r in leaver_rows if r["normalization_induced_drop"]))
    by_cause = {}
    for cause in ("new_relevant", "new_explicit_nonrelevant", "new_unjudged", "shared_promoted", "normalization_or_other"):
        rows = [r for r in leaver_rows if r["primary_cause"] == cause]
        by_cause[cause] = {
            "count": len(rows),
            "nDCG_loss": float(sum(max(0.0, -r["change_contrib"]) for r in rows)),
            "queries": len({r["doc"] for r in rows}),
        }
    # Note: the loss rows above are per-query documents; aggregate counts are
    # computed by the caller.
    return {
        "base_top10_ndcg": float(ndcg10(base_order, rel)),
        "two_stage_top10_ndcg": float(ndcg10(ts_order, rel)),
        "shared_relevant_docs": len(shared_rel),
        "shared_contrib_total": shared_contrib_total,
        "shared_dropped_top10_docs": len(leaver_rows),
        "shared_dropped_top10_ndcg_loss": dropped_loss,
        "normalization_induced_dropped_docs": int(sum(1 for r in leaver_rows if r["normalization_induced_drop"])),
        "normalization_induced_ndcg_loss": norm_drop_loss,
        "leavers": leaver_rows,
        "entrants": entrant_info,
        "entrant_counts": entrant_counts,
        "by_primary_cause": by_cause,
        "shared": shared_rows,
    }


def _agg(values):
    values = np.asarray(values, dtype=float)
    return float(values.mean()) if values.size else 0.0


def compute(primary, draws=4000):
    out = {
        "protocol": {
            "baseline": "two-way RRF top-15",
            "two_stage": "three-way RRF top-25 -> stage-2 fusion top-15",
            "metric": "nDCG@10 with full official qrels",
            "test_qrels": "only positive grades are present in all three official test qrels; explicit-zero category is therefore empty",
            "candidate_entry_definition": "top-10 entrants in two-stage minus top-10 of baseline; new means in two-stage pool but not baseline pool",
            "normalization_check": "fixed100_z on the same two-stage pool vs actual pool_z; top-10 under fixed100 but not pool_z is flagged normalization-induced",
            "note": USER_CAUSES_HEADLINE,
        },
        "datasets": {},
        "reranker_average": {},
        "macro": {},
        "examples": {},
    }
    allq = {}
    for ds in DATASETS:
        out["datasets"][ds] = {}
        for rr in RERANKERS:
            rows = primary[f"{ds}::{rr}"]["queries"]
            per_query = {}
            sums = {
                "shared_contrib_total": [],
                "shared_dropped_top10_docs": [],
                "shared_dropped_top10_ndcg_loss": [],
                "normalization_induced_dropped_docs": [],
                "normalization_induced_ndcg_loss": [],
                "shared_relevant_docs": [],
                "base_top10_ndcg": [],
                "two_stage_top10_ndcg": [],
            }
            cause_counts = {
                "new_relevant": {"count": 0, "nDCG_loss_values": []},
                "new_explicit_nonrelevant": {"count": 0, "nDCG_loss_values": []},
                "new_unjudged": {"count": 0, "nDCG_loss_values": []},
                "shared_promoted": {"count": 0, "nDCG_loss_values": []},
                "normalization_or_other": {"count": 0, "nDCG_loss_values": []},
            }
            entrant_totals = {"new_relevant": 0, "new_explicit_nonrelevant": 0, "new_unjudged": 0, "shared_promoted": 0}
            multi = {"leavers": 0, "multi_cause": 0, "normalization_and_new": 0}
            for qid in sorted(rows):
                a = analyze_query(rows[qid])
                a["qid"] = str(qid)
                per_query[str(qid)] = a
                for k in sums:
                    sums[k].append(a[k])
                for e, n in a["entrant_counts"].items():
                    entrant_totals[e] += n
                for r in a["leavers"]:
                    flags = [f for f, ok in r["flags"].items() if ok]
                    multi["leavers"] += 1
                    if len(flags) > 1:
                        multi["multi_cause"] += 1
                    if r["normalization_induced_drop"] and (r["flags"]["new_relevant"] or r["flags"]["new_explicit_nonrelevant"] or r["flags"]["new_unjudged"]):
                        multi["normalization_and_new"] += 1
                    c = r["primary_cause"]
                    cause_counts[c]["count"] += 1
                    cause_counts[c]["nDCG_loss_values"].append(max(0.0, -r["change_contrib"]))
            out["datasets"][ds][rr] = {
                "queries": len(rows),
                "means": {k: _agg(v) for k, v in sums.items()},
                "totals": {
                    "shared_dropped_top10_docs": int(sum(sums["shared_dropped_top10_docs"])),
                    "normalization_induced_dropped_docs": int(sum(sums["normalization_induced_dropped_docs"])),
                },
                "entrant_counts_total": entrant_totals,
                "primary_cause": {
                    c: {
                        "count": int(v["count"]),
                        "total_nDCG_loss": float(np.sum(v["nDCG_loss_values"])),
                        "per_leaver_loss": float(np.mean(v["nDCG_loss_values"])) if v["nDCG_loss_values"] else 0.0,
                        "per_query_loss": float(np.sum(v["nDCG_loss_values"]) / len(rows)) if len(rows) else 0.0,
                    }
                    for c, v in cause_counts.items()
                },
                "multi_cause": multi,
                "bootstrap_shared_contrib": bootstrap(np.asarray(sums["shared_contrib_total"]), draws),
                "bootstrap_dropped_loss": bootstrap(np.asarray(sums["shared_dropped_top10_ndcg_loss"]), draws),
                "per_query": per_query,
            }
            allq.setdefault(ds, {})[rr] = per_query

    # Reranker averages per dataset.
    for ds in DATASETS:
        out["reranker_average"][ds] = {}
        for key in (
            "shared_contrib_total", "shared_dropped_top10_docs", "shared_dropped_top10_ndcg_loss",
            "normalization_induced_dropped_docs", "normalization_induced_ndcg_loss",
            "shared_relevant_docs", "base_top10_ndcg", "two_stage_top10_ndcg",
        ):
            vals = []
            for qid in allq[ds]["bge"]:
                vals.append(float(np.mean([
                    allq[ds][rr][qid][key] for rr in RERANKERS
                ])))
            out["reranker_average"][ds][key] = _agg(vals)
        cause_avg = {}
        for c in ("new_relevant", "new_explicit_nonrelevant", "new_unjudged", "shared_promoted", "normalization_or_other"):
            cnt = sum(out["datasets"][ds][rr]["primary_cause"][c]["count"] for rr in RERANKERS)
            per_leaver = np.mean([
                out["datasets"][ds][rr]["primary_cause"][c]["per_leaver_loss"] for rr in RERANKERS
            ])
            total_loss = np.mean([
                out["datasets"][ds][rr]["primary_cause"][c]["total_nDCG_loss"] for rr in RERANKERS
            ])
            per_query = np.mean([
                out["datasets"][ds][rr]["primary_cause"][c]["per_query_loss"] for rr in RERANKERS
            ])
            cause_avg[c] = {
                "count_bge_plus_qwen": int(cnt),
                "mean_total_nDCG_loss": float(total_loss),
                "mean_per_leaver_loss": float(per_leaver),
                "mean_per_query_loss": float(per_query),
            }
        out["reranker_average"][ds]["primary_cause"] = cause_avg
        entrant_avg = {}
        for c in ("new_relevant", "new_explicit_nonrelevant", "new_unjudged", "shared_promoted"):
            entrant_avg[c] = float(np.mean([out["datasets"][ds][rr]["entrant_counts_total"][c] for rr in RERANKERS]))
        out["reranker_average"][ds]["entrant_counts_mean"] = entrant_avg

    # Macro averages.
    for key in (
        "shared_contrib_total", "shared_dropped_top10_docs", "shared_dropped_top10_ndcg_loss",
        "normalization_induced_dropped_docs", "normalization_induced_ndcg_loss", "shared_relevant_docs",
    ):
        out["macro"][key] = float(np.mean([out["reranker_average"][ds][key] for ds in DATASETS]))
    for c in ("new_relevant", "new_explicit_nonrelevant", "new_unjudged", "shared_promoted", "normalization_or_other"):
        out["macro"].setdefault("primary_cause", {})[c] = {
            "count_bge_plus_qwen": int(sum(out["reranker_average"][ds]["primary_cause"][c]["count_bge_plus_qwen"] for ds in DATASETS)),
            "mean_total_nDCG_loss_per_dataset": float(np.mean([out["reranker_average"][ds]["primary_cause"][c]["mean_total_nDCG_loss"] for ds in DATASETS])),
            "mean_per_query_loss": float(np.mean([out["reranker_average"][ds]["primary_cause"][c]["mean_per_query_loss"] for ds in DATASETS])),
        }
    out["macro"]["normalization_induced_share_of_dropped_loss"] = (
        out["macro"]["normalization_induced_ndcg_loss"] / out["macro"]["shared_dropped_top10_ndcg_loss"]
        if out["macro"]["shared_dropped_top10_ndcg_loss"] else 0.0
    )

    # Small concrete examples: FiQA 4188 (shared relevant) and all queries
    # with the largest shared top-10 loss.
    for ds in DATASETS:
        for rr in RERANKERS:
            for qid in ("4188", "9556"):
                if qid in allq[ds][rr]:
                    out["examples"].setdefault(f"{ds}:{qid}", {})[rr] = allq[ds][rr][qid]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="results/analysis/shared_ranking_causes_20261215.json.gz")
    ap.add_argument("--draws", type=int, default=4000)
    args = ap.parse_args()
    primary = all_primary()
    result = compute(primary, draws=args.draws)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.suffix == ".gz":
        with gzip.open(out, "wt", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False)
    else:
        out.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    print("wrote", out, out.stat().st_size)
    for ds in DATASETS:
        r = result["reranker_average"][ds]
        print(ds, "shared loss", round(r["shared_contrib_total"], 6),
              "dropped docs", round(r["shared_dropped_top10_docs"], 2),
              "norm dropped", round(r["normalization_induced_dropped_docs"], 2),
              "entrants", {k: round(v, 2) for k, v in r["entrant_counts_mean"].items()})
    print("macro", {k: round(v, 6) for k, v in result["macro"].items() if isinstance(v, (int, float))})
    print("causes", result["macro"]["primary_cause"])


if __name__ == "__main__":
    main()
