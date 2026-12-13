"""Competition diagnostics for relevant documents outside the dense top-30.

For each RETECO query the dense top-30 is the shallow pool and dense ranks
31-100 are the deep pool.  We compare tuned-BGE scores of deep relevant
documents against shallow non-gold documents, measure how often the deep
document would clear the shallow 10th-place score, and check whether the full
100-document fusion ranking actually admits it.  Unjudged is not negative; the
report labels the comparison accordingly.
"""
from __future__ import annotations

import argparse
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def load(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def rank(values):
    return np.argsort(-np.asarray(values, dtype=float), kind="stable")


def ndcg(ranking, gold, cut=10):
    hits = [1.0 if d in gold else 0.0 for d in ranking[:cut]]
    dcg = sum(h / np.log2(i + 2) for i, h in enumerate(hits))
    ideal = sum(1.0 / np.log2(i + 2) for i in range(min(len(gold), cut)))
    return dcg / ideal if ideal else 0.0


def z(values):
    values = np.asarray(values, dtype=float)
    std = values.std(ddof=0)
    return (values - values.mean()) / (std if std else 1.0)


def bootstrap(values, draws=4000, seed=17):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) < 2:
        return None
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(draws, len(values)))
    means = values[idx].mean(axis=1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--p0", type=Path, default=Path("results/analysis/candidate_width_p0_full_v2_20261213.json.gz"))
    ap.add_argument("--crossfit", type=Path, default=Path("D:/RETECO/experiments/native-crossfit-20261203"))
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.out.exists():
        raise SystemExit("Use a fresh output")

    p0 = load(args.p0)
    gold_by_qid = {str(r["qid"]): set(r["gold"]) for r in p0["rows"]}
    domain_by_qid = {str(r["qid"]): r["domain"] for r in p0["rows"]}

    records = []
    for fold in range(3):
        retrieval = load(args.crossfit / f"fold{fold}" / "held-retrieval.json.gz")
        scores = load(Path("results/analysis") / f"native_crossfit_fold{fold}_tuned_scores_20261203.json.gz")
        by_qid = {str(r["qid"]): r for r in scores["rows"]}
        for rr in retrieval["rows"]:
            qid = str(rr["qid"])
            sr = by_qid[qid]
            if [str(d) for d in rr["docs"]] != [str(d) for d in sr["docs"]]:
                raise SystemExit(f"alignment mismatch {qid}")
            records.append({
                "qid": qid,
                "domain": domain_by_qid.get(qid, rr["domain"]),
                "docs": [str(d) for d in rr["docs"]],
                "dense": np.asarray(rr["dense"], dtype=float),
                "bge": np.asarray([d["score"] for d in sr["documents"]], dtype=float),
                "gold": gold_by_qid.get(qid, set()),
            })
    if len(records) != 1211:
        raise SystemExit(f"expected 1211 rows, got {len(records)}")

    per_query = []
    pair_win = []
    flat_win = []
    for rec in records:
        docs, bge, gold = rec["docs"], rec["bge"], rec["gold"]
        shallow, deep = docs[:30], docs[30:]
        deep_pos = [d for d in deep if d in gold]
        shallow_pos = [d for d in shallow if d in gold]
        shallow_non_gold = [d for d in shallow if d not in gold]
        if not deep_pos:
            continue
        s_deep = [bge[docs.index(d)] for d in deep_pos]
        s_non = [bge[docs.index(d)] for d in shallow_non_gold]
        s_pos = [bge[docs.index(d)] for d in shallow_pos]
        wins = np.asarray([[1.0 if a > b else 0.5 if a == b else 0.0 for b in s_non] for a in s_deep]) if s_non else np.asarray([])
        qwin = float(wins.mean()) if wins.size else None
        pwin_rel = float(np.mean([[1.0 if a > b else 0.5 if a == b else 0.0 for b in s_pos] for a in s_deep])) if s_pos else None
        flat_win.extend(wins.reshape(-1).tolist())
        pair_win.append(qwin)

        boundary = float(np.sort(bge[:30])[::-1][9]) if len(shallow) >= 10 else 0.0
        over_boundary = float(np.mean([s > boundary for s in s_deep]))
        fusion100 = z(rec["dense"]) + z(bge)
        rank100 = [docs[i] for i in rank(fusion100)]
        fusion30 = z(rec["dense"][:30]) + z(bge[:30])
        rank30 = [docs[i] for i in rank(fusion30)]
        entry = float(np.mean([d in rank100[:10] for d in deep_pos]))
        pos_in_30 = sum(1 for d in rank30[:10] if d in gold)
        pos_in_100 = sum(1 for d in rank100[:10] if d in gold)
        deep_entered = sum(1 for d in rank100[:10] if d in deep_pos)
        unjudged_entered = sum(1 for d in rank100[:10] if d not in gold)
        per_query.append({
            "qid": rec["qid"], "domain": rec["domain"],
            "deep_positive": len(deep_pos),
            "deep_mean_score": float(np.mean(s_deep)),
            "shallow_non_gold_mean": float(np.mean(s_non)) if s_non else None,
            "shallow_positive_mean": float(np.mean(s_pos)) if s_pos else None,
            "p_win_non_gold": qwin, "p_win_relevant": pwin_rel,
            "p_over_shallow_boundary": over_boundary,
            "entry_rate": entry,
            "deep_entered_top10": deep_entered,
            "unjudged_top10": unjudged_entered,
            "ndcg30": ndcg(rank30, gold), "ndcg100": ndcg(rank100, gold),
            "positive_top10_30": pos_in_30, "positive_top10_100": pos_in_100,
            "displaced_positive": max(0, pos_in_30 - pos_in_100),
            "deep_non_gold_entry": sum(
                1 for d in rank100[:10] if d in deep and d not in gold
            ),
        })

    def macro(key):
        by = defaultdict(list)
        for r in per_query:
            if r[key] is not None:
                by[r["domain"]].append(r[key])
        return float(np.mean([np.mean(v) for v in by.values()])) if by else None

    result = {
        "queries_total": len(records),
        "queries_with_deep_positive": len(per_query),
        "deep_relevant_total": int(sum(r["deep_positive"] for r in per_query)),
        "domain_macro": {
            k: macro(k) for k in (
                "p_win_non_gold", "p_win_relevant", "p_over_shallow_boundary",
                "entry_rate", "deep_entered_top10", "unjudged_top10",
                "ndcg30", "ndcg100", "displaced_positive", "deep_non_gold_entry",
            )
        },
        "query_mean": {
            k: float(np.mean([r[k] for r in per_query if r[k] is not None])) for k in (
                "p_win_non_gold", "p_win_relevant", "p_over_shallow_boundary",
                "entry_rate", "deep_entered_top10", "unjudged_top10",
                "ndcg30", "ndcg100", "displaced_positive", "deep_non_gold_entry",
            )
        },
        "pair_weighted_p_win": float(np.mean(flat_win)) if flat_win else None,
        "p_win_query_ci": bootstrap(pair_win),
        "entry_query_ci": bootstrap([r["entry_rate"] for r in per_query]),
        "by_domain": {
            dom: {
                k: float(np.mean([r[k] for r in per_query if r["domain"] == dom and r[k] is not None]))
                for k in ("p_win_non_gold", "p_win_relevant", "p_over_shallow_boundary", "entry_rate", "deep_entered_top10", "unjudged_top10", "ndcg30", "ndcg100", "displaced_positive")
            }
            for dom in sorted(set(r["domain"] for r in per_query))
        },
        "pairs": len(flat_win),
        "totals": {
            "deep_positive_entered_top10": int(sum(r["deep_entered_top10"] for r in per_query)),
            "queries_with_any_deep_entry": int(sum(1 for r in per_query if r["deep_entered_top10"] > 0)),
            "deep_non_gold_entered_top10": int(sum(r["deep_non_gold_entry"] for r in per_query)),
            "shallow_positive_displaced": int(sum(r["displaced_positive"] for r in per_query)),
            "queries_with_displacement": int(sum(1 for r in per_query if r["displaced_positive"] > 0)),
        },
        "note": "Unjudged shallow documents are not confirmed negatives; p_win_non_gold is a competition diagnostic, not an error rate.",
        "per_query": per_query,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.out, "wt", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, separators=(",", ":"))
    print(json.dumps({k: v for k, v in result.items() if k != "per_query"}, indent=2))


if __name__ == "__main__":
    main()
