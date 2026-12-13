#!/usr/bin/env python
"""Rank-only tail statistics for the candidate-width P0 replay.

The frozen P0 artifact stores rankings, not raw CE scores at K=100.  These
statistics avoid raw-score comparability issues and measure how often an
unjudged candidate blocks the first relevant document.
"""
import gzip
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "results/analysis/candidate_width_p0_full_v2_20261213.json.gz"
OUT = ROOT / "results/analysis/p0_tail_rank_stats_20261213.json"
WIDTHS = ("30", "100")
ARMS = ("fusion_tuned", "bge_tuned", "bge_zero")


def main():
    data = json.load(gzip.open(SRC, "rt"))
    rows = data["rows"]
    result = {"source": str(SRC.relative_to(ROOT)).replace("\\", "/"),
              "questions": len(rows),
              "definition": {
                  "p_any_unjudged_before_first_relevant":
                      "fraction of queries where at least one unjudged candidate "
                      "is ranked above the first judged-relevant candidate",
                  "mean_unjudged_before_first_relevant":
                      "mean number of unjudged candidates above the first relevant",
                  "mean_unjudged_top10": "mean unjudged documents in the top 10",
              },
              "arms": {}}
    for width in WIDTHS:
        arms = {}
        for arm in ARMS:
            cells = []
            for r in rows:
                ranking = r["widths"][width]["rankings"][arm][:int(width)]
                gold = set(r["gold"])
                rel_pos = [i for i, d in enumerate(ranking) if d in gold]
                if not rel_pos:
                    continue
                first_rel = rel_pos[0]
                unj_pos = [i for i, d in enumerate(ranking[:first_rel]) if d not in gold]
                top10 = ranking[:10]
                cells.append({
                    "domain": r["domain"],
                    "hit": 1.0 if unj_pos else 0.0,
                    "n_before": float(len(unj_pos)),
                    "top10_unj": float(sum(d not in gold for d in top10)),
                    "top10_rel": float(sum(d in gold for d in top10)),
                })
            def mean(field):
                return float(sum(c[field] for c in cells) / len(cells))
            by_domain = defaultdict(list)
            for c in cells:
                by_domain[c["domain"]].append(c["hit"])
            arms[arm] = {
                "queries_used": len(cells),
                "p_any_unjudged_before_first_relevant": mean("hit"),
                "p_domain_macro": float(sum(sum(v) / len(v) for v in by_domain.values())
                                        / len(by_domain)),
                "mean_unjudged_before_first_relevant": mean("n_before"),
                "mean_unjudged_top10": mean("top10_unj"),
                "mean_relevant_top10": mean("top10_rel"),
            }
        result["arms"][width] = arms

    # Paired top-1 blocking on the queries that have a relevant document at both depths.
    common = {}
    for arm in ARMS:
        cells30, cells100 = {}, {}
        for r in rows:
            gold = set(r["gold"])
            for width, out in (("30", cells30), ("100", cells100)):
                ranking = r["widths"][width]["rankings"][arm][:int(width)]
                rel = [i for i, d in enumerate(ranking) if d in gold]
                if not rel:
                    continue
                out[(r["domain"], r["qid"])] = bool(
                    any(d not in gold for d in ranking[:rel[0]]))
        keys = sorted(set(cells30) & set(cells100))
        common[arm] = {
            "queries": len(keys),
            "k30": float(sum(cells30[k] for k in keys) / len(keys)),
            "k100": float(sum(cells100[k] for k in keys) / len(keys)),
            "delta": float(sum(cells100[k] - cells30[k] for k in keys) / len(keys)),
        }
    result["paired_top1_blocking"] = common
    OUT.write_text(json.dumps(result, indent=2, sort_keys=True))
    print(json.dumps(result, indent=2, sort_keys=True))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
