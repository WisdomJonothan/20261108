"""Common-query separability decomposition for two first stages and two rerankers.

For every query where both first stages have (a) at least one deep relevant
document in ranks 31--100 and (b) at least one shallow non-gold document in
ranks 1--30, form four win rates by swapping the provenance of the positive
and competitor sets:

  A: mxbai positives, mxbai competitors
  B: mxbai positives, BM25 competitors
  C: BM25 positives, mxbai competitors
  D: BM25 positives, BM25 competitors

The win rate is the fraction of positive/competitor pairs for which the
reranker scores the positive above the competitor.  Ties count 0 by default;
a tie=0.5 variant is also reported.  Effects are averaged over the two
orderings, so they sum to D-A without an interaction term.

This is a diagnostic on existing caches.  It uses no qrels beyond defining
relevant/non-gold documents and does not call a model.
"""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ANALYSIS = ROOT / "results" / "analysis"


def load_rows(name: str) -> dict[str, dict]:
    path = ANALYSIS / f"{name}_20261213.json.gz"
    if not path.exists():
        raise FileNotFoundError(path)
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        data = json.load(stream)
    return {str(row["qid"]): row for row in data["rows"]}


def score_map(row: dict) -> dict[str, float]:
    return {str(d): float(s) for d, s in zip(row["docs"], row["bge"])}


def win_rate(
    positive: list[str], competitor: list[str], scores: dict[str, float], tie: float = 0.0
) -> float:
    p = np.asarray([scores[d] for d in positive], dtype=float)
    c = np.asarray([scores[d] for d in competitor], dtype=float)
    greater = (p[:, None] > c[None, :]).mean()
    equal = (p[:, None] == c[None, :]).mean()
    return float(greater + tie * equal)


def bootstrap(values, draws: int, seed: int) -> dict:
    values = np.asarray(values, dtype=float)
    if len(values) < 2:
        return {"mean": float(values.mean()), "ci95": None}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(draws, len(values)))
    means = values[idx].mean(axis=1)
    return {
        "mean": float(values.mean()),
        "ci95": np.percentile(means, [2.5, 97.5]).tolist(),
    }


def decompose(
    dataset: str,
    reranker: str,
    tie: float,
    draws: int,
    seed: int,
) -> tuple[dict[str, dict], dict[str, dict]]:
    dense_name = "fiqa_untouched" if dataset == "fiqa" else f"{dataset}_official_depth"
    dense = load_rows(dense_name)
    bm25 = load_rows(f"bm25_{dataset}_v2")

    if reranker == "bge":
        dense_scores = dense
        bm25_scores = bm25
    elif reranker == "qwen":
        dense_scores = load_rows(f"qwen_{dataset}")
        bm25_scores = load_rows(f"qwen_bm25_{dataset}")
    else:
        raise ValueError(reranker)

    qids = sorted(set(dense) & set(bm25) & set(dense_scores) & set(bm25_scores))
    per_query: dict[str, dict] = {}
    for qid in qids:
        dr, br = dense[qid], bm25[qid]
        ds, bs = dense_scores[qid], bm25_scores[qid]
        if list(map(str, dr["docs"])) != list(map(str, ds["docs"])):
            raise ValueError(f"dense candidate mismatch {dataset} {qid}")
        if list(map(str, br["docs"])) != list(map(str, bs["docs"])):
            raise ValueError(f"bm25 candidate mismatch {dataset} {qid}")

        gold = {str(d) for d, grade in br["rel"].items() if float(grade) > 0}
        d_docs = list(map(str, dr["docs"]))
        b_docs = list(map(str, br["docs"]))
        dp = [d for d in d_docs[30:100] if d in gold]
        dn = [d for d in d_docs[:30] if d not in gold]
        bp = [d for d in b_docs[30:100] if d in gold]
        bn = [d for d in b_docs[:30] if d not in gold]
        if not (dp and dn and bp and bn):
            continue

        # Dense scores win on overlapping documents, matching the review's
        # shared-score convention.
        scores = score_map(bs)
        scores.update(score_map(ds))
        a = win_rate(dp, dn, scores, tie)
        b = win_rate(dp, bn, scores, tie)
        c = win_rate(bp, dn, scores, tie)
        d = win_rate(bp, bn, scores, tie)
        per_query[qid] = {
            "A": a,
            "B": b,
            "C": c,
            "D": d,
            "total": d - a,
            "positive_effect": ((c - a) + (d - b)) / 2.0,
            "competitor_effect": ((b - a) + (d - c)) / 2.0,
            "interaction": d - c - b + a,
        }
    summary = {
        "n_common": len(per_query),
        "tie": tie,
    }
    return per_query, summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=ANALYSIS / "separability_common_20261214.json")
    ap.add_argument("--draws", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--datasets", nargs="+", default=["fiqa", "nfcorpus", "scifact"])
    args = ap.parse_args()

    payload: dict = {
        "metric": "pairwise win rate: reranker positive > shallow non-gold",
        "definition": {
            "positive": "rank 31--100 in the first-stage list and gold",
            "competitor": "rank 1--30 in the first-stage list and not gold",
            "common_query": "both first stages have non-empty positive and competitor sets",
            "effects": "positive=(C-A+D-B)/2, competitor=(B-A+D-C)/2, total=D-A",
        },
        "draws": args.draws,
        "seed": args.seed,
        "datasets": {},
    }
    for dataset in args.datasets:
        ds: dict = {"models": {}}
        for reranker in ("bge", "qwen"):
            per_query, _ = decompose(dataset, reranker, 0.0, args.draws, args.seed)
            keys = ["A", "B", "C", "D", "positive_effect", "competitor_effect", "total"]
            summary = {
                key: bootstrap([r[key] for r in per_query.values()], args.draws, args.seed)
                for key in keys
            }
            # Tie-robustness check (not used for the main table).
            per_query_tie, _ = decompose(dataset, reranker, 0.5, args.draws, args.seed)
            tie_summary = {
                "positive_effect": bootstrap(
                    [r["positive_effect"] for r in per_query_tie.values()],
                    args.draws,
                    args.seed,
                ),
                "competitor_effect": bootstrap(
                    [r["competitor_effect"] for r in per_query_tie.values()],
                    args.draws,
                    args.seed,
                ),
            }
            ds["models"][reranker] = {
                "n_common": len(per_query),
                "summary": summary,
                "tie_half_summary": tie_summary,
                "per_query": per_query,
            }

        common = sorted(
            set(ds["models"]["bge"]["per_query"]) & set(ds["models"]["qwen"]["per_query"])
        )
        ds["n_common_both_rerankers"] = len(common)
        ds["qwen_minus_bge"] = {
            key: bootstrap(
                [
                    ds["models"]["qwen"]["per_query"][q][key]
                    - ds["models"]["bge"]["per_query"][q][key]
                    for q in common
                ],
                args.draws,
                args.seed,
            )
            for key in ("positive_effect", "competitor_effect", "total")
        }
        payload["datasets"][dataset] = ds
        print(
            dataset,
            "bge_n",
            ds["models"]["bge"]["n_common"],
            "qwen_n",
            ds["models"]["qwen"]["n_common"],
            "both",
            len(common),
            flush=True,
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
