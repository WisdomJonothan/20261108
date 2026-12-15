#!/usr/bin/env python3
"""Replay BRIGHT depth/weight transfer and normalization decomposition.

The frozen BRIGHT artifacts store three parallel lists per query:
  retrieval.docs[i]        document key
  retrieval.dense.frozen[i]  mxbai score
  tuned_scores.documents[i]  RETECO-tuned BGE score and input_tokens

The two archives are row-aligned.  Do not join documents by filename: some
BRIGHT collections use numeric ids and a few TheoremQA ids carry JSON quotes.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import math
import os
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BRIGHT = Path(os.environ.get("RETECO_BRIGHT", ROOT.parent / "experiments" / "bright-full-pipeline-20261202"))
OUT = Path(os.environ.get("RETECO_BRIGHT_OUT", ROOT / "results" / "analysis" / "bright_depth_weight_transfer_stratified.json.gz"))

DOMAINS = [
    "aops", "biology", "earth_science", "economics", "leetcode", "pony",
    "psychology", "robotics", "stackoverflow", "sustainable_living",
    "theoremqa_questions", "theoremqa_theorems",
]
WIDTHS = [30, 40, 50, 60, 75, 100]
# Global oracle lambda from RETECO TRAIN (z(dense) + lambda * z(ce)).
TRANSFER_WEIGHTS = {30: 1.45, 40: 1.50, 50: 1.70, 60: 1.65, 75: 1.65, 100: 1.80}
RNG = np.random.default_rng(20261213)


def key(value: object) -> str:
    text = unicodedata.normalize("NFC", str(value)).strip().replace('"', "")
    for old, new in (("\u2019", "'"), ("\u2018", "'"), ("\u2013", "-"),
                     ("\u2014", "-"), ("\u2212", "-")):
        text = text.replace(old, new)
    return text


def z(values: np.ndarray) -> np.ndarray:
    spread = values.std()
    return (values - values.mean()) / spread if spread > 0 else values * 0.0


def z_with(values: np.ndarray, reference: np.ndarray) -> np.ndarray:
    spread = reference.std()
    return (values - reference.mean()) / spread if spread > 0 else values * 0.0


def ndcg_at_10(ranking: list[str], gold: set[str]) -> float:
    denominator = sum(1.0 / math.log2(i + 2) for i in range(min(len(gold), 10))) or 1.0
    return sum(1.0 / math.log2(i + 2) for i, doc in enumerate(ranking[:10]) if doc in gold) / denominator


def macro(rows: list[dict], values: list[float]) -> float:
    by_domain: dict[str, list[float]] = {}
    for row, value in zip(rows, values):
        by_domain.setdefault(row["domain"], []).append(value)
    return float(np.mean([np.mean(v) for v in by_domain.values()]))


def paired_ci(rows: list[dict], values: list[float], reference: list[float]) -> list[float]:
    # Resample paired differences within domains. Match macro()'s equal domain weights.
    groups = {}
    for row, v, ref in zip(rows, values, reference, strict=True):
        groups.setdefault(row["domain"], []).append(float(v) - float(ref))
    if not groups:
        raise ValueError("no paired rows")
    rng = np.random.default_rng(20261213)
    draws = np.zeros(2000)
    for name in sorted(groups):
        x = np.asarray(groups[name])
        draws += rng.choice(x, size=(len(draws), len(x)), replace=True).mean(axis=1) / len(groups)
    return [float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))]


def domain_ci(rows: list[dict], values: list[float], reference: list[float]) -> list[float]:
    by_domain: dict[str, list[float]] = {}
    for row, value, ref in zip(rows, values, reference):
        by_domain.setdefault(row["domain"], []).append(value - ref)
    domains = sorted(by_domain)
    means = np.array([np.mean(by_domain[d]) for d in domains], dtype=float)
    draws = np.array([RNG.choice(means, size=len(means), replace=True).mean() for _ in range(2000)])
    return [float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))]


def load_rows() -> list[dict]:
    rows: list[dict] = []
    for domain in DOMAINS:
        retrieval = json.load(gzip.open(
            ROOT / "results" / "analysis" / f"bright_full_pipeline_{domain}_retrieval_20261202.json.gz", "rt"
        ))["rows"]
        tuned = json.load(gzip.open(
            ROOT / "results" / "analysis" / f"bright_full_pipeline_{domain}_tuned_scores_20261202.json.gz", "rt"
        ))["rows"]
        examples = pd.read_parquet(BRIGHT / domain / "examples.private.parquet")
        golds = [set(map(key, row["gold_ids"])) for _, row in examples.iterrows()]
        if not (len(retrieval) == len(tuned) == len(golds)):
            raise SystemExit(f"{domain}: unequal rows {len(retrieval)}/{len(tuned)}/{len(golds)}")
        for ret, ce, gold in zip(retrieval, tuned, golds):
            position = {key(doc): i for i, doc in enumerate(ret["docs"])}
            indices = [position[key(doc)] for doc in ret["pools"]["frozen"]]
            rows.append({
                "domain": domain,
                "qid": key(ret["qid"]),
                "docs": [key(ret["docs"][i]) for i in indices],
                "dense": np.array([ret["dense"]["frozen"][i] for i in indices], dtype=float),
                "bge": np.array([ce["documents"][i]["score"] for i in indices], dtype=float),
                "tokens": np.array([ce["documents"][i]["input_tokens"] for i in indices], dtype=int),
                "gold": gold,
            })
    return rows


def evaluate(rows: list[dict], scorer) -> list[float]:
    values = []
    for row in rows:
        scores = scorer(row)
        order = np.argsort(-scores)[:10]
        values.append(ndcg_at_10([row["docs"][i] for i in order], row["gold"]))
    return values


def main() -> None:
    rows = load_rows()
    result = {
        "dataset": "BRIGHT",
        "questions": len(rows),
        "domains": DOMAINS,
        "widths": WIDTHS,
        "transfer_weights": TRANSFER_WEIGHTS,
        "identity": {
            "retrieval_sha256": hashlib.sha256(
                json.dumps([[r["qid"], r["docs"][0]] for r in rows], ensure_ascii=False).encode()
            ).hexdigest()[:16],
        },
        "baselines": {},
        "transfer": {},
        "decomposition": {},
    }

    baseline_values = {}
    for width in WIDTHS:
        values = evaluate(rows, lambda r, w=width: z(r["dense"][:w]) + z(r["bge"][:w]))
        baseline_values[width] = values
        result["baselines"][str(width)] = {
            "ndcg": macro(rows, values),
            "tokens": int(sum(r["tokens"][:width].sum() for r in rows)),
        }

    for width in WIDTHS:
        weight = TRANSFER_WEIGHTS[width]
        values = evaluate(rows, lambda r, w=width, a=weight: z(r["dense"][:w]) + a * z(r["bge"][:w]))
        delta = macro(rows, values) - result["baselines"][str(width)]["ndcg"]
        by_domain: dict[str, list[float]] = {}
        for row, value, base in zip(rows, values, baseline_values[width]):
            by_domain.setdefault(row["domain"], []).append(value - base)
        result["transfer"][str(width)] = {
            "weight": weight,
            "ndcg": macro(rows, values),
            "delta": delta,
            "query_ci": paired_ci(rows, values, baseline_values[width]),
            "domain_ci": domain_ci(rows, values, baseline_values[width]),
            "positive_domains": f"{sum(np.mean(v) > 0 for v in by_domain.values())}/{len(by_domain)}",
            "tokens": result["baselines"][str(width)]["tokens"],
        }

    for rank_width in (30, 100):
        for stat_width in (30, 100):
            values = evaluate(
                rows,
                lambda r, rk=rank_width, sk=stat_width: z_with(r["dense"][:rk], r["dense"][:sk])
                + z_with(r["bge"][:rk], r["bge"][:sk]),
            )
            result["decomposition"][f"rank{rank_width}_stats{stat_width}"] = {
                "ndcg": macro(rows, values),
            }

    result["contributions"] = {
        "candidate_order": (
            result["decomposition"]["rank100_stats30"]["ndcg"]
            + result["decomposition"]["rank100_stats100"]["ndcg"]
            - result["decomposition"]["rank30_stats30"]["ndcg"]
            - result["decomposition"]["rank30_stats100"]["ndcg"]
        ) / 2.0,
        "scale": (
            result["decomposition"]["rank30_stats100"]["ndcg"]
            + result["decomposition"]["rank100_stats100"]["ndcg"]
            - result["decomposition"]["rank30_stats30"]["ndcg"]
            - result["decomposition"]["rank100_stats30"]["ndcg"]
        ) / 2.0,
        "total": result["baselines"]["100"]["ndcg"] - result["baselines"]["30"]["ndcg"],
    }
    result["token_reduction"] = {
        str(width): 1.0 - result["baselines"][str(width)]["tokens"] / result["baselines"]["100"]["tokens"]
        for width in WIDTHS
    }

    clean_exclusions = {
        (m["bright_domain"], key(m["bright_qid"]))
        for m in json.loads((ROOT / "results" / "analysis" / "bright_query_shingle_overlap_20261202.json").read_text())["matches"]
    }
    clean_rows = [r for r in rows if (r["domain"], r["qid"]) not in clean_exclusions]
    clean_result = {"questions": len(clean_rows), "baselines": {}, "transfer": {}}
    for width in (30, 60, 100):
        values = evaluate(clean_rows, lambda r, w=width: z(r["dense"][:w]) + z(r["bge"][:w]))
        clean_result["baselines"][str(width)] = {"ndcg": macro(clean_rows, values)}
        weight = TRANSFER_WEIGHTS[width]
        tuned_values = evaluate(clean_rows, lambda r, w=width, a=weight: z(r["dense"][:w]) + a * z(r["bge"][:w]))
        clean_result["transfer"][str(width)] = {
            "weight": weight,
            "ndcg": macro(clean_rows, tuned_values),
            "delta": macro(clean_rows, tuned_values) - macro(clean_rows, values),
        }
    result["overlap_removed"] = clean_result

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(OUT, "xt", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
