"""Build a random, two-annotator audit sample of deep non-gold top-10 entrants.

The population is exactly the RETEco TRAIN deep non-gold documents that enter
the full-100 fusion top-10 in the out-of-fold replay.  The script rejoins the
same held-retrieval and tuned-BGE rows used by
``scripts/deep_positive_competition.py``, records every entrant, and writes:

  * deep_audit_pool_20261213.json       -- all entrants, with full text
  * deep_audit_random100_20261213.json  -- fixed seed random sample, text only
  * deep_audit_key_20261213.json        -- scoring/rank metadata, kept separate
  * deep_audit_A.jsonl / _B.jsonl       -- blank label sheets for two annotators

The annotator sheets deliberately omit qrels, BGE scores, fusion ranks, and
the fact that the document is "deep"; only query and document are shown.
Labels are relevant / partial / off-topic.
"""
from __future__ import annotations

import argparse
import gzip
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np


def load(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def z(values):
    values = np.asarray(values, dtype=float)
    sd = values.std(ddof=0)
    return (values - values.mean()) / (sd if sd else 1.0)


def rank(values):
    return np.argsort(-np.asarray(values, dtype=float), kind="stable")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--p0", type=Path, default=Path("results/analysis/candidate_width_p0_full_v2_20261213.json.gz"))
    ap.add_argument("--crossfit", type=Path, default=Path("D:/RETECO/experiments/native-crossfit-20261203"))
    ap.add_argument("--data", type=Path, default=Path("D:/RETECO/data/track1_tempo"))
    ap.add_argument("--out-dir", type=Path, default=Path("results/analysis"))
    ap.add_argument("--sample", type=int, default=100)
    ap.add_argument("--seed", type=int, default=20261213)
    args = ap.parse_args()

    p0 = load(args.p0)
    gold = {str(r["qid"]): set(r["gold"]) for r in p0["rows"]}
    domain = {str(r["qid"]): r["domain"] for r in p0["rows"]}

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
                "domain": domain.get(qid, rr["domain"]),
                "docs": [str(d) for d in rr["docs"]],
                "dense": np.asarray(rr["dense"], dtype=float),
                "bge": np.asarray([d["score"] for d in sr["documents"]], dtype=float),
            })
    if len(records) != 1211:
        raise SystemExit(f"expected 1211 rows, got {len(records)}")

    entrants = []
    for rec in records:
        docs = rec["docs"]
        fused = z(rec["dense"]) + z(rec["bge"])
        ranked = [docs[i] for i in rank(fused)]
        dense_rank = {d: i + 1 for i, d in enumerate(docs)}
        for pos, docid in enumerate(ranked[:10], 1):
            if docid in gold.get(rec["qid"], set()):
                continue
            if dense_rank.get(docid, 0) <= 30:
                continue
            entrants.append({
                "qid": rec["qid"],
                "domain": rec["domain"],
                "docid": docid,
                "fusion_rank": pos,
                "dense_rank": dense_rank[docid],
                "bge": float(rec["bge"][docs.index(docid)]),
                "margin": float(rec["bge"][docs.index(docid)] - np.sort(rec["bge"][:30])[::-1][9]),
            })
    if len(entrants) != 329:
        raise SystemExit(f"expected 329 entrants, got {len(entrants)}")

    query_by_id = {}
    for d in sorted(p for p in args.data.iterdir() if p.is_dir()):
        qpath = d / "examples_train.jsonl"
        if not qpath.exists():
            continue
        with qpath.open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                query_by_id[str(row["id"])] = row["query"]

    needed = {e["docid"] for e in entrants}
    text_by_id = {}
    for d in sorted(p for p in args.data.iterdir() if p.is_dir()):
        dpath = d / "documents.jsonl"
        if not dpath.exists():
            continue
        with dpath.open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                docid = str(row["id"])
                if docid in needed:
                    text_by_id[docid] = row.get("content", "")
    missing = needed - set(text_by_id)
    if missing:
        raise SystemExit(f"missing {len(missing)} docs, e.g. {sorted(missing)[:3]}")
    missing_q = {e["qid"] for e in entrants} - set(query_by_id)
    if missing_q:
        raise SystemExit(f"missing {len(missing_q)} queries, e.g. {sorted(missing_q)[:3]}")

    for e in entrants:
        e["query"] = query_by_id[e["qid"]]
        e["document"] = text_by_id[e["docid"]]
    entrants.sort(key=lambda e: (int(e["qid"].split("_")[0]), e["docid"]))

    rng = random.Random(args.seed)
    sample = rng.sample(entrants, args.sample)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    pool_path = args.out_dir / "deep_audit_pool_20261213.json"
    sample_path = args.out_dir / "deep_audit_random100_20261213.json"
    key_path = args.out_dir / "deep_audit_key_20261213.json"
    with pool_path.open("w", encoding="utf-8") as stream:
        json.dump({"total": len(entrants), "entrants": entrants}, stream, ensure_ascii=False, indent=2)
    with sample_path.open("w", encoding="utf-8") as stream:
        json.dump({"seed": args.seed, "n": len(sample), "cases": [
            {"case_id": f"case_{i:03d}", "query": e["query"], "document": e["document"]}
            for i, e in enumerate(sample, 1)
        ]}, stream, ensure_ascii=False, indent=2)
    key = [
        {
            "case_id": f"case_{i:03d}", "qid": e["qid"], "domain": e["domain"],
            "docid": e["docid"], "fusion_rank": e["fusion_rank"],
            "dense_rank": e["dense_rank"], "bge": e["bge"], "margin": e["margin"],
        }
        for i, e in enumerate(sample, 1)
    ]
    with key_path.open("w", encoding="utf-8") as stream:
        json.dump({"seed": args.seed, "cases": key}, stream, ensure_ascii=False, indent=2)
    for name in ("A", "B"):
        path = args.out_dir / f"deep_audit_{name}.jsonl"
        with path.open("w", encoding="utf-8") as stream:
            for i, case in enumerate(sample, 1):
                stream.write(json.dumps({
                    "case_id": f"case_{i:03d}",
                    "query": case["query"],
                    "document": case["document"],
                    "label": None,
                }, ensure_ascii=False) + "\n")
    print(json.dumps({
        "entrants": len(entrants),
        "queries": len({e["qid"] for e in entrants}),
        "sample": len(sample),
        "seed": args.seed,
        "pool": str(pool_path),
        "sample_path": str(sample_path),
        "key": str(key_path),
    }, indent=2))


if __name__ == "__main__":
    main()
