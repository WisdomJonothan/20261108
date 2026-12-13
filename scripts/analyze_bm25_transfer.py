"""Paired analysis of BM25+BGE vs dense+BGE depth decompositions."""
from __future__ import annotations

import argparse
import gzip
import json
import zipfile
from pathlib import Path

import numpy as np

from external_depth_calibration import build_case

QRELS = {
    "scifact": ("D:/RETECO/experiments/second-retriever-scifact-20261203/scifact.zip", "scifact/qrels/test.tsv"),
    "nfcorpus": ("D:/RETECO/experiments/source-corroboration-nfcorpus-20261203/nfcorpus.zip", "nfcorpus/qrels/test.tsv"),
    "fiqa": ("D:/RETECO/data/fiqa/qrels/test.tsv", None),
}


def load(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def read_qrels(path, member=None):
    if member is not None:
        with zipfile.ZipFile(path) as archive:
            lines = archive.read(member).decode("utf-8").splitlines()
    else:
        with open(path, encoding="utf-8") as stream:
            lines = stream.read().splitlines()
    out = {}
    for line in lines[1:]:
        if not line.strip():
            continue
        qid, docid, grade = line.split("\t")[:3]
        out.setdefault(str(qid), {})[str(docid)] = int(grade)
    return out


def load_qrels(dataset):
    key = str(dataset).lower()
    for name, (path, member) in QRELS.items():
        if name in key:
            return read_qrels(path, member)
    raise SystemExit(f"no qrels mapping for dataset {dataset!r}")


def arr(rows, qrels):
    out = {k: [] for k in ("A", "B", "C", "D")}
    for r in rows:
        rel = qrels[str(r["qid"])]
        for name, (ka, kb) in {"A": (30, 30), "B": (30, 100), "C": (100, 30), "D": (100, 100)}.items():
            case = {k: r[k] for k in ("qid", "docs", "dense", "bge")}
            out[name].append(build_case(**case, rel=rel, k=ka, lambda_value=1.0, stats_k=kb))
    for k in out:
        out[k] = np.asarray(out[k], dtype=float)
    out["scale"] = ((out["B"] - out["A"]) + (out["D"] - out["C"])) / 2.0
    out["candidates"] = ((out["C"] - out["A"]) + (out["D"] - out["B"])) / 2.0
    out["total"] = out["D"] - out["A"]
    return out


def mean_ci(values, draws=4000, seed=17):
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(draws, len(values)))
    means = values[idx].mean(axis=1)
    return float(values.mean()), [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--pair", nargs=2, action="append", metavar=("BM25", "DENSE"), required=True)
    args = ap.parse_args()
    if args.out.exists():
        raise SystemExit("Use a fresh output")

    result = {"datasets": {}, "note": "Paired query bootstrap, 4000 draws, seed 17."}
    for bm25_path, dense_path in args.pair:
        b = load(bm25_path)
        d = load(dense_path)
        bmap = {str(r["qid"]): r for r in b["rows"]}
        dmap = {str(r["qid"]): r for r in d["rows"]}
        if set(bmap) != set(dmap):
            raise SystemExit(f"query id mismatch {bm25_path} {dense_path}")
        qids = sorted(bmap)
        brows = [bmap[q] for q in qids]
        drows = [dmap[q] for q in qids]
        qrels = load_qrels(b.get("dataset", bm25_path))
        bm = arr(brows, qrels)
        dn = arr(drows, qrels)
        entry = {
            "bm25_report": str(bm25_path),
            "dense_report": str(dense_path),
            "queries": len(b["rows"]),
            "bm25": {
                "A": mean_ci(bm["A"]), "D": mean_ci(bm["D"]),
                "scale": mean_ci(bm["scale"]), "candidates": mean_ci(bm["candidates"]),
                "total": mean_ci(bm["total"]),
                "curves": b["curves"],
            },
            "dense": {
                "A": mean_ci(dn["A"]), "D": mean_ci(dn["D"]),
                "scale": mean_ci(dn["scale"]), "candidates": mean_ci(dn["candidates"]),
                "total": mean_ci(dn["total"]),
                "curves": d.get("curves"),
            },
        }
        # Paired BM25 - dense effect differences, matched by row order.
        for key in ("scale", "candidates", "total"):
            entry[f"bm25_minus_dense_{key}"] = mean_ci(bm[key] - dn[key])
        result["datasets"][b.get("dataset", Path(bm25_path).stem)] = entry
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
