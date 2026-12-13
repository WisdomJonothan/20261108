"""Qwen3-Reranker depth decomposition and paired comparison to BGE-M3."""
from __future__ import annotations

import argparse
import gzip
import json
import zipfile
from pathlib import Path

import numpy as np

from external_depth_calibration import build_case, evaluate_order, order_by


def load(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)


QRELS = {
    "scifact": ("D:/RETECO/experiments/second-retriever-scifact-20261203/scifact.zip", "scifact/qrels/test.tsv"),
    "nfcorpus": ("D:/RETECO/experiments/source-corroboration-nfcorpus-20261203/nfcorpus.zip", "nfcorpus/qrels/test.tsv"),
    "fiqa": ("D:/RETECO/data/fiqa/qrels/test.tsv", None),
    "scidocs": ("/homeC/wujiaheng/RETECO/incoming/scidocs.zip", "scidocs/qrels/test.tsv"),
}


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
        qid, docid, grade = line.split("	")[:3]
        out.setdefault(str(qid), {})[str(docid)] = int(grade)
    return out


def load_qrels(dataset):
    key = str(dataset).lower()
    for name, (path, member) in QRELS.items():
        if name in key:
            return read_qrels(path, member)
    raise SystemExit(f"no qrels mapping for dataset {dataset!r}")


def by_qid(report):
    return {str(r["qid"]): r for r in report["rows"]}


def arrays(rows, qrels):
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
    means = values[rng.integers(0, len(values), size=(draws, len(values)))].mean(axis=1)
    return float(values.mean()), [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def summarize(rows, qrels):
    a = arrays(rows, qrels)
    out = {k: mean_ci(a[k]) for k in ("A", "D", "scale", "candidates", "total")}
    return out, a


def curve_scores(rows, qrels):
    """Qwen-alone and equal-z curves recomputed against the full qrels."""
    curves = {}
    for k in (30, 50, 60, 75, 100):
        qwen = []
        equal = []
        for r in rows:
            rel = qrels[str(r["qid"])]
            qwen.append(evaluate_order(order_by(r["bge"][:k]), r["docs"][:k], rel))
            equal.append(
                build_case(
                    qid=r["qid"], dense=r["dense"], bge=r["bge"], docs=r["docs"],
                    rel=rel, k=k, lambda_value=1.0, stats_k=k,
                )
            )
        curves[str(k)] = {"qwen": float(np.mean(qwen)), "equal_z": float(np.mean(equal))}
    return curves


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--qwen", type=Path, required=True)
    ap.add_argument("--baseline", type=Path, required=True)
    ap.add_argument("--dataset", default=None)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.out.exists():
        raise SystemExit("Use a fresh output")
    q = load(args.qwen)
    b = load(args.baseline)
    qrows = by_qid(q)
    brows = by_qid(b)
    if set(qrows) != set(brows):
        raise SystemExit("qid mismatch")
    qids = sorted(qrows)
    qs = [qrows[k] for k in qids]
    bs = [brows[k] for k in qids]
    dataset = args.dataset or q.get("dataset", "unknown")
    qrels = load_qrels(dataset)
    qsum, qa = summarize(qs, qrels)
    bsum, ba = summarize(bs, qrels)
    result = {
        "dataset": dataset,
        "queries": len(qids),
        "qwen": qsum,
        "baseline_bge": bsum,
        "qwen_minus_bge": {},
        "qwen_curves": curve_scores(qs, qrels),
        "baseline_curves": curve_scores(bs, qrels),
        "qwen_ce": q.get("ce"),
        "note": "Paired query bootstrap, 4000 draws, seed 17; same qids and same frozen candidate pool.",
    }
    for key in ("A", "D", "scale", "candidates", "total"):
        result["qwen_minus_bge"][key] = mean_ci(qa[key] - ba[key])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
