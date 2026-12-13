"""Depth headroom diagnostic for RETECO and two untouched BEIR datasets.

The question is not whether depth helps, but whether a dataset has any
relevant documents left beyond rank 30 that a reranker could recover.  This
script computes a true oracle nDCG@10 over the retrieved pool:

* relevant documents in the pool are placed first;
* the ideal DCG uses every judged relevant document in the qrels, so missing
  relevant documents are penalised rather than ignored.

Inputs are frozen artifacts.  RETECO uses the 1,211-topic P0 replay.  SciFact
and NFCorpus use the mxbai top-1000 retrieval rows from the second-retriever
experiments; only the first 100 positions are used here, matching the
external calibration depth.  Qrels are read from the BEIR zips and are used
only for this diagnostic.

Usage:
  python scripts/headroom_diagnostic.py --out results/analysis/headroom_20261213.json
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np

K_SHALLOW = 30
K_DEEP = 100
CUT = 10


def load_gzip(path: Path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def qrels_from_zip(path: Path, dataset: str):
    with zipfile.ZipFile(path) as archive:
        name = next(n for n in archive.namelist() if n.endswith("qrels/test.tsv"))
        with archive.open(name) as raw:
            lines = raw.read().decode("utf-8").splitlines()
    header = lines[0].split("\t")
    qid_col = header.index("query-id")
    doc_col = header.index("corpus-id")
    score_col = header.index("score")
    qrels = defaultdict(dict)
    for line in lines[1:]:
        parts = line.split("\t")
        if len(parts) <= max(qid_col, doc_col, score_col):
            continue
        qid = parts[qid_col]
        doc = parts[doc_col]
        grade = float(parts[score_col])
        if grade > 0:
            qrels[qid][doc] = grade
    return qrels


from beir_metrics import dcg, ndcg_at_10


def oracle_ndcg(ranking, rel, cut=CUT):
    """Best possible trec_eval nDCG@cut from the retrieved ranking, against all qrels."""
    if not rel:
        return None
    ordered = sorted(ranking, key=lambda d: rel.get(d, 0.0), reverse=True)[:cut]
    ideal_grades = sorted(rel.values(), reverse=True)[:cut]
    denominator = dcg(ideal_grades)
    if denominator == 0:
        return None
    return dcg([rel.get(d, 0.0) for d in ordered]) / denominator


def candidate_recall(ranking, rel, k):
    if not rel:
        return None
    return sum(d in rel for d in ranking[:k]) / len(rel)


def macro(values_by_domain):
    return float(
        sum(sum(v) / len(v) for v in values_by_domain.values() if v) / len([v for v in values_by_domain.values() if v])
    )


def reteco_cases(path: Path):
    payload = load_gzip(path)
    rows = payload["rows"]
    cases = []
    for row in rows:
        gold = set(row["gold"])
        docs_by_k = {}
        for k in (K_SHALLOW, K_DEEP):
            docs_by_k[k] = row["widths"][str(k)]["docs"]
        cases.append(
            dict(
                domain=row["domain"],
                qid=row["qid"],
                rel={d: 1.0 for d in gold},
                docs=docs_by_k,
            )
        )
    curve = payload["curve"]
    return cases, dict(
        shallow=float(curve[str(K_SHALLOW)]["fusion_tuned"]["ndcg"]),
        deep=float(curve[str(K_DEEP)]["fusion_tuned"]["ndcg"]),
        bge_shallow=float(curve[str(K_SHALLOW)]["bge_tuned"]["ndcg"]),
        bge_deep=float(curve[str(K_DEEP)]["bge_tuned"]["ndcg"]),
    )


def beir_cases(retrieval_path: Path, zip_path: Path):
    retrieval = load_gzip(retrieval_path)["rows"]
    qrels = qrels_from_zip(zip_path, zip_path.stem)
    cases = []
    missing = 0
    for row in retrieval:
        qid = str(row["qid"])
        rel = qrels.get(qid)
        if not rel:
            missing += 1
            continue
        ranking = [str(d) for d in row["first"][:K_DEEP]]
        cases.append(
            dict(
                domain=zip_path.stem,
                qid=qid,
                rel=rel,
                docs={K_SHALLOW: ranking[:K_SHALLOW], K_DEEP: ranking},
            )
        )
    return cases, missing


def summarize(cases, fusion_shallow, fusion_deep, bge_shallow, bge_deep, label):
    by_domain = defaultdict(lambda: defaultdict(list))
    rows = []
    for case in cases:
        for k in (K_SHALLOW, K_DEEP):
            value = oracle_ndcg(case["docs"][k], case["rel"])
            recall = candidate_recall(case["docs"][k], case["rel"], k)
            if value is not None:
                by_domain[case["domain"]][f"oracle_{k}"].append(value)
            if recall is not None:
                by_domain[case["domain"]][f"recall_{k}"].append(recall)
        deep = case["docs"][K_DEEP][K_SHALLOW:]
        deep_hits = sum(1 for d in deep if d in case["rel"])
        deep_share = deep_hits / len(case["rel"]) if case["rel"] else None
        if deep_share is not None:
            by_domain[case["domain"]]["deep_share"].append(deep_share)
        oracle30 = oracle_ndcg(case["docs"][K_SHALLOW], case["rel"])
        oracle100 = oracle_ndcg(case["docs"][K_DEEP], case["rel"])
        rows.append(
            dict(
                domain=case["domain"],
                qid=case["qid"],
                oracle30=oracle30,
                oracle100=oracle100,
                recall30=candidate_recall(case["docs"][K_SHALLOW], case["rel"], K_SHALLOW),
                recall100=candidate_recall(case["docs"][K_DEEP], case["rel"], K_DEEP),
                deep_hits=deep_hits,
                deep_share=deep_share,
                relevant=len(case["rel"]),
            )
        )
    oracle30 = macro({d: v["oracle_30"] for d, v in by_domain.items()})
    oracle100 = macro({d: v["oracle_100"] for d, v in by_domain.items()})
    recall30 = macro({d: v["recall_30"] for d, v in by_domain.items()})
    recall100 = macro({d: v["recall_100"] for d, v in by_domain.items()})
    deep_share = macro({d: v["deep_share"] for d, v in by_domain.items()})
    headroom = oracle100 - oracle30
    gain = fusion_deep - fusion_shallow
    bge_gain = bge_deep - bge_shallow
    capture = gain / headroom if headroom > 0 else None
    return dict(
        dataset=label,
        queries=len(cases),
        queries_with_deep_relevant=sum(1 for r in rows if (r["deep_hits"] or 0) > 0),
        queries_with_oracle_gain=sum(
            1 for r in rows
            if r["oracle30"] is not None and r["oracle100"] is not None
            and r["oracle100"] - r["oracle30"] > 1e-12
        ),
        mean_deep_relevant=float(np.mean([r["deep_hits"] for r in rows])),
        domains=len(by_domain),
        oracle30=oracle30,
        oracle100=oracle100,
        oracle_headroom=headroom,
        recall30=recall30,
        recall100=recall100,
        deep_relevant_share=deep_share,
        bge30=bge_shallow,
        bge100=bge_deep,
        bge_gain=bge_gain,
        fusion30=fusion_shallow,
        fusion100=fusion_deep,
        fusion_gain=gain,
        capture_fraction=capture,
        per_query=rows,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reteco", type=Path, default=Path("results/analysis/candidate_width_p0_full_v2_20261213.json.gz"))
    ap.add_argument(
        "--scifact-retrieval",
        type=Path,
        default=Path("../experiments/second-retriever-scifact-20261203/retrieval.json.gz"),
    )
    ap.add_argument(
        "--scifact-zip",
        type=Path,
        default=Path("../experiments/second-retriever-scifact-20261203/scifact.zip"),
    )
    ap.add_argument(
        "--nfcorpus-retrieval",
        type=Path,
        default=Path("../experiments/source-corroboration-nfcorpus-20261203/retrieval.json.gz"),
    )
    ap.add_argument(
        "--nfcorpus-zip",
        type=Path,
        default=Path("../experiments/source-corroboration-nfcorpus-20261203/nfcorpus.zip"),
    )
    ap.add_argument("--scifact-calibration", type=Path, default=Path("results/analysis/scifact_official_depth_20261213.json.gz"))
    ap.add_argument("--nfcorpus-calibration", type=Path, default=Path("results/analysis/nfcorpus_official_depth_20261213.json.gz"))
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    output = {}
    cases, fusion = reteco_cases(args.reteco)
    output["reteco"] = summarize(
        cases,
        fusion["shallow"],
        fusion["deep"],
        fusion["bge_shallow"],
        fusion["bge_deep"],
        "RETECO TRAIN",
    )

    for label, retrieval, zip_path, calibration in (
        ("SciFact", args.scifact_retrieval, args.scifact_zip, args.scifact_calibration),
        ("NFCorpus", args.nfcorpus_retrieval, args.nfcorpus_zip, args.nfcorpus_calibration),
    ):
        cases, missing = beir_cases(retrieval, zip_path)
        curves = load_gzip(calibration)["curves"]
        fusion_shallow = float(curves[str(K_SHALLOW)]["equal_z"])
        fusion_deep = float(curves[str(K_DEEP)]["equal_z"])
        bge_shallow = float(curves[str(K_SHALLOW)]["bge_only"])
        bge_deep = float(curves[str(K_DEEP)]["bge_only"])
        result = summarize(cases, fusion_shallow, fusion_deep, bge_shallow, bge_deep, label)
        result["missing_qrels"] = missing
        output[label.lower()] = result

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    for key in ("reteco", "scifact", "nfcorpus"):
        r = output[key]
        print(
            f"{r['dataset']:14s} q={r['queries']:4d} "
            f"oracle {r['oracle30']:.6f}->{r['oracle100']:.6f} "
            f"(+{r['oracle_headroom']:.6f}) "
            f"recall {r['recall30']:.4f}->{r['recall100']:.4f} "
            f"fusion {r['fusion30']:.6f}->{r['fusion100']:.6f} "
            f"(+{r['fusion_gain']:.6f}) "
            f"capture={r['capture_fraction']:.3f}"
        )


if __name__ == "__main__":
    main()
