#!/usr/bin/env python3
"""Independent score-calibration comparison for fixed-budget RRF selection.

All methods share the same candidate set: the K documents selected from the
mxbai top-100 by standard three-way RRF.  Only the fusion score changes.

Methods:
  pool_z       equal-z of dense and reranker over the selected pool (+E5 support)
  head_z       means/sds fixed from mxbai ranks 1--30, applied to the pool
  dense100     dense means/sds over the full mxbai top-100, reranker over the pool
  robust_z     median and 1.4826*MAD over the pool
  rank_fusion  reciprocal-rank fusion of dense/reranker within the pool + E5 rank
  learned      logistic-regression weights on z-dense, z-reranker and E5 support,
               trained leave-one-dataset-out with only source-dataset labels
The E5 support term is 20/(19+rank_E5) for score-based methods and contributes
zero when E5 did not return the document.  Evaluation is nDCG@10 with complete
official qrels (or the complete positive qrels embedded in external rows).
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parent))
from depth_analysis_common import load_json, load_qrels, ndcg10  # noqa: E402
from selection_common import (  # noqa: E402
    audit_reranker_pair,
    bootstrap,
    e5_term,
    global_selection,
    rank_map,
    rows_by_qid,
    triple_rrf_scores,
)

ROOT = Path(__file__).resolve().parents[1]
E5_DIR = Path(os.environ.get("RETECO_E5_DIR", str(ROOT / "results/analysis/e5_raw")))
DATASETS = {
    "fiqa": {
        "dense": ROOT / "results/analysis/fiqa_untouched_20261213.json.gz",
        "qwen": ROOT / "results/analysis/qwen_fiqa_20261213.json.gz",
        "e5": E5_DIR / "e5_fiqa_20261214.json.gz",
        "bm25": ROOT / "results/analysis/bm25_fiqa_v2_20261213.json.gz",
    },
    "nfcorpus": {
        "dense": ROOT / "results/analysis/nfcorpus_official_depth_20261213.json.gz",
        "qwen": ROOT / "results/analysis/qwen_nfcorpus_20261213.json.gz",
        "e5": E5_DIR / "e5_nfcorpus_20261214.json.gz",
        "bm25": ROOT / "results/analysis/bm25_nfcorpus_v2_20261213.json.gz",
    },
    "scifact": {
        "dense": ROOT / "results/analysis/scifact_official_depth_20261213.json.gz",
        "qwen": ROOT / "results/analysis/qwen_scifact_20261213.json.gz",
        "e5": E5_DIR / "e5_scifact_20261214.json.gz",
        "bm25": ROOT / "results/analysis/bm25_scifact_v2_20261213.json.gz",
    },
}
METHODS = ("pool_z", "head_z", "dense100", "robust_z", "rank_fusion", "learned")


def _score_hash(path):
    report = load_json(path)
    h = hashlib.sha256()
    for row in sorted(report["rows"], key=lambda r: str(r["qid"])):
        h.update(str(row["qid"]).encode("utf-8"))
        for value in row["bge"]:
            h.update(("%.8f," % float(value)).encode("ascii"))
    return h.hexdigest()


def audit_primary_reports():
    """Prove that BGE and Qwen primary reports are distinct and aligned.

    This is deliberately stricter than a file-name check: it compares dense
    mxbai scores, checks the reranker metadata/path, hashes the full score
    vectors, and requires at least one genuinely different score vector.
    """
    out = {}
    for ds, cfg in DATASETS.items():
        pair = audit_reranker_pair(cfg["dense"], cfg["qwen"])
        bge = load_json(cfg["dense"])
        qwen = load_json(cfg["qwen"])
        bge_meta = (str(bge.get("reranker", "")) + " " + str(bge.get("protocol", ""))).lower()
        qwen_meta = (str(qwen.get("reranker", "")) + " " + str(qwen.get("protocol", ""))).lower()
        if "qwen" in bge_meta:
            raise ValueError(f"{ds}: BGE report metadata identifies Qwen: {bge_meta}")
        if "qwen" not in qwen_meta:
            raise ValueError(f"{ds}: Qwen report metadata does not identify Qwen: {qwen_meta}")
        br = {str(r["qid"]): r for r in bge["rows"]}
        qr = {str(r["qid"]): r for r in qwen["rows"]}
        common = sorted(set(br) & set(qr))
        if not common:
            raise ValueError(f"{ds}: no shared query ids")
        dense_max = 0.0
        for q in common:
            bd = [float(x) for x in br[q]["dense"]]
            qd = [float(x) for x in qr[q]["dense"]]
            if len(bd) != len(qd):
                raise ValueError(f"{ds}/{q}: dense vectors have different lengths")
            if bd:
                dense_max = max(dense_max, max(abs(a - b) for a, b in zip(bd, qd)))
        if dense_max > 1e-6:
            raise ValueError(f"{ds}: dense score slots differ (max={dense_max})")
        bh, qh = _score_hash(cfg["dense"]), _score_hash(cfg["qwen"])
        if bh == qh:
            raise ValueError(f"{ds}: BGE and Qwen score hashes are identical")
        out[ds] = {
            "pair_audit": pair,
            "queries_compared": int(pair["queries_compared"]),
            "identical_rows": int(pair["identical_rows"]),
            "max_abs_score_difference": float(pair["max_abs_score_difference"]),
            "dense_score_max_abs_difference": float(dense_max),
            "bge_score_hash": bh,
            "qwen_score_hash": qh,
            "bge_metadata": bge_meta.strip()[:200],
            "qwen_metadata": qwen_meta.strip()[:200],
        }
    return out


def external_dataset(name, mxbai_path, reranker="bge"):
    """Load a new_dataset_pipeline mxbai report (BGE scores embedded)."""
    rows = load_json(mxbai_path)["rows"]
    out = {}
    for r in rows:
        q = str(r["qid"])
        if "mxbai_docs" not in r:
            continue
        rel = {str(d): int(g) for d, g in r.get("rel", {}).items()}
        out[q] = {
            "docs": [str(x) for x in r["mxbai_docs"]],
            "dense": [float(x) for x in r["mxbai_dense"]],
            "rerank": [float(x) for x in r["mxbai_bge"]],
            "e5rank": {str(d): i + 1 for i, d in enumerate(r.get("e5_docs", []))},
            "bmrank": {str(d): i + 1 for i, d in enumerate(r.get("bm25_docs", []))},
            "rel": rel,
        }
    return {name: {"reranker": reranker, "queries": out}}


def primary_dataset(name, reranker="bge"):
    cfg = DATASETS[name]
    dense = rows_by_qid(cfg["dense"])
    rerank_rows = rows_by_qid(cfg["qwen"] if reranker == "qwen" else cfg["dense"])
    e5 = rows_by_qid(cfg["e5"])
    bm = rows_by_qid(cfg["bm25"])
    qrels = load_qrels(name)
    odd = {}
    for q, row in dense.items():
        if q not in rerank_rows or q not in e5 or q not in bm or q not in qrels:
            continue
        docs = [str(d) for d in row["docs"]]
        if len(docs) < 25:
            continue
        qrow = rerank_rows[q]
        score_map = {str(d): float(s) for d, s in zip(qrow["docs"], qrow["bge"])}
        if any(d not in score_map for d in docs):
            continue
        odd[q] = {
            "docs": docs,
            "dense": [float(x) for x in row["dense"]],
            "rerank": [float(score_map[d]) for d in docs],
            "e5rank": rank_map(e5[q]),
            "bmrank": rank_map(bm[q]),
            "rel": {str(d): int(g) for d, g in qrels[q].items()},
        }
    return {f"{name}::{reranker}": {"reranker": reranker, "queries": odd}}


def all_primary():
    out = {}
    for ds in DATASETS:
        for rr in ("bge", "qwen"):
            out.update(primary_dataset(ds, rr))
    return out


def zstats(x):
    x = np.asarray(x, dtype=float)
    return float(x.mean()), float(x.std(ddof=0))


def robust_stats(x):
    x = np.asarray(x, dtype=float)
    med = float(np.median(x))
    mad = float(np.median(np.abs(x - med)) * 1.4826)
    if mad == 0:
        mad = float(x.std(ddof=0)) or 1.0
    return med, mad


def select_scores(qrow, method, k, learned_model=None):
    docs = qrow["docs"]
    dense = np.asarray(qrow["dense"], float)
    rerank = np.asarray(qrow["rerank"], float)
    e5rank, bmrank = qrow["e5rank"], qrow["bmrank"]
    selected = global_selection(docs, e5rank, bmrank, k)
    sel = np.asarray(selected, dtype=int)
    sd, sr = float(dense[sel].std()), float(rerank[sel].std())
    md, mr = float(dense[sel].mean()), float(rerank[sel].mean())
    z_d = (dense[sel] - md) / (sd if sd else 1.0)
    z_r = (rerank[sel] - mr) / (sr if sr else 1.0)
    support = e5_term([docs[i] for i in sel], e5rank)
    if method == "pool_z":
        score = z_d + z_r + support
    elif method == "head_z":
        hd, hs = zstats(dense[:30])
        hr, hsr = zstats(rerank[:30])
        hz_d = (dense[sel] - hd) / (hs if hs else 1.0)
        hz_r = (rerank[sel] - hr) / (hsr if hsr else 1.0)
        score = hz_d + hz_r + support
    elif method == "dense100":
        dd, ds = zstats(dense)
        score = (dense[sel] - dd) / (ds if ds else 1.0) + z_r + support
    elif method == "robust_z":
        dm, dscale = robust_stats(dense[sel])
        rm, rscale = robust_stats(rerank[sel])
        score = (dense[sel] - dm) / dscale + (rerank[sel] - rm) / rscale + support
    elif method == "rank_fusion":
        # ranks within the selected pool; E5 rank is its global top-100 rank
        dr = np.argsort(np.argsort(-dense[sel], kind="stable")) + 1
        rr = np.argsort(np.argsort(-rerank[sel], kind="stable")) + 1
        er = np.asarray([e5rank.get(docs[i], 0) for i in sel], float)
        score = 1.0 / (60.0 + dr) + 1.0 / (60.0 + rr)
        score = score + np.where(er > 0, 1.0 / (60.0 + er), 0.0)
    elif method == "learned":
        if learned_model is None:
            raise ValueError("learned method needs a model")
        X = np.column_stack([z_d, z_r, support])
        score = learned_model.decision_function(X)
    else:
        raise ValueError(method)
    order = np.argsort(-score, kind="stable")[:10]
    return ndcg10([docs[sel[i]] for i in order], qrow["rel"])


def training_frame(datasets, target_key, reranker, k=25):
    X, y = [], []
    for key, entry in datasets.items():
        if key == target_key or entry["reranker"] != reranker:
            continue
        for qrow in entry["queries"].values():
            docs = qrow["docs"]
            dense = np.asarray(qrow["dense"], float)
            rerank = np.asarray(qrow["rerank"], float)
            selected = global_selection(docs, qrow["e5rank"], qrow["bmrank"], k)
            sel = np.asarray(selected, dtype=int)
            md, sd = zstats(dense[sel])
            mr, sr = zstats(rerank[sel])
            z_d = (dense[sel] - md) / (sd if sd else 1.0)
            z_r = (rerank[sel] - mr) / (sr if sr else 1.0)
            support = e5_term([docs[i] for i in sel], qrow["e5rank"])
            for i, d in enumerate(sel):
                X.append([z_d[i], z_r[i], support[i]])
                y.append(1 if qrow["rel"].get(docs[d], 0) > 0 else 0)
    return np.asarray(X), np.asarray(y, dtype=int)


def fit_learned(datasets, target_key, reranker, k=25):
    X, y = training_frame(datasets, target_key, reranker, k)
    if len(y) == 0:
        return None
    if y.min() == y.max():
        # degenerate labels: only the intercept remains meaningful
        y = y.copy(); y[0] = 1 - y[0]
    model = LogisticRegression(max_iter=1000, class_weight="balanced", C=1.0)
    model.fit(X, y)
    return model


def evaluate(datasets, do_bootstrap=True, budgets=(25, 40), draws=10000):
    rows = []
    models = {}
    all_entries = {}
    for key, entry in datasets.items():
        name, rr = key.split("::", 1) if "::" in key else (key, entry["reranker"])
        all_entries.setdefault(name, {})[rr] = entry
    # Build models by leaving out the test dataset; this also works for external
    # datasets (they are not among the primary training entries).
    primary_keys = {f"{d}::{r}" for d in DATASETS for r in ("bge", "qwen")}
    for name, rr_entries in all_entries.items():
        for rr, entry in rr_entries.items():
            if name in DATASETS:
                # hold out the dataset, but keep the same reranker type in training
                X, y = [], []
                for pds in DATASETS:
                    if pds == name:
                        continue
                    ent = datasets.get(f"{pds}::{rr}")
                    if ent is None:
                        continue
                    Xp, yp = training_frame({f"{pds}::{rr}": ent}, "___none___", rr)
                    X.append(Xp); y.append(yp)
                X = np.vstack(X) if X else np.empty((0, 3)); y = np.concatenate(y) if y else np.empty(0, int)
            else:
                Xp, yp = [], []
                for pkey, ent in datasets.items():
                    if pkey not in primary_keys or ent["reranker"] != rr:
                        continue
                    Xx, yy = training_frame({pkey: ent}, "___none___", rr)
                    Xp.append(Xx); yp.append(yy)
                X = np.vstack(Xp) if Xp else np.empty((0, 3)); y = np.concatenate(yp) if yp else np.empty(0, int)
            if len(y) and y.min() != y.max():
                model = LogisticRegression(max_iter=1000, class_weight="balanced", C=1.0).fit(X, y)
            else:
                model = None
            models[(name, rr)] = model
    for name, rr_entries in all_entries.items():
        for rr, entry in rr_entries.items():
            model = models[(name, rr)]
            for q, qrow in entry["queries"].items():
                values = {}
                costs = {}
                for k in budgets:
                    selected = global_selection(qrow["docs"], qrow["e5rank"], qrow["bmrank"], k)
                    selected_set = set(selected)
                    head_union = set(range(min(30, len(qrow["docs"])))) | selected_set
                    for method in METHODS:
                        values[f"k{k}_{method}"] = float(
                            select_scores(qrow, method, k, model if method == "learned" else None)
                        )
                        # Head Z needs reranker scores for the original top-30
                        # in addition to the selected pool.  Other methods
                        # only rerank the selected K documents.
                        costs[f"cost_k{k}_{method}"] = int(
                            len(head_union) if method == "head_z" else len(selected_set)
                        )
                rows.append({"dataset": name, "reranker": rr, "qid": q, **values, **costs})
    summary = {
        "protocol": "fixed RRF K selection; same selected set, only fusion/calibration changes",
        "methods": list(METHODS),
        "budgets": list(budgets),
        "learned": "logistic regression on [pool-z dense, pool-z reranker, E5 support]; leave-dataset-out for primary, train on all three primary datasets for external",
        "means": {}, "comparisons_vs_pool_z": {}, "mean_rerank_cost": {},
    }
    for ds in sorted({r["dataset"] for r in rows}):
        for rr in ("bge", "qwen"):
            cell = [r for r in rows if r["dataset"] == ds and r["reranker"] == rr]
            if not cell:
                continue
            for k in budgets:
                for method in METHODS:
                    summary["means"][f"{ds}|{rr}|k{k}|{method}"] = float(
                        np.mean([r[f"k{k}_{method}"] for r in cell])
                    )
                    summary["mean_rerank_cost"][f"{ds}|{rr}|k{k}|{method}"] = float(
                        np.mean([r[f"cost_k{k}_{method}"] for r in cell])
                    )
                if do_bootstrap:
                    base = np.asarray([r[f"k{k}_pool_z"] for r in cell])
                    for method in METHODS:
                        if method == "pool_z":
                            continue
                        delta = [r[f"k{k}_{method}"] - r[f"k{k}_pool_z"] for r in cell]
                        summary["comparisons_vs_pool_z"][f"{ds}|{rr}|k{k}|{method}"] = bootstrap(
                            delta, draws=draws
                        )
    return {"summary": summary, "per_query": rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--draws", type=int, default=10000)
    ap.add_argument("--extra-name")
    ap.add_argument("--extra-mxbai-report", type=Path)
    ap.add_argument("--extra-reranker", default="bge")
    args = ap.parse_args()
    datasets = all_primary()
    if args.extra_name:
        datasets.update(external_dataset(args.extra_name, args.extra_mxbai_report, args.extra_reranker))
    result = evaluate(datasets, draws=args.draws)
    result["summary"]["report_audit"] = audit_primary_reports()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(result["summary"], ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
