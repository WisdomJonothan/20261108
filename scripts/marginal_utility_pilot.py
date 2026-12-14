#!/usr/bin/env python3
"""Pilot: learn whether a tail candidate has positive marginal nDCG gain.

The target for each tail candidate (mxbai ranks 31-100) is whether the
E5-fused nDCG@10 changes when it is added to the fixed mxbai top-30.  Features
never include the candidate's BGE/Qwen score.  Training is leave-one-dataset-out.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from selection_common import (  # noqa: E402
    audit_reranker_pair,
    bootstrap,
    global_selection,
    pool_ndcg,
)

# Import the feature builder without requiring its CLI module to execute.
_sel = importlib.util.spec_from_file_location(
    "learned_tail_selector", Path(__file__).resolve().parent / "learned_tail_selector.py"
)
learned = importlib.util.module_from_spec(_sel)
_sel.loader.exec_module(learned)

def add_gain_labels(queries):
    for q in queries:
        tail = list(range(30, 100))
        base = pool_ndcg(
            q["docs"], q["dense"], np.asarray(q["bge"], dtype=float),
            list(range(30)), q["rel"], e5rank=q["e5rank"],
        )
        for row in q["rows"]:
            trial = pool_ndcg(
                q["docs"], q["dense"], np.asarray(q["bge"], dtype=float),
                list(range(30)) + [row["index"]], q["rel"], e5rank=q["e5rank"],
            )
            row["marginal_gain"] = float(trial - base)
    return queries


def train_membership(train_queries, seed=20261214):
    import lightgbm as lgb
    X = np.asarray(
        [[r[k] for k in learned.FEATURES] for q in train_queries for r in q["rows"]],
        dtype=np.float32,
    )
    y = np.asarray(
        [int(r["marginal_gain"] > 0) for q in train_queries for r in q["rows"]],
        dtype=np.int32,
    )
    model = lgb.LGBMClassifier(
        n_estimators=200, learning_rate=0.05, num_leaves=15,
        min_child_samples=20, subsample=0.85, colsample_bytree=0.85,
        reg_lambda=1.0, random_state=seed, n_jobs=2, verbose=-1,
        is_unbalance=True,
    )
    model.fit(X, y)
    return model


def predict_selected(model, query, count=10):
    X = np.asarray(
        [[r[k] for k in learned.FEATURES] for r in query["rows"]], dtype=np.float32
    )
    scores = model.predict_proba(X)[:, 1]
    order = sorted(range(len(scores)), key=lambda i: (-float(scores[i]), i))
    return [query["rows"][i]["index"] for i in order[:count]]


def evaluate_dataset(dataset, data):
    train = [q for ds in data if ds != dataset for q in data[ds]]
    model = train_membership(train)
    per_query = []
    for q in data[dataset]:
        docs, dense, rel = q["docs"], q["dense"], q["rel"]
        e5rank, bmrank = q["e5rank"], q["bmrank"]
        selected = predict_selected(model, q)
        pools = {
            "sequential": list(range(40)),
            "rrf_k40": global_selection(docs, e5rank, bmrank, 40),
            "utility_k40": list(range(30)) + selected,
        }
        row = {"qid": q["qid"], "selected_tail": selected}
        for name, pool in pools.items():
            row[name + "_pure_bge"] = pool_ndcg(docs, dense, np.asarray(q["bge"]), pool, rel)
            row[name + "_e5_bge"] = pool_ndcg(
                docs, dense, np.asarray(q["bge"]), pool, rel, e5rank=e5rank
            )
            if q.get("qwen") is not None:
                row[name + "_pure_qwen"] = pool_ndcg(
                    docs, dense, np.asarray(q["qwen"]), pool, rel
                )
                row[name + "_e5_qwen"] = pool_ndcg(
                    docs, dense, np.asarray(q["qwen"]), pool, rel, e5rank=e5rank
                )
        per_query.append(row)
    summary = {"dataset": dataset, "queries": len(per_query),
               "training_datasets": [d for d in data if d != dataset],
               "target": "positive_marginal_ndcg_gain_added_to_K30_BGE_E5"}
    keys = [k for k in per_query[0] if k.startswith(("sequential", "rrf", "utility"))]
    for key in keys:
        summary[key] = float(np.mean([r[key] for r in per_query]))
    for base in ("sequential", "rrf_k40"):
        for model_name in ("bge", "qwen"):
            for fusion in ("pure", "e5"):
                key = f"utility_k40_{fusion}_{model_name}"
                ref = f"{base}_{fusion}_{model_name}"
                summary[f"utility_vs_{base}_{fusion}_{model_name}"] = bootstrap(
                    [r[key] - r[ref] for r in per_query]
                )
    return {"dataset": dataset, "queries": len(per_query),
            "report_audit": data[dataset][0].get("report_audit"),
            "summaries": summary, "per_query": per_query}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dense", action="append", required=True)
    ap.add_argument("--e5", action="append", required=True)
    ap.add_argument("--bm25", action="append", required=True)
    ap.add_argument("--qwen", action="append", required=True)
    ap.add_argument("--qrels", action="append", default=[])
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    names = ["fiqa", "nfcorpus", "scifact"]
    data = {}
    for i, ds in enumerate(names):
        dpath = Path(args.dense[i]) if len(args.dense) == 3 else Path(args.dense[0])
        epath = Path(args.e5[i]) if len(args.e5) == 3 else Path(args.e5[0])
        bpath = Path(args.bm25[i]) if len(args.bm25) == 3 else Path(args.bm25[0])
        qpath = Path(args.qwen[i]) if len(args.qwen) == 3 else Path(args.qwen[0])
        qrpath = args.qrels[i] if len(args.qrels) == 3 else (args.qrels[0] if args.qrels else None)
        audit = audit_reranker_pair(dpath, qpath)
        queries = add_gain_labels(
            learned.feature_table(ds, dpath, epath, bpath, qrpath)
        )
        qwen_rows = learned.rows_by_qid(qpath)
        for q in queries:
            qr = qwen_rows.get(q["qid"])
            if qr is None or "bge" not in qr:
                continue
            qm = learned.score_map(qr)
            if all(d in qm for d in q["docs"]):
                q["qwen"] = [qm[d] for d in q["docs"]]
        for q in queries:
            q["report_audit"] = audit
        data[ds] = queries
    out = {ds: evaluate_dataset(ds, data) for ds in names}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({ds: v["summaries"] for ds, v in out.items()},
                     ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
