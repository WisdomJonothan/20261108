#!/usr/bin/env python3
"""Leave-one-dataset-out learned selector for the 31--100 tail.

The selector uses only first-stage signals (mxbai scores, E5 rank, BM25 rank)
and qrels for training labels.  It never sees the reranker score.  For each
dataset it trains on the other two datasets and selects ten tail documents;
the fixed mxbai top-30 is retained so the comparison is at the same K=40
budget as the selective-expansion experiment.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from depth_analysis_common import load_qrels  # noqa: E402
from selection_common import (  # noqa: E402
    bootstrap,
    global_selection,
    pool_ndcg,
    rank_map,
    rows_by_qid,
    score_map,
    triple_rrf_scores,
)


def load_report(path):
    import gzip
    with (gzip.open(path, "rt", encoding="utf-8") if str(path).endswith(".gz")
          else open(path, encoding="utf-8")) as f:
        return json.load(f)


def feature_table(dataset, dense_report, e5_report, bm25_report, qrels_path):
    dense_rows = rows_by_qid(dense_report)
    e5_rows = rows_by_qid(e5_report)
    bm_rows = rows_by_qid(bm25_report)
    qrels = load_qrels(dataset, qrels_path)
    queries = []
    for qid in sorted(set(dense_rows) & set(e5_rows) & set(bm_rows) & set(qrels)):
        dr = dense_rows[qid]
        docs = [str(d) for d in dr["docs"]][:100]
        if len(docs) < 100:
            continue
        dense = np.asarray(dr["dense"], dtype=float)[:100]
        e5rank = rank_map(e5_rows[qid])
        bmrank = rank_map(bm_rows[qid])
        rrf = triple_rrf_scores(docs, e5rank, bmrank)
        rel = {str(d): int(g) for d, g in qrels[qid].items()}
        z = (dense - dense.mean()) / (dense.std() or 1.0)
        rows = []
        for i in range(30, 100):
            d = docs[i]
            er = e5rank.get(d, 101)
            br = bmrank.get(d, 101)
            rows.append({
                "qid": qid,
                "index": i,
                "doc": d,
                "mxbai_rank": i + 1,
                "mxbai_rank_frac": i / 99.0,
                "mxbai_z": float(z[i]),
                "e5_rank": er,
                "bm25_rank": br,
                "e5_inv": 1.0 / (60.0 + er) if er <= 100 else 0.0,
                "bm25_inv": 1.0 / (60.0 + br) if br <= 100 else 0.0,
                "rrf": float(rrf[i]),
                "gap_e5": er - (i + 1),
                "gap_bm25": br - (i + 1),
                "e5_present": int(er <= 100),
                "bm25_present": int(br <= 100),
                "label": int(rel.get(d, 0) > 0),
            })
        queries.append({"qid": qid, "docs": docs, "dense": dense, "rel": rel,
                        "e5rank": e5rank, "bmrank": bmrank, "rows": rows,
                        "bge": list(dr["bge"])[:100]})
    return queries


FEATURES = ["mxbai_rank", "mxbai_rank_frac", "mxbai_z", "e5_rank", "bm25_rank",
            "e5_inv", "bm25_inv", "rrf", "gap_e5", "gap_bm25",
            "e5_present", "bm25_present"]


def matrix(queries):
    X, y, groups = [], [], []
    for q in queries:
        for r in q["rows"]:
            X.append([r[k] for k in FEATURES])
            y.append(r["label"])
        groups.append(len(q["rows"]))
    return np.asarray(X, dtype=np.float32), np.asarray(y, dtype=np.int32), groups


def train_model(train_queries, seed=20261214):
    import lightgbm as lgb
    X, y, groups = matrix(train_queries)
    model = lgb.LGBMRanker(
        objective="lambdarank", metric="ndcg", ndcg_eval_at=[10],
        n_estimators=300, learning_rate=0.04, num_leaves=15,
        min_child_samples=50, subsample=0.85, colsample_bytree=0.85,
        reg_lambda=1.0, random_state=seed, n_jobs=2, verbose=-1,
    )
    model.fit(X, y, group=groups)
    return model


def predict_selected(model, query, count=10):
    import lightgbm as lgb
    X = np.asarray([[r[k] for k in FEATURES] for r in query["rows"]], dtype=np.float32)
    scores = model.predict(X)
    order = sorted(range(len(scores)), key=lambda i: (-float(scores[i]), i))
    return [query["rows"][i]["index"] for i in order[:count]]


def evaluate(dataset, data):
    datasets = list(data)
    train = [q for ds in datasets if ds != dataset for q in data[ds]]
    model = train_model(train)
    per_query = []
    for q in data[dataset]:
        docs, dense, rel = q["docs"], q["dense"], q["rel"]
        e5rank, bmrank = q["e5rank"], q["bmrank"]
        selected = predict_selected(model, q)
        pools = {
            "sequential": list(range(40)),
            "rrf_k40": global_selection(docs, e5rank, bmrank, 40),
            "learned_k40": list(range(30)) + selected,
        }
        row = {"qid": q["qid"], "selected_tail": selected}
        for name, pool in pools.items():
            row[name + "_pure_bge"] = pool_ndcg(docs, dense, np.asarray(q["bge"]), pool, rel)
            row[name + "_e5_bge"] = pool_ndcg(docs, dense, np.asarray(q["bge"]), pool, rel, e5rank=e5rank)
            if q.get("qwen") is not None:
                row[name + "_pure_qwen"] = pool_ndcg(docs, dense, np.asarray(q["qwen"]), pool, rel)
                row[name + "_e5_qwen"] = pool_ndcg(docs, dense, np.asarray(q["qwen"]), pool, rel, e5rank=e5rank)
        per_query.append(row)
    summary = {"dataset": dataset, "queries": len(per_query),
               "training_datasets": [d for d in datasets if d != dataset]}
    for key in [k for k in per_query[0] if k.startswith(("sequential", "rrf", "learned"))]:
        vals = [r[key] for r in per_query]
        summary[key] = float(np.mean(vals))
    for name in ("sequential", "rrf_k40"):
        for model in ("bge", "qwen"):
            for fusion in ("pure", "e5"):
                key = f"learned_k40_{fusion}_{model}"
                base = f"{name}_{fusion}_{model}"
                summary[f"learned_vs_{name}_{fusion}_{model}"] = bootstrap(
                    [r[key] - r[base] for r in per_query]
                )
    return {"dataset": dataset, "queries": len(per_query), "summaries": summary,
            "per_query": per_query}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True,
                    choices=["fiqa", "nfcorpus", "scifact", "all"])
    ap.add_argument("--dense", action="append", default=[])
    ap.add_argument("--e5", action="append", default=[])
    ap.add_argument("--bm25", action="append", default=[])
    ap.add_argument("--qwen", action="append", default=[])
    ap.add_argument("--qrels", action="append", default=[])
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    # The caller passes three aligned triples (dense, e5, bm25, qwen), in the
    # order fiqa, nfcorpus, scifact.
    datasets = ["fiqa", "nfcorpus", "scifact"]
    names = ["fiqa", "nfcorpus", "scifact"]
    data = {}
    for i, ds in enumerate(names):
        dpath = Path(args.dense[i]) if len(args.dense) == 3 else Path(args.dense[0])
        epath = Path(args.e5[i]) if len(args.e5) == 3 else Path(args.e5[0])
        bpath = Path(args.bm25[i]) if len(args.bm25) == 3 else Path(args.bm25[0])
        qpath = Path(args.qwen[i]) if len(args.qwen) == 3 else (Path(args.qwen[0]) if args.qwen else None)
        qrpath = args.qrels[i] if len(args.qrels) == 3 else (args.qrels[0] if args.qrels else None)
        queries = feature_table(ds, dpath, epath, bpath, qrpath)
        qwen_rows = rows_by_qid(qpath) if qpath else {}
        for q in queries:
            qr = qwen_rows.get(q["qid"])
            if qr is not None and "bge" in qr:
                qm = score_map(qr)
                docs = q["docs"]
                if all(d in qm for d in docs):
                    q["qwen"] = [qm[d] for d in docs]
        data[ds] = queries
    out = {ds: evaluate(ds, data) for ds in (names if args.dataset == "all" else [args.dataset])}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({ds: v["summaries"] for ds, v in out.items()}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
