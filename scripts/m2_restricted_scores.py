#!/usr/bin/env python3
"""Server-side restricted-pool score computation for M2.

Given per-query mxbai top-100 and BM25 top-100 pools, encode the whole corpus
with mxbai and E5 using the frozen primary recipes, build the deterministic
BM25 index (new_dataset_pipeline.BM25), and save raw dot products / BM25
scores for every document in both pools.  The local m2_protocol_controls.py
turns these scores into full-corpus versus within-pool ranks and evaluates the
four protocols (A/B/C/D) with the same reranker scores.

This script does not use qrels for scoring or choose methods; it computes
scores on the candidate sets provided in --requests.
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from external_depth_calibration import encode_dense, pick_device  # noqa: E402
from new_dataset_pipeline import BM25, extract  # noqa: E402


def load_json(path):
    if str(path).endswith(".gz"):
        with gzip.open(path, "rt", encoding="utf-8") as f:
            return json.load(f)
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--zip", type=Path, required=True)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--requests", type=Path, required=True)
    ap.add_argument("--mxbai", type=Path, required=True)
    ap.add_argument("--e5", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--max-length", type=int, default=512)
    args = ap.parse_args()
    device = pick_device(args.device)
    root, corpus_rows, query_rows, qrels = extract(args.zip, args.work)
    corpus = {str(d["_id"]): d for d in corpus_rows}
    if len(corpus) != len(corpus_rows):
        raise ValueError("duplicate corpus ID")
    doc_ids = sorted(corpus)
    doc_idx = {d: i for i, d in enumerate(doc_ids)}
    queries = {str(q["_id"]): str(q.get("text", "")) for q in query_rows}
    req = load_json(args.requests)
    rows = req["rows"]
    qids = [str(r["qid"]) for r in rows]
    for r in rows:
        if str(r["qid"]) not in queries:
            raise SystemExit(f"missing query {r['qid']}")
        for key in ("mxbai_pool_docs", "bm25_pool_docs"):
            if len(r[key]) != 100 or len(set(r[key])) != 100:
                raise SystemExit(f"{r['qid']} {key}: expected 100 unique docs")
            missing = [d for d in r[key] if str(d) not in doc_idx]
            if missing:
                raise SystemExit(f"{r['qid']} {key}: unknown docs {missing[:3]}")

    started = time.perf_counter()
    timings = {}
    # mxbai: title + text, query instruction; matches external_depth_calibration.
    mx_docs = [(str(corpus[d].get("title", "")) + " " + str(corpus[d].get("text", ""))).strip()
               for d in doc_ids]
    mx_tok = AutoTokenizer.from_pretrained(str(args.mxbai), local_files_only=True)
    mx_model = AutoModel.from_pretrained(str(args.mxbai), local_files_only=True,
                                         torch_dtype=torch.float16).to(device).eval()
    mx_doc_emb, mx_doc_sec = encode_dense(mx_docs, mx_model, mx_tok, device,
                                           args.batch, args.max_length)
    mx_q_texts = ["Represent this sentence for searching relevant passages: " + queries[q]
                  for q in qids]
    mx_q_emb, mx_q_sec = encode_dense(mx_q_texts, mx_model, mx_tok, device,
                                       args.batch, args.max_length)
    timings["mxbai_docs_sec"] = mx_doc_sec
    timings["mxbai_queries_sec"] = mx_q_sec
    del mx_model
    torch.cuda.empty_cache()

    # E5: passage: title + text, query: text; matches e5_depth_transfer.
    e5_docs = [f"passage: {corpus[d].get('title', '')} {corpus[d].get('text', '')}".strip()
               for d in doc_ids]
    e5_tok = AutoTokenizer.from_pretrained(str(args.e5), local_files_only=True)
    e5_model = AutoModel.from_pretrained(str(args.e5), local_files_only=True,
                                         torch_dtype=torch.float16).to(device).eval()
    e5_doc_emb, e5_doc_sec = encode_dense(e5_docs, e5_model, e5_tok, device,
                                           args.batch, args.max_length)
    e5_q_emb, e5_q_sec = encode_dense(["query: " + queries[q] for q in qids],
                                       e5_model, e5_tok, device, args.batch, args.max_length)
    timings["e5_docs_sec"] = e5_doc_sec
    timings["e5_queries_sec"] = e5_q_sec
    del e5_model
    torch.cuda.empty_cache()

    t0 = time.perf_counter()
    # Dense vectors are in sorted ID order. BM25 must use the same index.
    bm = BM25([corpus[d] for d in doc_ids])
    bm_seconds = time.perf_counter() - t0

    out_rows = []
    for i, r in enumerate(rows):
        q = qids[i]
        t0 = time.perf_counter()
        bm_scores = bm.scores(queries[q])
        bm_seconds += time.perf_counter() - t0
        entry = {"qid": q, "mxbai_pool_docs": [str(d) for d in r["mxbai_pool_docs"]],
                 "bm25_pool_docs": [str(d) for d in r["bm25_pool_docs"]]}
        for pool_key, prefix in (("mxbai_pool_docs", "mxbai_pool"),
                                 ("bm25_pool_docs", "bm25_pool")):
            docs = [str(d) for d in r[pool_key]]
            idxs = np.asarray([doc_idx[d] for d in docs], dtype=np.int64)
            entry[prefix + "_mxbai_scores"] = (
                mx_doc_emb[idxs] @ mx_q_emb[i]).astype(float).tolist()
            entry[prefix + "_e5_scores"] = (
                e5_doc_emb[idxs] @ e5_q_emb[i]).astype(float).tolist()
            entry[prefix + "_bm25_scores"] = [
                float(bm_scores[j]) for j in idxs
            ]
        out_rows.append(entry)

    timings["bm25_index_and_scores_sec"] = bm_seconds
    payload = {
        "dataset": args.dataset,
        "protocol": {
            "scope": "raw corpus scores restricted to supplied pools; qrels unused",
            "bm25_alignment": "doc-id-v2",
            "mxbai_docs": "title + text; mean pooling; query instruction prefix",
            "e5_docs": "passage: title + text; mean pooling; query: prefix",
            "bm25": "new_dataset_pipeline.BM25 k1=0.9 b=0.4; lowercase regex tokenizer",
            "queries": len(qids),
        },
        "timings_sec": timings,
        "corpus_docs": len(doc_ids),
        "device": str(device),
        "max_length": args.max_length,
        "rows": out_rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.out, "wt", encoding="utf-8") as f:
        json.dump(payload, f)
    print(json.dumps({k: v for k, v in payload.items() if k != "rows"}, indent=1))
    print("wrote", args.out, flush=True)


if __name__ == "__main__":
    main()
