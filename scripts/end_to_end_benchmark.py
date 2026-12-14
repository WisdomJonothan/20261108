#!/usr/bin/env python3
"""Component-level end-to-end timing benchmark on a BEIR collection.

Real measurements are recorded for BM25 scoring, mxbai and E5 corpus/query
encoding + dense retrieval, three-way RRF selection, and BGE/Qwen reranking at
K=25 and K=100.  The "composed" latency sums the measured per-query stages;
it is explicitly labelled because the CUDA models were benchmarked one at a
time under a shared GPU.  CPU concurrency is measured for BM25 + selection.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from external_depth_calibration import encode_dense, pick_device, score_ce, score_qwen_pairs, peak_memory, reset_peak_memory  # noqa: E402
from new_dataset_pipeline import BM25, MXB_PREFIX, extract, topk  # noqa: E402
from selection_common import global_selection  # noqa: E402


def pct(values, p):
    if not values:
        return None
    values = sorted(float(x) for x in values)
    i = min(len(values) - 1, max(0, int(round((len(values) - 1) * p))))
    return values[i]


def timing_summary(values):
    return {
        "n": len(values), "mean_ms": 1000 * statistics.mean(values),
        "p50_ms": 1000 * pct(values, 0.5), "p95_ms": 1000 * pct(values, 0.95),
        "min_ms": 1000 * min(values), "max_ms": 1000 * max(values),
    }


def model_bytes(path):
    return sum(p.stat().st_size for p in Path(path).rglob("*") if p.is_file())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", type=Path, required=True)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--mxbai", type=Path, required=True)
    ap.add_argument("--e5", type=Path, required=True)
    ap.add_argument("--bge", type=Path)
    ap.add_argument("--qwen", type=Path)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--num-queries", type=int, default=20)
    ap.add_argument("--dense-batch", type=int, default=16)
    ap.add_argument("--ce-batch", type=int, default=16)
    ap.add_argument("--max-length", type=int, default=512)
    ap.add_argument("--qwen-max-length", type=int, default=1024)
    ap.add_argument("--topk", type=int, default=100)
    ap.add_argument("--concurrency", default="1,2,4")
    args = ap.parse_args()
    root, corpus, all_queries, qrels = extract(args.zip, args.work)
    queries = {str(q["_id"]): str(q.get("text", "")) for q in all_queries if str(q["_id"]) in qrels}
    qids = sorted(queries, key=lambda x: (0, int(x)) if x.isdigit() else (1, x))[: args.num_queries]
    doc_ids = [str(d["_id"]) for d in corpus]
    doc_text = [(str(d.get("title", "")) + " " + str(d.get("text", ""))).strip() for d in corpus]
    index = {d: i for i, d in enumerate(doc_ids)}
    concurrency = [int(x) for x in args.concurrency.split(",") if x.strip()]
    device = pick_device(args.device)
    result = {
        "dataset": args.dataset, "corpus": len(corpus), "queries": len(qids),
        "device": str(device), "shared_gpu_note": "CUDA models benchmarked sequentially on a shared GPU; other tenants were active",
        "stages": {},
    }

    # ---------------- BM25 ----------------
    t0 = time.perf_counter()
    bm = BM25(corpus)
    result["stages"]["bm25"] = {"index_build_sec": time.perf_counter() - t0}
    bm_top = {}
    bm_lat = []
    for q in qids:
        s = time.perf_counter()
        sc = bm.scores(queries[q])
        idx = topk(sc, args.topk)
        bm_top[q] = [doc_ids[int(i)] for i in idx]
        bm_lat.append(time.perf_counter() - s)
    result["stages"]["bm25"]["query"] = timing_summary(bm_lat)
    result["stages"]["bm25"]["concurrency"] = {}
    for workers in concurrency:
        def one(q):
            s = time.perf_counter()
            sc = bm.scores(queries[q])
            topk(sc, args.topk)
            return time.perf_counter() - s
        t = time.perf_counter()
        with ThreadPoolExecutor(max_workers=workers) as ex:
            lat = list(ex.map(one, qids))
        elapsed = time.perf_counter() - t
        result["stages"]["bm25"]["concurrency"][str(workers)] = {
            "elapsed_sec": elapsed, "throughput_qps": len(qids) / elapsed,
            "p50_ms": 1000 * pct(lat, 0.5), "p95_ms": 1000 * pct(lat, 0.95),
        }

    # ---------------- dense retrieval ----------------
    dense_info = {}
    for name, model_path, prefix, qprefix in (
        ("mxbai", args.mxbai, "", MXB_PREFIX),
        ("e5", args.e5, "passage: ", "query: "),
    ):
        model = AutoModel.from_pretrained(model_path, local_files_only=True, torch_dtype=torch.float16).to(device).eval()
        tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        reset_peak_memory(device)
        dvecs, build_sec = encode_dense(
            [prefix + t for t in doc_text], model, tok, device, args.dense_batch, args.max_length
        )
        qlat, rlat = [], []
        top_docs = {}
        for q in qids:
            s = time.perf_counter()
            qv, _ = encode_dense([qprefix + queries[q]], model, tok, device, 1, args.max_length)
            qlat.append(time.perf_counter() - s)
            s = time.perf_counter()
            sims = (qv @ dvecs.T)[0].astype(np.float32)
            idx = topk(sims, args.topk)
            rlat.append(time.perf_counter() - s)
            top_docs[q] = [doc_ids[int(i)] for i in idx]
        dense_info[name] = {
            "corpus_encode_sec": build_sec, "corpus_docs": len(corpus),
            "query_encode": timing_summary(qlat), "query_retrieval": timing_summary(rlat),
            "peak_mib": float(peak_memory(device)),
            "docs_top100": top_docs,
        }
        result["stages"][name] = {k: v for k, v in dense_info[name].items() if k != "docs_top100"}
        result["stages"][name]["corpus_embedding_bytes_float32"] = int(dvecs.nbytes)
        del model, tok, dvecs
        torch.cuda.empty_cache()

    # ---------------- selection ----------------
    e5_rank = {q: {d: i + 1 for i, d in enumerate(dense_info["e5"]["docs_top100"][q])} for q in qids}
    bm_rank = {q: {d: i + 1 for i, d in enumerate(bm_top[q])} for q in qids}
    sel_indices = {}
    sel_lat = []
    for q in qids:
        docs = dense_info["mxbai"]["docs_top100"][q]
        s = time.perf_counter()
        selected = global_selection(docs, e5_rank[q], bm_rank[q], 25)
        sel_indices[q] = selected
        sel_lat.append(time.perf_counter() - s)
    result["stages"]["selection"] = {"query": timing_summary(sel_lat)}
    result["stages"]["selection"]["concurrency"] = {}
    for workers in concurrency:
        def one(q):
            docs = dense_info["mxbai"]["docs_top100"][q]
            s = time.perf_counter()
            global_selection(docs, e5_rank[q], bm_rank[q], 25)
            return time.perf_counter() - s
        t = time.perf_counter()
        with ThreadPoolExecutor(max_workers=workers) as ex:
            lat = list(ex.map(one, qids))
        elapsed = time.perf_counter() - t
        result["stages"]["selection"]["concurrency"][str(workers)] = {
            "elapsed_sec": elapsed, "throughput_qps": len(qids) / elapsed,
            "p50_ms": 1000 * pct(lat, 0.5), "p95_ms": 1000 * pct(lat, 0.95),
        }

    # ---------------- rerankers ----------------
    rerank_info = {}
    for name, model_path, maxlen in (
        ("bge", args.bge, args.max_length),
        ("qwen", args.qwen, args.qwen_max_length),
    ):
        if not model_path:
            continue
        if name == "qwen":
            tok = AutoTokenizer.from_pretrained(model_path, padding_side="left", local_files_only=True)
            model = AutoModelForCausalLM.from_pretrained(
                model_path, local_files_only=True, torch_dtype=torch.float16
            ).to(device).eval()
            scorer = score_qwen_pairs
        else:
            tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
            model = AutoModelForSequenceClassification.from_pretrained(
                model_path, local_files_only=True, torch_dtype=torch.float16
            ).to(device).eval()
            scorer = score_ce
        reset_peak_memory(device)
        lat25, lat100, tok25, tok100 = [], [], 0, 0
        for q in qids:
            mx = dense_info["mxbai"]["docs_top100"][q]
            pairs25 = [(queries[q], doc_text[index[mx[i]]]) for i in sel_indices[q]]
            pairs100 = [(queries[q], doc_text[index[d]]) for d in mx]
            s = time.perf_counter()
            _, _, n25 = scorer(pairs25, model, tok, device, args.ce_batch, maxlen)
            lat25.append(time.perf_counter() - s); tok25 += n25
            s = time.perf_counter()
            _, _, n100 = scorer(pairs100, model, tok, device, args.ce_batch, maxlen)
            lat100.append(time.perf_counter() - s); tok100 += n100
        rerank_info[name] = {
            "k25": timing_summary(lat25), "k100": timing_summary(lat100),
            "pairs_k25": len(qids) * 25, "pairs_k100": len(qids) * args.topk,
            "tokens_k25": int(tok25), "tokens_k100": int(tok100),
            "peak_mib": float(peak_memory(device)),
            "max_length": maxlen,
        }
        result["stages"][f"rerank_{name}"] = rerank_info[name]
        del model, tok
        torch.cuda.empty_cache()

    # ---------------- composed per-query latency ----------------
    # per-query component latencies from the independently measured runs are
    # not retained per query above, so compose using the measured p50 values;
    # the JSON also contains each component distribution.
    composed = {}
    for rr in ("bge", "qwen"):
        if rr not in rerank_info:
            continue
        for k in (25, 100):
            per = []
            # approximate start with the measured mean; full per-query arrays
            # are in the component summaries, so the user can recompute a
            # distribution if desired.  This field is a stage-sum point estimate.
            total = (
                result["stages"]["bm25"]["query"]["mean_ms"]
                + result["stages"]["mxbai"]["query_encode"]["mean_ms"]
                + result["stages"]["mxbai"]["query_retrieval"]["mean_ms"]
                + result["stages"]["e5"]["query_encode"]["mean_ms"]
                + result["stages"]["e5"]["query_retrieval"]["mean_ms"]
                + result["stages"]["selection"]["query"]["mean_ms"]
                + rerank_info[rr][f"k{k}"]["mean_ms"]
            )
            composed[f"{rr}_k{k}_mean_ms"] = total
    result["composed_stage_sum_ms"] = composed
    result["composed_note"] = "sum of independent stage mean latencies; not a simultaneously loaded single-pass measurement"
    result["storage"] = {
        "zip_bytes": args.zip.stat().st_size,
        "corpus_jsonl_bytes": (root / "corpus.jsonl").stat().st_size,
        "mxbai_model_bytes": model_bytes(args.mxbai),
        "e5_model_bytes": model_bytes(args.e5),
        "bge_model_bytes": model_bytes(args.bge) if args.bge else None,
        "qwen_model_bytes": model_bytes(args.qwen) if args.qwen else None,
        "dense_index_note": "dense embeddings are float32 arrays returned by encode_dense; corpus_embedding_bytes_float32 records the in-memory dense index size; no persistent dense index was written",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=1), flush=True)


if __name__ == "__main__":
    main()
