#!/usr/bin/env python3
"""BM25-restricted candidate-pool probe for an unseen BEIR collection.

This is a deliberately labelled fallback when full-corpus dense encoding is
not affordable on a shared GPU: BM25 top-100 per query defines the candidate
pool, and mxbai/E5/BGE/Qwen scores are computed only inside that pool.  The
frozen three-way RRF selector is unchanged, but the pool is NOT mxbai's
open-corpus top-100, so this is not a replacement for the full protocol.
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
from transformers import AutoModel, AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from external_depth_calibration import encode_dense, pick_device, score_ce, score_qwen_pairs, peak_memory, reset_peak_memory  # noqa: E402
from new_dataset_pipeline import MXB_PREFIX, extract  # noqa: E402


def load_gz(path):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as f:
        return json.load(f)


def save_gz(path, obj):
    with gzip.open(path, "wt", encoding="utf-8", compresslevel=6) as f:
        json.dump(obj, f, ensure_ascii=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", type=Path, required=True)
    ap.add_argument("--bm25", type=Path, required=True)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--mxbai", type=Path, required=True)
    ap.add_argument("--e5", type=Path, required=True)
    ap.add_argument("--bge", type=Path, required=True)
    ap.add_argument("--qwen", type=Path)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--dense-batch", type=int, default=16)
    ap.add_argument("--ce-batch", type=int, default=8)
    ap.add_argument("--max-length", type=int, default=512)
    ap.add_argument("--qwen-max-length", type=int, default=1024)
    args = ap.parse_args()
    root, corpus, all_queries, qrels = extract(args.zip, args.work)
    queries = {str(q["_id"]): str(q.get("text", "")) for q in all_queries if str(q["_id"]) in qrels}
    bm = load_gz(args.bm25)
    qids = [q for q in sorted(queries, key=lambda x: (0, int(x)) if x.isdigit() else (1, x)) if q in bm]
    doc_ids = [str(d["_id"]) for d in corpus]
    texts = {str(d["_id"]): (str(d.get("title", "")) + " " + str(d.get("text", ""))).strip() for d in corpus}
    pool = {q: [str(d) for d in bm[q]["docs"]] for q in qids}
    union = sorted({d for ds in pool.values() for d in ds})
    print(f"queries={len(qids)} bm25_pool_union={len(union)}", flush=True)
    summary = {"dataset": args.dataset, "protocol": "BM25 top-100 candidate pool; dense/reranker scores only within pool",
               "queries": len(qids), "pool_union": len(union), "timings_sec": {}, "device": args.device}
    device = pick_device(args.device)
    reset_peak_memory(device)
    # mxbai on the union
    mt = AutoTokenizer.from_pretrained(args.mxbai, local_files_only=True)
    mm = AutoModel.from_pretrained(args.mxbai, local_files_only=True, torch_dtype=torch.float16).to(device).eval()
    t0 = time.perf_counter()
    dvecs, _ = encode_dense([texts[d] for d in union], mm, mt, device, args.dense_batch, args.max_length)
    qvecs, _ = encode_dense([MXB_PREFIX + queries[q] for q in qids], mm, mt, device, args.dense_batch, args.max_length)
    union_index = {d: i for i, d in enumerate(union)}
    mx = {q: {"docs": [], "scores": []} for q in qids}
    for qi, q in enumerate(qids):
        ids = [union_index[d] for d in pool[q]]
        sc = (qvecs[qi:qi + 1] @ dvecs[ids].T)[0]
        order = np.argsort(-sc, kind="stable")
        mx[q] = {"docs": [pool[q][int(i)] for i in order], "scores": [float(sc[int(i)]) for i in order]}
    summary["timings_sec"]["mxbai_pool_encode_and_rank"] = time.perf_counter() - t0
    del mm, mt, dvecs, qvecs
    torch.cuda.empty_cache()
    # E5 on the union
    et = AutoTokenizer.from_pretrained(args.e5, local_files_only=True)
    em = AutoModel.from_pretrained(args.e5, local_files_only=True, torch_dtype=torch.float16).to(device).eval()
    t0 = time.perf_counter()
    ed, _ = encode_dense(["passage: " + texts[d] for d in union], em, et, device, args.dense_batch, args.max_length)
    eq, _ = encode_dense(["query: " + queries[q] for q in qids], em, et, device, args.dense_batch, args.max_length)
    e5 = {}
    for qi, q in enumerate(qids):
        ids = [union_index[d] for d in pool[q]]
        sc = (eq[qi:qi + 1] @ ed[ids].T)[0]
        order = np.argsort(-sc, kind="stable")
        e5[q] = [pool[q][int(i)] for i in order]
    summary["timings_sec"]["e5_pool_encode_and_rank"] = time.perf_counter() - t0
    del em, et, ed, eq
    torch.cuda.empty_cache()

    # rerankers on the mxbai-ordered BM25 pool (100 pairs/query)
    rerank = {}
    for name, path, maxlen in (("bge", args.bge, args.max_length), ("qwen", args.qwen, args.qwen_max_length)):
        if not path:
            continue
        pairs = []
        for q in qids:
            for d in mx[q]["docs"]:
                pairs.append((queries[q], texts[d]))
        if name == "qwen":
            tok = AutoTokenizer.from_pretrained(path, padding_side="left", local_files_only=True)
            model = AutoModelForCausalLM.from_pretrained(path, local_files_only=True, torch_dtype=torch.float16).to(device).eval()
            scorer, run_maxlen = score_qwen_pairs, args.qwen_max_length
        else:
            tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
            model = AutoModelForSequenceClassification.from_pretrained(path, local_files_only=True, torch_dtype=torch.float16).to(device).eval()
            scorer, run_maxlen = score_ce, maxlen
        t0 = time.perf_counter(); chunks = []; tokens = 0
        for start in range(0, len(pairs), 2048):
            s, _, ntok = scorer(pairs[start:start + 2048], model, tok, device, args.ce_batch, run_maxlen)
            chunks.append(np.asarray(s, dtype=np.float64).reshape(-1)); tokens += ntok
            print(f"{name} {start + len(s)}/{len(pairs)} tokens={tokens} sec={time.perf_counter()-t0:.1f}", flush=True)
        scores = np.concatenate(chunks)
        rerank[name] = np.asarray(scores, float)
        summary["timings_sec"][f"{name}_rerank"] = time.perf_counter() - t0
        summary[f"{name}_pairs"] = len(pairs); summary[f"{name}_tokens"] = int(tokens)
        summary[f"{name}_peak_mib"] = float(peak_memory(device))
        del model, tok
        torch.cuda.empty_cache()

    rows = []; off = 0
    for q in qids:
        docs = mx[q]["docs"]; n = len(docs)
        base = {"qid": q, "rel": {str(d): int(g) for d, g in qrels[q].items()},
                "mxbai_docs": docs, "mxbai_dense": mx[q]["scores"],
                "bm25_docs": pool[q], "bm25_dense": bm[q].get("scores", []),
                "e5_docs": e5[q]}
        for name, scores in rerank.items():
            base[f"mxbai_{name}"] = [float(x) for x in scores[off:off + n]]
        off += n
        rows.append(base)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    save_gz(args.out_dir / f"{args.dataset}_mxbai_report.json.gz", {"dataset": args.dataset, "protocol": summary["protocol"], "rows": rows})
    save_gz(args.out_dir / f"{args.dataset}_e5_report.json.gz", {"dataset": args.dataset, "protocol": summary["protocol"],
           "rows": [{"qid": q, "docs": e5[q]} for q in qids]})
    if "qwen" in rerank:
        save_gz(args.out_dir / f"{args.dataset}_qwen_report.json.gz", {"dataset": args.dataset, "protocol": summary["protocol"],
               "rows": [{"qid": r["qid"], "docs": r["mxbai_docs"], "bge": r["mxbai_qwen"]} for r in rows]})
    summary["peak_mib"] = float(peak_memory(device))
    summary["files"] = {"mxbai_report": str(args.out_dir / f"{args.dataset}_mxbai_report.json.gz"),
                        "e5_report": str(args.out_dir / f"{args.dataset}_e5_report.json.gz")}
    if "qwen" in rerank:
        summary["files"]["qwen_report"] = str(args.out_dir / f"{args.dataset}_qwen_report.json.gz")
    (args.out_dir / f"{args.dataset}_pool_probe_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1), flush=True)


if __name__ == "__main__":
    main()
