#!/usr/bin/env python3
"""Build frozen mxbai/BM25/E5 top-100 candidates for a BEIR-style collection.

The stages are resumable and deliberately separate the costly CPU BM25 build
from GPU encoding, so a long collection can be prepared while GPUs are busy.

Example:
  python scripts/new_dataset_pipeline.py --zip trec-covid.zip \
      --work /homeC/wujiaheng/RETECO/work/trec_covid_work \
      --out-dir /homeC/wujiaheng/RETECO/results/new_data \
      --mxbai ... --e5 ... --bge ... --dataset trec_covid \
      --stages bm25
"""
from __future__ import annotations

import argparse
import gc
import gzip
import json
import math
import re
import time
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer

from external_depth_calibration import encode_dense, pick_device, score_ce, score_qwen_pairs, peak_memory, reset_peak_memory

TOKEN_RE = re.compile(r"[a-z0-9]+")
MXB_PREFIX = "Represent this sentence for searching relevant passages: "


def tokenize(text):
    return TOKEN_RE.findall(str(text).lower())


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def load_qrels(path):
    qrels = {}
    with open(path, encoding="utf-8") as f:
        first = f.readline()
        if not first.startswith("query-id"):
            f.seek(0)
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            qid, docid, grade = str(parts[0]), str(parts[1]), float(parts[2])
            if grade > 0:
                qrels.setdefault(qid, {})[docid] = int(grade) if grade.is_integer() else grade
    return qrels


class BM25:
    def __init__(self, docs, k1=0.9, b=0.4):
        self.k1, self.b = k1, b
        texts = [
            (str(d.get("title", "")) + " " + str(d.get("text", ""))).strip()
            for d in docs
        ]
        df = Counter()
        self.doc_len = np.empty(len(texts), dtype=np.float64)
        self.postings = {}
        for i, text in enumerate(texts):
            toks = tokenize(text)
            self.doc_len[i] = len(toks)
            df.update(set(toks))
            tf = Counter(toks)
            for w, f in tf.items():
                self.postings.setdefault(w, []).append((i, f))
        self.avgdl = float(self.doc_len.mean()) if len(self.doc_len) else 0.0
        n = len(texts)
        self.idf = {w: math.log(1.0 + (n - c + 0.5) / (c + 0.5)) for w, c in df.items()}
        self.n = n

    def scores(self, query):
        q = set(tokenize(query))
        out = np.zeros(self.n, dtype=np.float64)
        for w in q:
            idf = self.idf.get(w)
            if idf is None:
                continue
            for i, f in self.postings[w]:
                denom = f + self.k1 * (
                    1.0 - self.b + self.b * self.doc_len[i] / (self.avgdl or 1.0)
                )
                out[i] += idf * f * (self.k1 + 1.0) / denom
        return out


def topk(scores, k):
    k = min(k, len(scores))
    idx = np.argpartition(-scores, k - 1)[:k]
    return idx[np.argsort(-scores[idx], kind="mergesort")]


def save_gz(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as f:
        json.dump(payload, f)
    print(f"wrote {path} ({path.stat().st_size/1e6:.1f} MB)", flush=True)


def load_gz(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)


def extract(zip_path, work, root_expected=None):
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    marker = work / ".extracted"
    roots = [p for p in work.iterdir() if (p / "corpus.jsonl").exists()]
    if not marker.exists() or not roots:
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(work)
        marker.write_text("ok\n", encoding="utf-8")
        roots = [p for p in work.iterdir() if (p / "corpus.jsonl").exists()]
    if len(roots) != 1:
        raise SystemExit(f"expected one corpus.jsonl under {work}, got {roots}")
    root = roots[0]
    return root, read_jsonl(root / "corpus.jsonl"), read_jsonl(root / "queries.jsonl"), load_qrels(root / "qrels" / "test.tsv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", type=Path, required=True)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--mxbai", type=Path)
    ap.add_argument("--e5", type=Path)
    ap.add_argument("--bge", type=Path)
    ap.add_argument("--qwen", type=Path)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--dense-batch", type=int, default=8)
    ap.add_argument("--ce-batch", type=int, default=8)
    ap.add_argument("--max-length", type=int, default=512)
    ap.add_argument("--stages", default="all", help="comma list: bm25,dense,rerank,qwen or all")
    ap.add_argument("--max-queries", type=int, default=0)
    ap.add_argument("--limit-docs", type=int, default=0, help="debug only")
    args = ap.parse_args()
    stages = {"bm25", "dense", "rerank", "qwen"} if args.stages == "all" else {x.strip() for x in args.stages.split(",") if x.strip()}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    root, corpus, all_queries, qrels = extract(args.zip, args.work)
    print(f"dataset={args.dataset} corpus={len(corpus)} queries={len(all_queries)} qrels_queries={len(qrels)}", flush=True)
    if args.limit_docs:
        corpus = corpus[: args.limit_docs]
    queries = {str(q["_id"]): str(q.get("text", "")) for q in all_queries if str(q["_id"]) in qrels}
    qids = sorted(queries, key=lambda x: (0, int(x)) if x.isdigit() else (1, x))
    if args.max_queries:
        qids = qids[: args.max_queries]
    if not qids:
        raise SystemExit("no qrels queries")
    doc_ids = [str(d["_id"]) for d in corpus]
    doc_text = [
        (str(d.get("title", "")) + " " + str(d.get("text", ""))).strip()
        for d in corpus
    ]
    print(f"using corpus={len(corpus)} queries={len(qids)}", flush=True)
    summary = {"dataset": args.dataset, "corpus": len(corpus), "queries": len(qids),
               "qrels_pairs": sum(len(v) for v in qrels.values()), "timings_sec": {}}

    # ---------- BM25 ----------
    bm_path = args.out_dir / f"{args.dataset}_bm25_top100.json.gz"
    bm_map = None
    if "bm25" in stages:
        t0 = time.perf_counter()
        bm = BM25(corpus)
        print(f"bm25 index built {time.perf_counter()-t0:.1f}s", flush=True)
        bm_map = {}
        for qi, q in enumerate(qids):
            sc = bm.scores(queries[q])
            idx = topk(sc, 100)
            bm_map[q] = {"docs": [doc_ids[i] for i in idx], "scores": [float(sc[i]) for i in idx]}
            if (qi + 1) % 10 == 0:
                print(f"bm25 {qi+1}/{len(qids)} {time.perf_counter()-t0:.1f}s", flush=True)
        summary["timings_sec"]["bm25"] = time.perf_counter() - t0
        save_gz(bm_path, bm_map)
        del bm
        gc.collect()
    else:
        bm_map = load_gz(bm_path) if bm_path.exists() else None
    if bm_map is None and "rerank" in stages:
        raise SystemExit(f"missing {bm_path}; run bm25 stage first")

    # ---------- dense top100 ----------
    dense_path = args.out_dir / f"{args.dataset}_dense_top100.json.gz"
    dense_map = None
    if "dense" in stages:
        if not args.mxbai or not args.e5:
            raise SystemExit("--mxbai and --e5 required for dense stage")
        device = pick_device(args.device)
        dense_map = {}
        # mxbai
        t0 = time.perf_counter()
        mtok = AutoTokenizer.from_pretrained(args.mxbai, local_files_only=True)
        mmodel = AutoModel.from_pretrained(args.mxbai, local_files_only=True, torch_dtype=torch.float16).to(device).eval()
        dvecs, _ = encode_dense(doc_text, mmodel, mtok, device, args.dense_batch, args.max_length)
        qvecs, _ = encode_dense([MXB_PREFIX + queries[q] for q in qids], mmodel, mtok, device, args.dense_batch, args.max_length)
        sims = (qvecs @ dvecs.T).astype(np.float32)
        print(f"mxbai matrix {sims.shape} {time.perf_counter()-t0:.1f}s", flush=True)
        for qi, q in enumerate(qids):
            idx = topk(sims[qi], 100)
            dense_map.setdefault(q, {})["mxbai_docs"] = [doc_ids[i] for i in idx]
            dense_map[q]["mxbai_dense"] = [float(sims[qi, i]) for i in idx]
        summary["timings_sec"]["mxbai_embed_and_rank"] = time.perf_counter() - t0
        del mmodel, mtok, dvecs, qvecs, sims
        gc.collect(); torch.cuda.empty_cache()
        # E5
        t0 = time.perf_counter()
        etok = AutoTokenizer.from_pretrained(args.e5, local_files_only=True)
        emodel = AutoModel.from_pretrained(args.e5, local_files_only=True, torch_dtype=torch.float16).to(device).eval()
        dvecs_e, _ = encode_dense(["passage: " + t for t in doc_text], emodel, etok, device, args.dense_batch, args.max_length)
        qvecs_e, _ = encode_dense(["query: " + queries[q] for q in qids], emodel, etok, device, args.dense_batch, args.max_length)
        sims_e = (qvecs_e @ dvecs_e.T).astype(np.float32)
        for qi, q in enumerate(qids):
            idx = topk(sims_e[qi], 100)
            dense_map[q]["e5_docs"] = [doc_ids[i] for i in idx]
        summary["timings_sec"]["e5_embed_and_rank"] = time.perf_counter() - t0
        del emodel, etok, dvecs_e, qvecs_e, sims_e
        gc.collect(); torch.cuda.empty_cache()
        save_gz(dense_path, dense_map)
    else:
        dense_map = load_gz(dense_path) if dense_path.exists() else None
    if dense_map is None and ("rerank" in stages or "qwen" in stages):
        raise SystemExit(f"missing {dense_path}; run dense stage first")

    row_path = args.out_dir / f"{args.dataset}_mxbai_report.json.gz"
    e5_path = args.out_dir / f"{args.dataset}_e5_report.json.gz"
    qwen_path = args.out_dir / f"{args.dataset}_qwen_report.json.gz"
    qrels_local = {q: {str(d): (int(g) if float(g).is_integer() else float(g)) for d, g in qrels[q].items()} for q in qids}

    # ---------- BGE rerank of mxbai top100 ----------
    if "rerank" in stages:
        if not args.bge:
            raise SystemExit("--bge required for rerank stage")
        device = pick_device(args.device)
        btok = AutoTokenizer.from_pretrained(args.bge, local_files_only=True)
        bmodel = AutoModelForSequenceClassification.from_pretrained(args.bge, local_files_only=True, torch_dtype=torch.float16).to(device).eval()
        index = {d: i for i, d in enumerate(doc_ids)}
        pairs = []
        for q in qids:
            for d in dense_map[q]["mxbai_docs"]:
                pairs.append((queries[q], doc_text[index[d]]))
        t0 = time.perf_counter(); chunks = []; tokens = 0
        reset_peak_memory(device)
        chunk = 2048
        for start in range(0, len(pairs), chunk):
            s, sec, ntok = score_ce(pairs[start:start+chunk], bmodel, btok, device, args.ce_batch, args.max_length)
            chunks.append(s); tokens += ntok
            print(f"bge {start+len(s)}/{len(pairs)} tokens={tokens} sec={time.perf_counter()-t0:.1f}", flush=True)
        bge_scores = np.concatenate(chunks)
        summary["timings_sec"]["bge_rerank"] = time.perf_counter() - t0
        summary["bge_pairs"] = len(pairs); summary["bge_tokens"] = int(tokens)
        summary["bge_peak_mib"] = float(peak_memory(device))
        del bmodel, btok; gc.collect(); torch.cuda.empty_cache()
        mx_rows = []; e5_rows = []
        offset = 0
        for q in qids:
            n = len(dense_map[q]["mxbai_docs"])
            vals = bge_scores[offset:offset+n]; offset += n
            bm_entry = bm_map[q] if bm_map else {"docs": [], "scores": []}
            mx_rows.append({
                "qid": q,
                "rel": qrels_local[q],
                "mxbai_docs": dense_map[q]["mxbai_docs"],
                "mxbai_dense": dense_map[q]["mxbai_dense"],
                "mxbai_bge": [float(x) for x in vals],
                "bm25_docs": bm_entry.get("docs", []),
                "bm25_dense": bm_entry.get("scores", []),
                "e5_docs": dense_map[q].get("e5_docs", []),
            })
            e5_rows.append({"qid": q, "docs": dense_map[q].get("e5_docs", [])})
        save_gz(row_path, {"dataset": args.dataset, "rows": mx_rows})
        save_gz(e5_path, {"dataset": args.dataset, "rows": e5_rows})

    # ---------- Qwen rerank ----------
    if "qwen" in stages:
        if not args.qwen:
            raise SystemExit("--qwen required for qwen stage")
        device = pick_device(args.device)
        qtok = AutoTokenizer.from_pretrained(args.qwen, padding_side="left", local_files_only=True)
        qmodel = AutoModelForCausalLM.from_pretrained(args.qwen, local_files_only=True, torch_dtype=torch.float16).to(device).eval()
        index = {d: i for i, d in enumerate(doc_ids)}
        pairs = [(queries[q], doc_text[index[d]]) for q in qids for d in dense_map[q]["mxbai_docs"]]
        t0 = time.perf_counter(); chunks = []; tokens = 0
        reset_peak_memory(device)
        for start in range(0, len(pairs), 2048):
            s, sec, ntok = score_qwen_pairs(pairs[start:start+2048], qmodel, qtok, device, args.ce_batch, max(args.max_length, 1024))
            chunks.append(s); tokens += ntok
            print(f"qwen {start+len(s)}/{len(pairs)} tokens={tokens} sec={time.perf_counter()-t0:.1f}", flush=True)
        qs = np.concatenate(chunks)
        summary["timings_sec"]["qwen_rerank"] = time.perf_counter() - t0
        summary["qwen_pairs"] = len(pairs); summary["qwen_tokens"] = int(tokens)
        summary["qwen_peak_mib"] = float(peak_memory(device))
        del qmodel, qtok; gc.collect(); torch.cuda.empty_cache()
        rows = []; off = 0
        for q in qids:
            n = len(dense_map[q]["mxbai_docs"])
            rows.append({"qid": q, "docs": dense_map[q]["mxbai_docs"],
                         "bge": [float(x) for x in qs[off:off+n]]})
            off += n
        save_gz(qwen_path, {"dataset": args.dataset, "rows": rows})

    summary["files"] = {
        "bm25_top100": str(bm_path), "dense_top100": str(dense_path),
        "mxbai_report": str(row_path), "e5_report": str(e5_path),
        "qwen_report": str(qwen_path),
    }
    save_gz(args.out_dir / f"{args.dataset}_pipeline_summary.json.gz", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=1), flush=True)


if __name__ == "__main__":
    main()
