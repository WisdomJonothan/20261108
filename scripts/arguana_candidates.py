#!/usr/bin/env python3
"""Build ArguAna mxbai/BM25/E5 top-100 reports for frozen K25 replay.

The BGE reranker scores only the mxbai top-100 (the candidate pool used by
the frozen selector). E5 and BM25 are encoded/ranked independently and their
top-100 lists are stored as ranks; missing documents contribute zero under
the standard truncated RRF definition.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import time
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

from external_depth_calibration import encode_dense, pick_device, score_ce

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
        next(f, None)
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            qid, docid, grade = parts[0], parts[1], parts[2]
            if int(float(grade)) > 0:
                qrels.setdefault(str(qid), {})[str(docid)] = int(float(grade))
    return qrels


class BM25:
    def __init__(self, docs, k1=0.9, b=0.4):
        self.k1, self.b = k1, b
        texts = [
            (str(d.get("title", "")) + " " + str(d.get("text", ""))).strip()
            for d in docs
        ]
        toks = [tokenize(t) for t in texts]
        self.doc_len = np.asarray([len(t) for t in toks], dtype=float)
        self.avgdl = float(self.doc_len.mean()) if len(self.doc_len) else 0.0
        df = Counter()
        for t in toks:
            df.update(set(t))
        n = len(toks)
        self.idf = {w: math.log(1.0 + (n - c + 0.5) / (c + 0.5)) for w, c in df.items()}
        self.postings = {}
        for i, t in enumerate(toks):
            tf = Counter(t)
            for w, f in tf.items():
                self.postings.setdefault(w, []).append((i, f))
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


def save_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", type=Path, required=True)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--mxbai", type=Path, required=True)
    ap.add_argument("--e5", type=Path, required=True)
    ap.add_argument("--bge", type=Path, required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--dense-batch", type=int, default=32)
    ap.add_argument("--ce-batch", type=int, default=32)
    ap.add_argument("--max-length", type=int, default=512)
    args = ap.parse_args()

    args.work.mkdir(parents=True, exist_ok=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    root = args.work / "arguana"
    if not (root / "corpus.jsonl").exists():
        with zipfile.ZipFile(args.zip) as zf:
            zf.extractall(args.work)
    corpus = read_jsonl(root / "corpus.jsonl")
    all_queries = {str(q["_id"]): q.get("text", "") for q in read_jsonl(root / "queries.jsonl")}
    qrels = load_qrels(root / "qrels" / "test.tsv")
    qids = sorted(q for q in qrels if q in all_queries)
    queries = {q: all_queries[q] for q in qids}
    doc_ids = [str(d["_id"]) for d in corpus]
    doc_text = [
        (str(d.get("title", "")) + " " + str(d.get("text", ""))).strip()
        for d in corpus
    ]
    print(f"corpus={len(corpus)} queries={len(qids)}", flush=True)
    device = pick_device(args.device)

    # ---------- BM25 top-100 ----------
    started = time.perf_counter()
    bm25 = BM25(corpus)
    bm25_top, bm25_top_scores = [], []
    for q in qids:
        s = bm25.scores(queries[q])
        idx = topk(s, 100)
        bm25_top.append(idx.tolist())
        bm25_top_scores.append([float(s[i]) for i in idx])
    bm25_sec = time.perf_counter() - started
    print(f"bm25 top100 sec={bm25_sec:.1f}", flush=True)

    # ---------- mxbai top-100 ----------
    started = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(args.mxbai, local_files_only=True)
    model = AutoModel.from_pretrained(
        args.mxbai, local_files_only=True, torch_dtype=torch.float16
    ).to(device).eval()
    dvecs, _ = encode_dense(doc_text, model, tok, device, args.dense_batch, args.max_length)
    qvecs, _ = encode_dense(
        [MXB_PREFIX + queries[q] for q in qids], model, tok, device,
        args.dense_batch, args.max_length,
    )
    mx_sec = time.perf_counter() - started
    mx_scores = (qvecs @ dvecs.T).astype(np.float32)
    mx_top = [topk(mx_scores[qi], 100).tolist() for qi in range(len(qids))]
    print(f"mxbai top100 sec={mx_sec:.1f}", flush=True)
    del model, tok
    torch.cuda.empty_cache()

    # ---------- E5 top-100 ----------
    started = time.perf_counter()
    etok = AutoTokenizer.from_pretrained(args.e5, local_files_only=True)
    emodel = AutoModel.from_pretrained(
        args.e5, local_files_only=True, torch_dtype=torch.float16
    ).to(device).eval()
    dvecs_e, _ = encode_dense(
        ["passage: " + t for t in doc_text], emodel, etok, device,
        args.dense_batch, args.max_length,
    )
    qvecs_e, _ = encode_dense(
        ["query: " + queries[q] for q in qids], emodel, etok, device,
        args.dense_batch, args.max_length,
    )
    e5_sec = time.perf_counter() - started
    e5_scores = (qvecs_e @ dvecs_e.T).astype(np.float32)
    e5_top = [topk(e5_scores[qi], 100).tolist() for qi in range(len(qids))]
    print(f"e5 top100 sec={e5_sec:.1f}", flush=True)
    del emodel, etok
    torch.cuda.empty_cache()

    # ---------- BGE on mxbai top-100 ----------
    pairs = []
    for qi, q in enumerate(qids):
        for di in mx_top[qi]:
            pairs.append((queries[q], doc_text[di]))
    started = time.perf_counter()
    btok = AutoTokenizer.from_pretrained(args.bge, local_files_only=True)
    bmodel = AutoModelForSequenceClassification.from_pretrained(
        args.bge, local_files_only=True, torch_dtype=torch.float16
    ).to(device).eval()
    score_chunks, total_tokens = [], 0
    chunk = 4096
    for start in range(0, len(pairs), chunk):
        s, sec, ntok = score_ce(
            pairs[start:start + chunk], bmodel, btok, device,
            args.ce_batch, args.max_length,
        )
        score_chunks.append(s)
        total_tokens += ntok
        if (start // chunk) % 5 == 0:
            print(
                f"bge {start + len(s)}/{len(pairs)} tokens={total_tokens} "
                f"sec={time.perf_counter()-started:.1f}",
                flush=True,
            )
    bge_scores = np.concatenate(score_chunks).astype(np.float32)
    bge_sec = time.perf_counter() - started
    del bmodel, btok
    torch.cuda.empty_cache()

    # ---------- row reports ----------
    mx_rows, e5_rows = [], []
    offset = 0
    for qi, q in enumerate(qids):
        docs_top = [doc_ids[i] for i in mx_top[qi]]
        vals = bge_scores[offset:offset + len(docs_top)]
        offset += len(docs_top)
        mx_rows.append({
            "qid": q,
            "rel": qrels[q],
            "mxbai_docs": docs_top,
            "mxbai_dense": [float(mx_scores[qi, i]) for i in mx_top[qi]],
            "mxbai_bge": [float(x) for x in vals],
            "bm25_docs": [doc_ids[i] for i in bm25_top[qi]],
            "bm25_dense": bm25_top_scores[qi],
            "e5_docs": [doc_ids[i] for i in e5_top[qi]],
        })
        e5_rows.append({
            "qid": q,
            "docs": [doc_ids[i] for i in e5_top[qi]],
        })

    save_json(args.out_dir / "arguana_mxbai_report_20261214.json", {
        "dataset": "arguana", "queries": len(qids), "rows": mx_rows,
    })
    save_json(args.out_dir / "arguana_e5_report_20261214.json", {
        "dataset": "arguana", "queries": len(qids), "rows": e5_rows,
    })
    summary = {
        "dataset": "arguana",
        "corpus": len(corpus),
        "queries": len(qids),
        "qrels_pairs": sum(len(v) for v in qrels.values()),
        "timings_sec": {
            "bm25": bm25_sec,
            "mxbai_embed_and_rank": mx_sec,
            "e5_embed_and_rank": e5_sec,
            "bge_rerank_mxbai_top100": bge_sec,
        },
        "bge_pairs": int(len(pairs)),
        "bge_tokens": int(total_tokens),
        "device": str(device),
    }
    save_json(args.out_dir / "arguana_candidates_20261214.json", summary)
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
