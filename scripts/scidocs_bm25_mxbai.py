#!/usr/bin/env python3
"""SciDocs mxbai-vs-BM25 transfer check (standard nDCG@10, full qrels)."""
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

from external_depth_calibration import (
    PREFIX, encode_dense, evaluate_order, order_by, pick_device, score_ce, zscore,
)

TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text):
    return TOKEN_RE.findall(text.lower())


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def load_qrels(path):
    qrels = {}
    with open(path, encoding="utf-8") as f:
        next(f, None)
        for line in f:
            qid, docid, grade = line.rstrip("\n").split("\t")[:3]
            if int(float(grade)) > 0:
                qrels.setdefault(str(qid), {})[str(docid)] = int(float(grade))
    return qrels


class BM25:
    def __init__(self, docs, k1=0.9, b=0.4):
        self.k1, self.b = k1, b
        self.doc_ids = [str(d["_id"]) for d in docs]
        texts = [(str(d.get("title", "")) + " " + str(d.get("text", ""))).strip() for d in docs]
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
                denom = f + self.k1 * (1.0 - self.b + self.b * self.doc_len[i] / (self.avgdl or 1.0))
                out[i] += idf * f * (self.k1 + 1.0) / denom
        return out


def topk(scores, k):
    idx = np.argpartition(-scores, min(k, len(scores)) - 1)[:k]
    return idx[np.argsort(-scores[idx], kind="mergesort")]


def case(docs, dense, bge, rel, k, fused):
    dense = np.asarray(dense[:k], dtype=float)
    bge = np.asarray(bge[:k], dtype=float)
    if fused:
        scores = zscore(dense) + zscore(bge)
    else:
        scores = bge
    return evaluate_order(order_by(scores), docs[:k], rel)


def ci(values, draws=4000, seed=17):
    x = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(draws, len(x)))
    means = x[idx].mean(axis=1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def paired_p(values, draws=10000, seed=17):
    x = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    signs = np.where(rng.random((draws, len(x))) < 0.5, -1.0, 1.0)
    null = (x[None, :] * signs).mean(axis=1)
    return float((np.abs(null) >= abs(float(x.mean()))).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", type=Path, required=True)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--summary-out", type=Path)
    ap.add_argument("--dense-model", type=Path, required=True)
    ap.add_argument("--bge", type=Path, required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--max-length", type=int, default=512)
    args = ap.parse_args()

    work = args.work
    work.mkdir(parents=True, exist_ok=True)
    if not (work / "corpus.jsonl").exists():
        with zipfile.ZipFile(args.zip) as zf:
            zf.extractall(work)
    root = next(p for p in work.iterdir() if (p / "corpus.jsonl").exists())
    corpus = read_jsonl(root / "corpus.jsonl")
    queries = {str(q["_id"]): q.get("text", "") for q in read_jsonl(root / "queries.jsonl")}
    qrels = load_qrels(root / "qrels" / "test.tsv")
    qids = sorted((q for q in qrels if q in queries), key=lambda x: int(x) if x.isdigit() else x)
    print(f"corpus={len(corpus)} queries={len(qids)}", flush=True)

    device = pick_device(args.device)
    doc_ids = [str(d["_id"]) for d in corpus]
    doc_text = [(str(d.get("title", "")) + " " + str(d.get("text", ""))).strip() for d in corpus]
    index = {d: i for i, d in enumerate(doc_ids)}

    started = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(args.dense_model, local_files_only=True)
    model = AutoModel.from_pretrained(args.dense_model, local_files_only=True,
                                     torch_dtype=torch.float16).to(device).eval()
    dvecs, _ = encode_dense(doc_text, model, tok, device, args.batch, args.max_length)
    qvecs, _ = encode_dense([PREFIX + queries[q] for q in qids], model, tok, device, 64, 128)
    dense_sec = time.perf_counter() - started
    del model
    torch.cuda.empty_cache()
    dense_scores = (qvecs @ dvecs.T).astype(np.float32)

    bm25 = BM25(corpus)
    started = time.perf_counter()
    bm_scores = np.stack([bm25.scores(queries[q]) for q in qids])
    bm_sec = time.perf_counter() - started

    # Candidate lists and one BGE pass over each list (union per query).
    pools = []
    union_pairs = []
    offsets = []
    for qi, q in enumerate(qids):
        d_idx = topk(dense_scores[qi], 100)
        b_idx = topk(bm_scores[qi], 100)
        d_docs = [doc_ids[i] for i in d_idx]
        b_docs = [doc_ids[i] for i in b_idx]
        union = list(dict.fromkeys(d_docs + b_docs))
        offsets.append(len(union_pairs))
        union_pairs.extend((queries[q], doc_text[index[d]]) for d in union)
        pools.append((d_docs, b_docs, union))
    bge_tok = AutoTokenizer.from_pretrained(args.bge, local_files_only=True)
    bge = AutoModelForSequenceClassification.from_pretrained(
        args.bge, local_files_only=True, torch_dtype=torch.float16
    ).to(device).eval()
    bge_all, ce_sec, tokens = score_ce(union_pairs, bge, bge_tok, device, args.batch, args.max_length)

    rows = []
    for qi, q in enumerate(qids):
        d_docs, b_docs, union = pools[qi]
        base = offsets[qi]
        score_map = {d: float(bge_all[base + j]) for j, d in enumerate(union)}
        rel = qrels[q]
        d_bge = [score_map[d] for d in d_docs]
        b_bge = [score_map[d] for d in b_docs]
        d_dense = [float(dense_scores[qi, index[d]]) for d in d_docs]
        b_dense = [float(bm_scores[qi, index[d]]) for d in b_docs]
        rows.append({
            "qid": q, "rel": rel, "mxbai_docs": d_docs, "mxbai_dense": d_dense,
            "mxbai_bge": d_bge, "bm25_docs": b_docs, "bm25_dense": b_dense, "bm25_bge": b_bge,
        })

    curves = {}
    for name in ("mxbai", "bm25"):
        for fused in (True, False):
            label = f"{name}_{'fused' if fused else 'bge'}"
            curves[label] = {}
            for k in (30, 100):
                vals = [case(r[f"{name}_docs"], r[f"{name}_dense"], r[f"{name}_bge"], r["rel"], k, fused) for r in rows]
                curves[label][str(k)] = {"mean": float(np.mean(vals)), "values": vals}
            d = np.asarray(curves[label]["100"]["values"]) - np.asarray(curves[label]["30"]["values"])
            curves[label]["gain"] = {
                "mean": float(d.mean()),
                "median": float(np.median(d)),
                "ci": ci(d),
                "p": paired_p(d),
                "positive_queries": int((d > 0).sum()),
                "n": int(len(d)),
            }

    provenance = {}
    for src, tgt in (("bm25", "mxbai"), ("mxbai", "bm25")):
        deep = promoted = in30 = in100 = 0
        for r in rows:
            gold = {d for d, g in r["rel"].items() if g > 0}
            src_docs = r[f"{src}_docs"]
            bge_map = dict(zip(src_docs, r[f"{src}_bge"]))
            top10 = set(sorted(src_docs, key=lambda d: (-bge_map[d], d))[:10])
            tgt_rank = {d: i for i, d in enumerate(r[f"{tgt}_docs"])}
            for rank, d in enumerate(src_docs[30:100], start=31):
                if d in gold:
                    deep += 1
     
                    if d in top10:
                        promoted += 1
                        rr = tgt_rank.get(d)
                        if rr is not None and rr < 30:
                            in30 += 1
                        if rr is not None:
                            in100 += 1
        provenance[f"{src}_deep_to_{tgt}_top10"] = {
            "deep_relevant": deep, "promoted": promoted,
            "already_top30": in30, "already_top100": in100,
            "share_top30": (in30 / promoted) if promoted else None,
        }

    result = {
        "dataset": "scidocs", "n_queries": len(qids), "n_docs": len(corpus),
        "dense_model": str(args.dense_model), "bge": str(args.bge),
        "timing": {"mxbai_sec": dense_sec, "bm25_sec": bm_sec, "bge_sec": ce_sec, "bge_tokens": int(tokens)},
        "curves": curves, "provenance": provenance,
        "rows": [{k: v for k, v in r.items() if k != "rel"} for r in rows],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1)

    summary = {
        "dataset": result["dataset"], "n_queries": result["n_queries"],
        "n_docs": result["n_docs"], "dense_model": result["dense_model"],
        "bge": result["bge"], "timing": result["timing"],
        "curves": {
            name: {
                "mean30": float(c["30"]["mean"]),
                "mean100": float(c["100"]["mean"]),
                "gain": float(c["gain"]["mean"]),
                "ci": c["gain"]["ci"],
                "p": c["gain"]["p"],
                "positive_queries": c["gain"]["positive_queries"],
                "n": c["gain"]["n"],
            }
            for name, c in curves.items()
        },
        "provenance": provenance,
    }
    if args.summary_out:
        args.summary_out.parent.mkdir(parents=True, exist_ok=True)
        with open(args.summary_out, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=1)
    print(json.dumps(summary, indent=1), flush=True)


if __name__ == "__main__":
    main()
