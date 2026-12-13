"""BM25 candidate pool + BGE reranking transfer on BEIR test sets.

This is the model-pair transfer arm requested in the review: replace the
mxbai dense top-100 with a BM25 top-100, keep the same public BGE-M3 reranker
and the same A/B/C/D depth decomposition, and ask whether the flat external
depth result survives a different first-stage retriever.

The script builds a simple Okapi BM25 index (k1=0.9, b=0.4) over the corpus,
takes the top 100 per test query, scores those pairs with BGE-M3, and writes
full rows (docs, BM25 scores, BGE scores, qrels) plus the 2x2 decomposition.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import re
from collections import Counter
import time
import zipfile
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from external_depth_calibration import build_case, evaluate_order, order_by, pick_device, score_ce


TOKEN_RE = re.compile(r"[a-z0-9]+")


def read_jsonl(path):
    with open(path, encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def read_qrels(path):
    qrels = {}
    with open(path, encoding="utf-8") as stream:
        header = stream.readline()
        if not header.startswith("query-id"):
            raise SystemExit(f"unexpected qrels header: {header!r}")
        for line in stream:
            qid, docid, grade = line.rstrip("\n").split("\t")[:3]
            if float(grade) > 0:
                qrels.setdefault(str(qid), {})[str(docid)] = float(grade)
    return qrels


def load_beir(zip_path, work):
    work.mkdir(parents=True, exist_ok=True)
    marker = work / ".extracted"
    if not marker.exists():
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(work)
        marker.write_text("ok\n", encoding="utf-8")
    roots = [p for p in work.iterdir() if (p / "corpus.jsonl").exists()]
    if len(roots) != 1:
        raise SystemExit(f"expected one corpus.jsonl under {work}, got {roots}")
    root = roots[0]
    corpus = read_jsonl(root / "corpus.jsonl")
    queries = read_jsonl(root / "queries.jsonl")
    qrels = read_qrels(root / "qrels" / "test.tsv")
    return corpus, queries, qrels


def load_beir_dir(root):
    root = Path(root)
    return read_jsonl(root / "corpus.jsonl"), read_jsonl(root / "queries.jsonl"), read_qrels(root / "qrels" / "test.tsv")


def tokenize(text):
    return TOKEN_RE.findall(text.lower())


def doc_text(row):
    title = (row.get("title") or "").strip()
    text = (row.get("text") or "").strip()
    return (title + " " + text).strip()


def build_bm25(corpus, k1=0.9, b=0.4):
    n_docs = len(corpus)
    doc_len = np.zeros(n_docs, dtype=np.float32)
    tf = {}
    for i, row in enumerate(corpus):
        toks = tokenize(doc_text(row))
        doc_len[i] = len(toks)
        for tok, count in Counter(toks).items():
            tf.setdefault(tok, []).append((i, count))
    avgdl = float(doc_len.mean()) if n_docs else 0.0
    postings = {}
    for term, pairs in tf.items():
        arr = np.asarray(pairs, dtype=np.float32)
        postings[term] = (arr[:, 0].astype(np.int32), arr[:, 1])
    df = np.asarray([len(v[0]) for v in postings.values()], dtype=np.float32)
    idf = np.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
    idf_by_term = {term: float(idf[i]) for i, term in enumerate(postings)}
    return {
        "n_docs": n_docs,
        "doc_len": doc_len,
        "avgdl": avgdl,
        "postings": postings,
        "idf": idf_by_term,
        "k1": k1,
        "b": b,
    }


def bm25_scores(index, query, topk):
    scores = np.zeros(index["n_docs"], dtype=np.float32)
    for term in set(tokenize(query)):
        post = index["postings"].get(term)
        if post is None:
            continue
        ids, tfs = post
        denom = tfs + index["k1"] * (1.0 - index["b"] + index["b"] * index["doc_len"][ids] / index["avgdl"])
        scores[ids] += index["idf"][term] * (tfs * (index["k1"] + 1.0)) / denom
    top = np.argpartition(-scores, min(topk, len(scores) - 1))[:topk]
    top = top[np.argsort(-scores[top], kind="stable")]
    return top, scores[top]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", choices=["scifact", "nfcorpus", "fiqa"], required=True)
    ap.add_argument("--zip", type=Path, default=None)
    ap.add_argument("--data", type=Path, default=None)
    ap.add_argument("--work", type=Path, default=None)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--topk", type=int, default=100)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--max-length", type=int, default=512)
    ap.add_argument("--max-queries", type=int, default=0)
    args = ap.parse_args()
    if args.out.exists():
        raise SystemExit("Use a fresh output")

    if args.dataset == "fiqa":
        if args.data is None:
            raise SystemExit("--data is required for fiqa")
        corpus, queries, qrels = load_beir_dir(args.data)
    else:
        if args.zip is None or args.work is None:
            raise SystemExit("--zip and --work are required")
        corpus, queries, qrels = load_beir(args.zip, args.work)

    query_by_id = {str(q["_id"]): q["text"] for q in queries}
    qids = [str(q) for q in qrels if str(q) in query_by_id]
    qids.sort(key=lambda x: (0, int(x)) if x.isdigit() else (1, x))
    if args.max_queries:
        qids = qids[: args.max_queries]
    if not qids:
        raise SystemExit("no test queries with qrels")

    started = time.time()
    index = build_bm25(corpus)
    build_seconds = time.time() - started
    docs_by_id = {str(r["_id"]): r for r in corpus}
    print(f"{args.dataset}: {len(corpus)} docs, {len(qids)} queries, BM25 build {build_seconds:.1f}s", flush=True)

    candidates = []
    for i, qid in enumerate(qids, 1):
        idx, scores = bm25_scores(index, query_by_id[qid], args.topk)
        docs = [str(corpus[j]["_id"]) for j in idx]
        candidates.append({"qid": qid, "docs": docs, "bm25": [float(x) for x in scores]})
        if i % 50 == 0 or i == len(qids):
            print(f"bm25 {i}/{len(qids)}", flush=True)

    device = pick_device(args.device)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(args.model, torch_dtype=torch.float16).to(device).eval()
    pairs = [
        (query_by_id[c["qid"]], doc_text(docs_by_id[d]))
        for c in candidates
        for d in c["docs"]
    ]
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    scores, ce_seconds, tokens = score_ce(
        pairs, model, tokenizer, device, args.batch, max_length=args.max_length
    )
    peak_mib = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
    print(f"BGE: {len(pairs)} pairs, {ce_seconds:.1f}s, {tokens} tokens, peak {peak_mib:.1f} MiB", flush=True)

    rows = []
    offset = 0
    for c in candidates:
        n = len(c["docs"])
        row = {
            "qid": c["qid"],
            "docs": c["docs"],
            "dense": c["bm25"],
            "bge": [float(x) for x in scores[offset : offset + n]],
            "rel": qrels[c["qid"]],
        }
        rows.append(row)
        offset += n

    curves = {}
    for k in (30, 50, 60, 75, 100):
        bm25 = [evaluate_order(order_by(r["dense"][:k]), r["docs"][:k], r["rel"]) for r in rows]
        bge = [evaluate_order(order_by(r["bge"][:k]), r["docs"][:k], r["rel"]) for r in rows]
        equal = [build_case(**r, k=k, lambda_value=1.0, stats_k=k) for r in rows]
        curves[str(k)] = {
            "bm25": float(np.mean(bm25)),
            "bge": float(np.mean(bge)),
            "equal_z": float(np.mean(equal)),
        }

    cross = {}
    for name, (ka, kb) in {"A": (30, 30), "B": (30, 100), "C": (100, 30), "D": (100, 100)}.items():
        cross[name] = float(np.mean([build_case(**r, k=ka, lambda_value=1.0, stats_k=kb) for r in rows]))
    cross["scale"] = ((cross["B"] - cross["A"]) + (cross["D"] - cross["C"])) / 2.0
    cross["candidates"] = ((cross["C"] - cross["A"]) + (cross["D"] - cross["B"])) / 2.0
    cross["total"] = cross["D"] - cross["A"]
    cross["interaction"] = cross["D"] - cross["C"] - cross["B"] + cross["A"]

    payload = {
        "dataset": args.dataset,
        "protocol": "BM25 top100 -> public BGE-M3, official nDCG@10",
        "metric": "ndcg_cut_10, trec_eval linear gain",
        "queries": len(rows),
        "corpus_docs": len(corpus),
        "bm25": {"k1": 0.9, "b": 0.4, "build_seconds": build_seconds},
        "ce": {"seconds": ce_seconds, "tokens": tokens, "peak_mib": peak_mib, "pairs": len(pairs)},
        "curves": curves,
        "cross": cross,
        "rows": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.out, "wt", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, separators=(",", ":"))
    print(json.dumps({k: v for k, v in payload.items() if k not in ("rows", "curves")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
