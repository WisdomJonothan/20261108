"""Untouched FiQA test: mxbai dense top-100 + public BGE reranking.

The dataset and hyperparameters are fixed before seeing any FiQA result. Dense
retrieval uses the frozen mxbai-embed-large-v1 recipe (mean pooling, query
instruction, 512 tokens); the reranker is public bge-reranker-v2-m3 at 512
tokens, one window. No RETECO-tuned weights or FiQA-specific calibration.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

PREFIX = "Represent this sentence for searching relevant passages: "


def read_jsonl(path):
    with open(path, encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def load_qrels(path):
    qrels = {}
    with open(path, encoding="utf-8") as stream:
        next(stream, None)
        for line in stream:
            qid, docid, grade = line.rstrip("\n").split("\t")[:3]
            qrels.setdefault(qid, {})[docid] = int(grade)
    return qrels


def ndcg(ranking, rel, cut=10):
    gains = [rel.get(d, 0) for d in ranking[:cut]]
    dcg = sum(g / math.log2(i + 2) for i, g in enumerate(gains))
    ideal = sorted(rel.values(), reverse=True)[:cut]
    idcg = sum(g / math.log2(i + 2) for i, g in enumerate(ideal))
    return dcg / idcg if idcg else 0.0


def z(values):
    values = np.asarray(values, dtype=float)
    std = values.std(ddof=0)
    return (values - values.mean()) / (std if std else 1.0)


def ranking(values):
    return np.argsort(-np.asarray(values, dtype=float), kind="stable")


def interval(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) < 2:
        return None
    rng = np.random.default_rng(17)
    idx = rng.integers(0, len(values), size=(4000, len(values)))
    means = values[idx].mean(axis=1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def fusion_curve(dense, bge, k, stats_k):
    d = np.asarray(dense, dtype=float)
    b = np.asarray(bge, dtype=float)
    dz = (d - d[:stats_k].mean()) / (d[:stats_k].std(ddof=0) or 1.0)
    bz = (b - b[:stats_k].mean()) / (b[:stats_k].std(ddof=0) or 1.0)
    return ranking((dz + bz)[:k])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=Path("D:/RETECO/data/fiqa"))
    ap.add_argument("--dense-model", type=Path, default=Path("D:/RETECO/models/mxbai-embed-large-v1"))
    ap.add_argument("--reranker", type=Path, default=Path("D:/RETECO/models/bge-reranker-v2-m3"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-queries", type=int, default=0)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--score-batch", type=int, default=8)
    ap.add_argument("--max-length", type=int, default=512)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    if args.out.exists():
        raise SystemExit("Use a fresh output")

    corpus = list(read_jsonl(args.data / "corpus.jsonl"))
    qrels = load_qrels(args.data / "qrels" / "test.tsv")
    queries = [q for q in read_jsonl(args.data / "queries.jsonl") if str(q["_id"]) in qrels]
    if args.max_queries:
        queries = queries[: args.max_queries]
    print(f"corpus={len(corpus)} test_queries={len(queries)}", flush=True)

    device = torch.device(args.device)
    tok = AutoTokenizer.from_pretrained(args.dense_model, local_files_only=True)
    dense = AutoModel.from_pretrained(
        args.dense_model, local_files_only=True, torch_dtype=torch.float16
    ).eval().to(device)

    def encode(texts, batch, desc):
        dim = int(dense.config.hidden_size)
        out = np.empty((len(texts), dim), dtype=np.float32)
        started = time.perf_counter()
        for i in range(0, len(texts), batch):
            chunk = [t[: 100 * args.max_length] for t in texts[i : i + batch]]
            enc = tok(chunk, padding=True, truncation=True, max_length=args.max_length, return_tensors="pt").to(device)
            with torch.inference_mode():
                hidden = dense(**enc).last_hidden_state
            emb = (hidden * enc["attention_mask"].unsqueeze(-1)).sum(1) / enc["attention_mask"].sum(1, keepdim=True)
            out[i : i + len(chunk)] = F.normalize(emb.float(), dim=-1).cpu().numpy()
            if i % (batch * 20) == 0:
                print(f"  [{desc}] {min(i+batch, len(texts))}/{len(texts)}", flush=True)
        print(f"  [{desc}] done in {time.perf_counter()-started:.1f}s", flush=True)
        return torch.from_numpy(out)

    doc_text = [(row.get("title", "") + " " + row.get("text", "")).strip() for row in corpus]
    doc_ids = [str(row["_id"]) for row in corpus]
    order = sorted(range(len(doc_text)), key=lambda i: len(doc_text[i]))
    doc_text = [doc_text[i] for i in order]
    doc_ids = [doc_ids[i] for i in order]
    doc_emb = encode(doc_text, args.batch, "corpus")
    q_emb = encode([PREFIX + q.get("text", "") for q in queries], args.batch, "queries")

    top = []
    dense_top = []
    started = time.perf_counter()
    doc_gpu = doc_emb.to(device)
    for i in range(0, len(q_emb), 64):
        scores = q_emb[i : i + 64].to(device) @ doc_gpu.T
        vals, idx = torch.topk(scores, 100, dim=1)
        vals = vals.float().cpu().numpy()
        idx = idx.cpu().numpy()
        for j in range(idx.shape[0]):
            order = np.argsort(-vals[j], kind="stable")
            top.append(idx[j, order].tolist())
            dense_top.append(vals[j, order].tolist())
        print(f"  ranked {min(i+64, len(q_emb))}/{len(q_emb)}", flush=True)
    dense_seconds = time.perf_counter() - started
    del doc_emb, q_emb, doc_gpu, dense
    torch.cuda.empty_cache()

    rtok = AutoTokenizer.from_pretrained(args.reranker, local_files_only=True)
    rmodel = AutoModelForSequenceClassification.from_pretrained(
        args.reranker, local_files_only=True, torch_dtype=torch.float16
    ).eval().to(device)
    started = time.perf_counter()
    token_total = 0
    bge = []
    for qi, (query, idxs) in enumerate(zip(queries, top)):
        q = query.get("text", "")
        docs = [doc_text[j] for j in idxs]
        vals = []
        for i in range(0, len(docs), args.score_batch):
            enc = rtok(
                [q] * len(docs[i : i + args.score_batch]),
                docs[i : i + args.score_batch],
                padding=True, truncation=True, max_length=args.max_length, return_tensors="pt",
            ).to(device)
            token_total += int(enc["attention_mask"].sum())
            with torch.inference_mode():
                logits = rmodel(**enc).logits.view(-1).float().cpu().numpy()
            vals.extend(logits.tolist())
        bge.append(np.asarray(vals, dtype=float))
        if qi % 25 == 0:
            print(f"  scored {qi+1}/{len(queries)}", flush=True)
    score_seconds = time.perf_counter() - started

    rows = []
    for query, idxs, dvals, bvals in zip(queries, top, dense_top, bge):
        qid = str(query["_id"])
        rel = qrels[qid]
        docs = [doc_ids[j] for j in idxs]
        rows.append({
            "qid": qid,
            "query": query.get("text", ""),
            "docs": docs,
            "dense": dvals,
            "bge": bvals.tolist(),
            "rel": {d: rel.get(d, 0) for d in docs},
        })

    per_query = []
    for row in rows:
        docs, rel = row["docs"], row["rel"]
        d = np.asarray(row["dense"])
        b = np.asarray(row["bge"])
        def nd(k, stats):
            order = fusion_curve(d, b, k, stats)
            return ndcg([docs[i] for i in order], rel)
        A, B, C, D = nd(30, 30), nd(30, 100), nd(100, 30), nd(100, 100)
        per_query.append({
            "qid": row["qid"], "A": A, "B": B,
            "C": C, "D": D,
            "scale_i": ((B - A) + (D - C)) / 2,
            "cand_i": ((C - A) + (D - B)) / 2,
            "total_i": D - A,
            "dense30": ndcg([docs[i] for i in ranking(d[:30])], rel),
            "dense100": ndcg([docs[i] for i in ranking(d)], rel),
            "bge30": ndcg([docs[i] for i in ranking(b[:30])], rel),
            "bge100": ndcg([docs[i] for i in ranking(b)], rel),
            "curve30": nd(30, 30), "curve50": nd(50, 50),
            "curve60": nd(60, 60), "curve75": nd(75, 75), "curve100": nd(100, 100),
        })
    means = {k: float(np.mean([r[k] for r in per_query])) for k in ("A", "B", "C", "D", "dense30", "dense100", "bge30", "bge100", "curve30", "curve50", "curve60", "curve75", "curve100")}
    summary = {
        "dataset": "FiQA test (untouched)",
        "queries": len(rows),
        "corpus": len(corpus),
        "candidate_depth": 100,
        "dense_model": "mxbai-embed-large-v1",
        "reranker": "bge-reranker-v2-m3 public",
        "metric": "nDCG@10, trec_eval linear gain, binary FiQA qrels",
        "means": means,
        "effects": {
            "scale": ((means["B"] - means["A"]) + (means["D"] - means["C"])) / 2,
            "candidates": ((means["C"] - means["A"]) + (means["D"] - means["B"])) / 2,
            "interaction": means["D"] - means["C"] - means["B"] + means["A"],
            "total": means["D"] - means["A"],
        },
        "curve_ci": {k: interval([r[k] for r in per_query]) for k in ("curve30", "curve50", "curve60", "curve75", "curve100")},
        "effect_ci": {k: interval([r[k] for r in per_query]) for k in ("scale_i", "cand_i", "total_i")},
        "A_B_C_D_ci": {k: interval([r[k] for r in per_query]) for k in ("A", "B", "C", "D")},
        "cost": {"ce_seconds_top100": score_seconds, "dense_seconds": dense_seconds, "input_tokens": token_total,
                 "pairs": len(rows) * 100},
        "rows": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.out, "wt", encoding="utf-8") as stream:
        json.dump(summary, stream, ensure_ascii=False, separators=(",", ":"))
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}, indent=2))


if __name__ == "__main__":
    main()
