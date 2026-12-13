#!/usr/bin/env python3
"""Second dense retriever: E5-large-v2 top-100 retrieval + BGE reranking.

This is a transfer check, not a new fusion method.  It reports E5-alone
depth behaviour and the BGE reranked K30/K100 curve on E5 candidates.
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
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cross_candidate_score import load_dataset  # noqa: E402
from depth_analysis_common import mean_ci, ndcg10  # noqa: E402
from external_depth_calibration import pick_device, score_ce  # noqa: E402


def mean_pool(hidden, mask):
    mask = mask.unsqueeze(-1).to(hidden.dtype)
    return (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-6)


@torch.inference_mode()
def encode(texts, model, tok, device, batch, max_length=512):
    out = np.empty((len(texts), model.config.hidden_size), dtype=np.float32)
    for start in range(0, len(texts), batch):
        enc = tok(texts[start:start + batch], padding=True, truncation=True,
                  max_length=max_length, return_tensors="pt").to(device)
        vec = mean_pool(model(**enc).last_hidden_state, enc["attention_mask"])
        vec = torch.nn.functional.normalize(vec.float(), dim=-1)
        out[start:start + len(vec)] = vec.cpu().numpy()
        if start == 0 or (start // batch) % 20 == 0:
            print(f"[encode] {start + len(vec)}/{len(texts)}", flush=True)
    return out


def topk_search(qvecs, dvecs, k, device):
    qt = torch.from_numpy(qvecs).to(device)
    dt = torch.from_numpy(dvecs).to(device)
    out = []
    for start in range(0, len(qt), 64):
        scores = qt[start:start + 64] @ dt.T
        vals, idx = torch.topk(scores, min(k, len(dvecs)), dim=1)
        out.append((vals.cpu().numpy(), idx.cpu().numpy()))
    return np.concatenate([x[0] for x in out]), np.concatenate([x[1] for x in out])


def eval_at(row: dict, key: str, k: int) -> float:
    """Rerank only the first k candidates; nDCG@10 uses full qrels."""
    k = min(int(k), len(row["docs"]))
    scores = np.asarray(row[key][:k], dtype=float)
    order = np.argsort(-scores, kind="mergesort")
    ranking = [row["docs"][i] for i in order[:10]]
    assert len(ranking) == min(10, k), (len(ranking), k)
    return ndcg10(ranking, row["rel"])


def recall_at(docs, rel: dict, k: int) -> float:
    """Recall over the complete qrels, not only the retrieved candidates."""
    gold = {d for d, g in rel.items() if g > 0}
    return sum(1 for d in docs[:k] if d in gold) / max(1, len(gold))


def oracle_at(docs, rel: dict, k: int) -> float:
    """Upper bound at depth k: rank the first k candidates by graded relevance."""
    head = list(docs[:k])
    head.sort(key=lambda d: (-rel.get(d, 0), d))
    return ndcg10(head[:10], rel)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["scifact", "nfcorpus", "fiqa", "scidocs", "arguana"], required=True)
    ap.add_argument("--data", type=Path, default=None)
    ap.add_argument("--zip", type=Path, default=None)
    ap.add_argument("--e5", type=Path, required=True)
    ap.add_argument("--bge", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--max-length", type=int, default=512)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    device = args.device or pick_device()
    corpus_rows, queries, qrels = load_dataset(args.dataset, args.data, args.zip)
    corpus = {str(d["_id"]): d for d in corpus_rows}
    doc_ids = sorted(corpus)
    docs = [corpus[d] for d in doc_ids]
    doc_text = [f"passage: {d.get('title', '')} {d.get('text', '')}".strip() for d in docs]
    qids = sorted(q for q in qrels if q in queries)

    e5_tok = AutoTokenizer.from_pretrained(args.e5, local_files_only=True)
    e5 = AutoModel.from_pretrained(args.e5, local_files_only=True,
                                   torch_dtype=torch.float16).to(device).eval()
    started = time.perf_counter()
    print(f"[{args.dataset}] encoding {len(doc_text)} docs with E5", flush=True)
    dvecs = encode(doc_text, e5, e5_tok, device, args.batch, args.max_length)
    qtext = [f"query: {queries[q]}" for q in qids]
    qvecs = encode(qtext, e5, e5_tok, device, 64, 128)
    sec_e5 = time.perf_counter() - started
    vals, idxs = topk_search(qvecs, dvecs, 100, device)
    del e5, dvecs, qvecs
    torch.cuda.empty_cache()

    bge_tok = AutoTokenizer.from_pretrained(args.bge, local_files_only=True)
    bge = AutoModelForSequenceClassification.from_pretrained(
        args.bge, local_files_only=True, torch_dtype=torch.float16
    ).to(device).eval()

    rows = []
    pairs = []
    for i, q in enumerate(qids):
        cand = [doc_ids[j] for j in idxs[i]]
        pairs.extend((queries[q], f"{corpus[d].get('title', '')} {corpus[d].get('text', '')}".strip())
                     for d in cand)
        rows.append({"qid": q, "docs": cand, "dense": vals[i].astype(float).tolist(),
                     "rel": qrels[q]})
    bge_scores, ce_sec, tokens = score_ce(pairs, bge, bge_tok, device, 64, args.max_length)
    peak = torch.cuda.max_memory_allocated() / 1024 ** 2
    offset = 0
    for r in rows:
        n = len(r["docs"])
        r["bge"] = bge_scores[offset:offset + n].astype(float).tolist()
        offset += n

    for k in (30, 100):
        for r in rows:
            r[f"e5_{k}"] = eval_at(r, "dense", k)
            r[f"bge_{k}"] = eval_at(r, "bge", k)
            rel = r["rel"]
            r[f"recall_{k}"] = recall_at(r["docs"], rel, k)
            r[f"oracle_{k}"] = oracle_at(r["docs"], rel, k)

    def avg(key):
        return float(np.mean([r[key] for r in rows]))

    summary = {
        "dataset": args.dataset,
        "n_queries": len(rows),
        "n_docs": len(doc_ids),
        "e5_model": str(args.e5),
        "bge_model": str(args.bge),
        "e5_seconds": sec_e5,
        "ce_seconds": ce_sec,
        "ce_tokens": tokens,
        "ce_peak_mib": float(peak),
        "curves": {k: {"e5": avg(f"e5_{k}"), "bge": avg(f"bge_{k}"),
                       "recall": avg(f"recall_{k}"), "oracle": avg(f"oracle_{k}")}
                   for k in (30, 100)},
        "bge_depth_gain": mean_ci([r["bge_100"] - r["bge_30"] for r in rows]),
        "e5_depth_gain": mean_ci([r["e5_100"] - r["e5_30"] for r in rows]),
    }
    with gzip.open(args.out, "wt", encoding="utf-8") as f:
        json.dump({"summary": summary, "rows": rows}, f, ensure_ascii=False)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
