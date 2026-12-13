#!/usr/bin/env python3
"""Controlled first-stage ordering with a fixed candidate set.

For each query we keep the BM25 top-100 documents fixed, reorder them by a
mixture of BM25 and dense scores, and evaluate a pure neural reranker at
K=30 and K=100.  K=100 is therefore identical across orderings; only the
K=30 candidate subset changes.  Random and shuffled-score controls are
included.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cross_candidate_score import load_dataset  # noqa: E402
from depth_analysis_common import ndcg10, paired_ci, zscore  # noqa: E402

DATASETS = {
    "scifact": ("bm25_scifact_v2_20261213.json.gz", "qwen_bm25_scifact_20261213.json.gz"),
    "nfcorpus": ("bm25_nfcorpus_v2_20261213.json.gz", "qwen_bm25_nfcorpus_20261213.json.gz"),
    "fiqa": ("bm25_fiqa_v2_20261213.json.gz", "qwen_bm25_fiqa_20261213.json.gz"),
}
WEIGHTS = (1.0, 0.75, 0.5, 0.25, 0.0)


def read_gz_json(path: Path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)


def mean_pool(last_hidden, mask):
    mask = mask.unsqueeze(-1).to(last_hidden.dtype)
    return (last_hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-6)


def encode(model_name: str, texts, batch_size: int, max_length: int, device: str):
    tok = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
    model = AutoModel.from_pretrained(
        model_name, local_files_only=True, torch_dtype=torch.float16
    ).to(device).eval()
    out = np.empty((len(texts), model.config.hidden_size), dtype=np.float32)
    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            batch = texts[start:start + batch_size]
            enc = tok(batch, padding=True, truncation=True, max_length=max_length,
                      return_tensors="pt").to(device)
            vec = mean_pool(model(**enc).last_hidden_state, enc["attention_mask"])
            vec = torch.nn.functional.normalize(vec, dim=-1)
            out[start:start + len(batch)] = vec.float().cpu().numpy()
            if start == 0 or (start // batch_size) % 20 == 0:
                print(f"[encode] {start + len(batch)}/{len(texts)}", flush=True)
    del model
    torch.cuda.empty_cache()
    return out


def spearman(a, b):
    ra = np.argsort(np.argsort(np.asarray(a))).astype(float)
    rb = np.argsort(np.argsort(np.asarray(b))).astype(float)
    if ra.std() == 0 or rb.std() == 0:
        return 0.0
    return float(np.corrcoef(ra, rb)[0, 1])


def order(docs, bm25_scores, dense_scores, weight):
    scores = weight * zscore(bm25_scores) + (1.0 - weight) * zscore(dense_scores)
    idx = np.argsort(-scores, kind="stable")
    return [docs[i] for i in idx], scores[idx]


def rerank_top10(candidates, rerank_scores):
    ranked = sorted(candidates, key=lambda d: (-rerank_scores[d], d))
    return ranked[:10]


def evaluate(order_docs, qrel, rerank_scores, k):
    cand = order_docs[:k]
    ranking = rerank_top10(cand, rerank_scores)
    return ndcg10(ranking, qrel), cand


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=sorted(DATASETS), required=True)
    ap.add_argument("--data", type=Path, default=None)
    ap.add_argument("--zip", type=Path, default=None)
    ap.add_argument("--dense-model", type=Path, required=True)
    ap.add_argument("--report-dir", type=Path, default=Path("results/analysis"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-length", type=int, default=512)
    ap.add_argument("--device", default=None)
    ap.add_argument("--seed", type=int, default=20261214)
    args = ap.parse_args()

    if args.data is None and args.zip is None:
        raise SystemExit("pass --data or --zip")
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    ds = args.dataset
    bge_name, qwen_name = DATASETS[ds]
    bge_rows = {str(r["qid"]): r for r in read_gz_json(args.report_dir / bge_name)["rows"]}
    qwen_rows = {str(r["qid"]): r for r in read_gz_json(args.report_dir / qwen_name)["rows"]}
    corpus_rows, queries, qrels = load_dataset(ds, args.data, args.zip)
    corpus = {str(d["_id"]): d for d in corpus_rows}

    # Union of the fixed candidate sets, encoded once.
    needed = sorted({d for r in bge_rows.values() for d in r["docs"][:100]})
    texts = [f"{corpus[d].get('title', '')} {corpus[d].get('text', '')}".strip()
             for d in needed]
    print(f"[{ds}] encoding {len(needed)} documents with {args.dense_model}", flush=True)
    vecs = encode(str(args.dense_model), texts, args.batch_size, args.max_length, device)
    dense_by_doc = {d: vecs[i] for i, d in enumerate(needed)}

    query_texts = [queries[str(q)] for q in sorted(bge_rows)]
    qnames = [f"query: {t}" if "e5" in str(args.dense_model).lower() else
              f"Represent this sentence for searching relevant passages: {t}"
              for t in query_texts]
    qvecs = encode(str(args.dense_model), qnames, args.batch_size, 64, device)
    qdense = {q: qvecs[i] for i, q in enumerate(sorted(bge_rows))}

    rng = np.random.default_rng(args.seed)
    per_query = []
    for q in sorted(bge_rows):
        row = bge_rows[q]
        qrow = qwen_rows.get(q)
        if qrow is None:
            raise SystemExit(f"missing Qwen report row for {q}")
        docs = [str(d) for d in row["docs"][:100]]
        if len(docs) != 100 or len(set(docs)) != 100:
            raise SystemExit(f"{q}: expected 100 unique candidates, got {len(docs)}")
        bm = np.asarray(row["dense"][:100], dtype=float)
        bge = {str(d): float(s) for d, s in zip(row["docs"], row["bge"])}
        qwen = {str(d): float(s) for d, s in zip(qrow["docs"], qrow["bge"])}
        if set(docs) - set(bge) or set(docs) - set(qwen):
            raise SystemExit(f"{q}: missing reranker score")
        rel = qrels.get(q, {})
        nrel = sum(1 for d in docs if rel.get(d, 0) > 0)
        gold = {d for d, g in rel.items() if g > 0}
        nrel_full = len(gold)
        dscore = {d: float(np.dot(qdense[q], dense_by_doc[d])) for d in docs}
        dense_vals = np.asarray([dscore[d] for d in docs])
        random_order = list(rng.permutation(docs))
        shuffled_dense = np.asarray(rng.permutation(dense_vals))
        rec = {"qid": q, "n_relevant_in_100": int(nrel),
               "n_relevant_full": int(nrel_full), "rel": rel, "docs": docs,
               "bm25": bm.tolist(), "dense": dense_vals.tolist(),
               "bge": [bge[d] for d in docs], "qwen": [qwen[d] for d in docs],
               "random_docs": random_order, "shuffled_dense": shuffled_dense.tolist()}
        per_query.append(rec)

    def bootstrap(values):
        return paired_ci(values)

    results = {"dataset": ds, "dense_model": str(args.dense_model),
               "weights": {}, "random": {}, "n_queries": len(per_query)}
    for weight in WEIGHTS:
        key = f"bm25_{weight:.2f}"
        gains_bge, gains_qwen = [], []
        vals = {"bge_k30": [], "bge_k100": [], "qwen_k30": [], "qwen_k100": [],
                "recall30": [], "spearman_bge": [], "spearman_qwen": [],
                "deep_bge": [], "shallow_bge": [], "deep_qwen": [], "shallow_qwen": [],
                "deep_win_bge": [], "deep_win_qwen": []}
        for rec in per_query:
            docs = rec["docs"]
            ordered, order_scores = order(docs, np.asarray(rec["bm25"]), np.asarray(rec["dense"]), weight)
            bge = dict(zip(docs, rec["bge"]))
            qwen = dict(zip(docs, rec["qwen"]))
            rel = rec["rel"]
            b30, c30 = evaluate(ordered, rel, bge, 30)
            b100, _ = evaluate(ordered, rel, bge, 100)
            q30, _ = evaluate(ordered, rel, qwen, 30)
            q100, _ = evaluate(ordered, rel, qwen, 100)
            vals["bge_k30"].append(b30)
            vals["bge_k100"].append(b100)
            vals["qwen_k30"].append(q30)
            vals["qwen_k100"].append(q100)
            gains_bge.append(b100 - b30)
            gains_qwen.append(q100 - q30)
            vals["recall30"].append(
                sum(1 for d in c30 if rel.get(d, 0) > 0) / nrel_full
                if nrel_full else float("nan"))
            vals["spearman_bge"].append(spearman(order_scores, [bge[d] for d in ordered]))
            vals["spearman_qwen"].append(spearman(order_scores, [qwen[d] for d in ordered]))
            shallow = [d for d in c30 if rel.get(d, 0) == 0]
            deep = [d for d in ordered[30:] if rel.get(d, 0) > 0]
            vals["deep_bge"].append(float(np.mean([bge[d] for d in deep])) if deep else float("nan"))
            vals["shallow_bge"].append(float(np.mean([bge[d] for d in shallow])) if shallow else float("nan"))
            vals["deep_qwen"].append(float(np.mean([qwen[d] for d in deep])) if deep else float("nan"))
            vals["shallow_qwen"].append(float(np.mean([qwen[d] for d in shallow])) if shallow else float("nan"))
            vals["deep_win_bge"].append(float(np.mean([1.0 if bge[d] > bge[s] else 0.0
                                                       for d in deep for s in shallow]))
                                        if deep and shallow else float("nan"))
            vals["deep_win_qwen"].append(float(np.mean([1.0 if qwen[d] > qwen[s] else 0.0
                                                        for d in deep for s in shallow]))
                                         if deep and shallow else float("nan"))
        def finite(x):
            a = np.asarray([v for v in x if np.isfinite(v)], dtype=float)
            return a
        results["weights"][key] = {
            "bge_k30_mean": float(np.mean(vals["bge_k30"])),
            "bge_k100_mean": float(np.mean(vals["bge_k100"])),
            "qwen_k30_mean": float(np.mean(vals["qwen_k30"])),
            "qwen_k100_mean": float(np.mean(vals["qwen_k100"])),
            "bge_depth_gain": bootstrap(gains_bge),
            "qwen_depth_gain": bootstrap(gains_qwen),
            "first_stage_recall30": float(np.nanmean(vals["recall30"])),
            "recall30_queries": int(np.isfinite(vals["recall30"]).sum()),
            "reranker_spearman_bge": float(np.nanmean(vals["spearman_bge"])),
            "deep_bge_score": float(np.nanmean(finite(vals["deep_bge"]))),
            "shallow_bge_score": float(np.nanmean(finite(vals["shallow_bge"]))),
            "deep_qwen_score": float(np.nanmean(finite(vals["deep_qwen"]))),
            "shallow_qwen_score": float(np.nanmean(finite(vals["shallow_qwen"]))),
            "deep_win_bge": float(np.nanmean(finite(vals["deep_win_bge"]))),
            "deep_win_qwen": float(np.nanmean(finite(vals["deep_win_qwen"]))),
            "n_deep_queries": int(sum(1 for v in vals["deep_bge"] if np.isfinite(v))),
        }

    # Random candidate order control, same fixed candidate set and scores.
    rg, rq = [], []
    for rec in per_query:
        rel = rec["rel"]
        docs = rec["random_docs"]
        bge = dict(zip(rec["docs"], rec["bge"]))
        qwen = dict(zip(rec["docs"], rec["qwen"]))
        b100, _ = evaluate(docs, rel, bge, 100)
        q100, _ = evaluate(docs, rel, qwen, 100)
        b30, _ = evaluate(docs, rel, bge, 30)
        q30, _ = evaluate(docs, rel, qwen, 30)
        rg.append(b100 - b30)
        rq.append(q100 - q30)
    results["random"] = {"bge_depth_gain": bootstrap(rg), "qwen_depth_gain": bootstrap(rq)}

    args.out.parent.mkdir(parents=True, exist_ok=True)
    def clean(x):
        if isinstance(x, float) and not np.isfinite(x):
            return None
        if isinstance(x, dict):
            return {k: clean(v) for k, v in x.items()}
        if isinstance(x, list):
            return [clean(v) for v in x]
        return x

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(clean(results), f, ensure_ascii=False, indent=2)
    with open(args.out.with_name(args.out.name + ".rows.json"), "w", encoding="utf-8") as f:
        json.dump(per_query, f, ensure_ascii=False)
    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
