"""Candidate source x fusion-score 2x2 on one BEIR/FiQA test set.

For each query the two first-stage retrievers (mxbai dense and Okapi BM25)
provide a top-100 candidate list.  We keep the public BGE-M3 reranker fixed and
cross the candidate list with the score that enters the fusion:

  A: dense candidates + mxbai score
  B: dense candidates + BM25 score
  C: BM25 candidates   + mxbai score
  D: BM25 candidates   + BM25 score

All four cells use equal-weight z-normalisation within the candidate list and
the same BGE scores.  Missing cross-retriever scores are computed from the
actual corpus and query (never filled with zero).  The output therefore
separates "what candidates are available" from "which first-stage score is
fused", at K=30 and K=100.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

PREFIX = "Represent this sentence for searching relevant passages: "
TOKEN_RE = __import__("re").compile(r"[a-z0-9]+")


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
            qrels.setdefault(str(qid), {})[str(docid)] = int(grade)
    return qrels


def dcg(grades):
    return sum(g / math.log2(i + 2) for i, g in enumerate(grades))


def ndcg_at_10(ranking, rel):
    gains = [rel.get(d, 0) for d in ranking[:10]]
    ideal = sorted(rel.values(), reverse=True)[:10]
    idcg = dcg(ideal)
    return dcg(gains) / idcg if idcg else 0.0


def z(values):
    values = np.asarray(values, dtype=float)
    std = values.std(ddof=0)
    return (values - values.mean()) / (std if std else 1.0)


def rank(values):
    return np.argsort(-np.asarray(values, dtype=float), kind="stable")


def bootstrap(values, draws=4000, seed=17):
    values = np.asarray(values, dtype=float)
    if len(values) < 2:
        return None
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(draws, len(values)))
    means = values[idx].mean(axis=1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def load_dataset(dataset, data, zip_path):
    if dataset == "fiqa":
        corpus = list(read_jsonl(data / "corpus.jsonl"))
        queries = {str(q["_id"]): q.get("text", "") for q in read_jsonl(data / "queries.jsonl")}
        qrels = load_qrels(data / "qrels" / "test.tsv")
        return corpus, queries, qrels
    zf = zipfile.ZipFile(zip_path)
    prefix = dataset
    corpus = [json.loads(x) for x in zf.read(prefix + "/corpus.jsonl").decode("utf-8").splitlines() if x.strip()]
    queries = {}
    for x in zf.read(prefix + "/queries.jsonl").decode("utf-8").splitlines():
        if x.strip():
            q = json.loads(x)
            queries[str(q["_id"])] = q.get("text", "")
    qrels = load_qrels_from_zip(zf, prefix + "/qrels/test.tsv")
    return corpus, queries, qrels


def load_qrels_from_zip(zf, name):
    qrels = {}
    lines = zf.read(name).decode("utf-8").splitlines()
    for line in lines[1:]:
        if not line.strip():
            continue
        qid, docid, grade = line.split("\t")[:3]
        qrels.setdefault(str(qid), {})[str(docid)] = int(grade)
    return qrels


def build_bm25(corpus):
    docs = {}
    df = Counter()
    lengths = []
    for row in corpus:
        docid = str(row["_id"])
        text = (row.get("title", "") + " " + row.get("text", "")).strip()
        toks = TOKEN_RE.findall(text.lower())
        docs[docid] = (toks, Counter(toks), len(toks))
        df.update(set(toks))
        lengths.append(len(toks))
    n = len(docs)
    avgdl = sum(lengths) / max(1, n)
    idf = {t: math.log(1.0 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}
    return docs, idf, avgdl, n


def bm25_one(query, docid, docs, idf, avgdl, k1=0.9, b=0.4):
    toks, tf, dl = docs[docid]
    q = set(TOKEN_RE.findall(query.lower()))
    denom_norm = k1 * (1.0 - b + b * dl / avgdl)
    score = 0.0
    for t in q:
        f = tf.get(t)
        if f:
            score += idf.get(t, 0.0) * f * (k1 + 1.0) / (f + denom_norm)
    return score


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", choices=["scifact", "nfcorpus", "fiqa"], required=True)
    ap.add_argument("--dense-report", type=Path, required=True)
    ap.add_argument("--bm25-report", type=Path, required=True)
    ap.add_argument("--zip", type=Path)
    ap.add_argument("--data", type=Path)
    ap.add_argument("--dense-model", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--max-length", type=int, default=512)
    ap.add_argument("--topk", type=int, default=100)
    ap.add_argument("--max-queries", type=int, default=0)
    ap.add_argument("--bootstrap", type=int, default=4000)
    args = ap.parse_args()
    if args.out.exists():
        raise SystemExit("Use a fresh output")
    if args.dataset != "fiqa" and not args.zip:
        raise SystemExit("--zip required")
    if args.dataset == "fiqa" and not args.data:
        raise SystemExit("--data required")

    corpus, queries, qrels = load_dataset(args.dataset, args.data, args.zip)
    dense = json.load(gzip.open(args.dense_report, "rt", encoding="utf-8"))
    bm25 = json.load(gzip.open(args.bm25_report, "rt", encoding="utf-8"))
    drows = {str(r["qid"]): r for r in dense["rows"]}
    brows = {str(r["qid"]): r for r in bm25["rows"]}
    qids = sorted(set(drows) & set(brows), key=lambda x: (0, int(x)) if x.isdigit() else (1, x))
    if args.max_queries:
        qids = qids[: args.max_queries]
    print(f"{args.dataset}: corpus={len(corpus)} queries={len(qids)}", flush=True)

    docs, idf, avgdl, _ = build_bm25(corpus)
    by_id = {str(r["_id"]): r for r in corpus}
    dense_docs = {q: [str(d) for d in drows[q]["docs"][: args.topk]] for q in qids}
    bm25_docs = {q: [str(d) for d in brows[q]["docs"][: args.topk]] for q in qids}
    # Candidate-only embedding set: union of both first-stage lists.
    union = sorted({d for q in qids for d in dense_docs[q] + bm25_docs[q]}, key=lambda d: len(
        (by_id[d].get("title", "") + " " + by_id[d].get("text", "")).strip()
    ))
    index = {d: i for i, d in enumerate(union)}
    print(f"union candidate docs={len(union)}", flush=True)

    device = torch.device(args.device)
    tok = AutoTokenizer.from_pretrained(args.dense_model, local_files_only=True)
    model = AutoModel.from_pretrained(
        args.dense_model, local_files_only=True, torch_dtype=torch.float16
    ).eval().to(device)

    def encode(texts):
        dim = int(model.config.hidden_size)
        out = np.empty((len(texts), dim), dtype=np.float32)
        started = time.perf_counter()
        for i in range(0, len(texts), args.batch):
            chunk = [t[: 100 * args.max_length] for t in texts[i : i + args.batch]]
            enc = tok(chunk, padding=True, truncation=True, max_length=args.max_length, return_tensors="pt").to(device)
            with torch.inference_mode():
                hidden = model(**enc).last_hidden_state
            emb = (hidden * enc["attention_mask"].unsqueeze(-1)).sum(1) / enc["attention_mask"].sum(1, keepdim=True)
            out[i : i + len(chunk)] = F.normalize(emb.float(), dim=-1).cpu().numpy()
            if i % (args.batch * 50) == 0:
                print(f"  encode {min(i + args.batch, len(texts))}/{len(texts)}", flush=True)
        print(f"  encoded {len(texts)} in {time.perf_counter() - started:.1f}s", flush=True)
        return torch.from_numpy(out)

    doc_text = [(by_id[d].get("title", "") + " " + by_id[d].get("text", "")).strip() for d in union]
    doc_emb = encode(doc_text)
    q_text = [PREFIX + queries.get(q, "") for q in qids]
    q_emb = encode(q_text)
    scores = (q_emb.to(device) @ doc_emb.to(device).T).cpu().numpy()

    # BGE scores are available from the two reports; every candidate in the
    # union occurs in at least one report.  Prefer the dense-report copy when
    # both exist and measure any disagreement.
    bge_dense = {q: dict(zip(drows[q]["docs"], drows[q]["bge"])) for q in qids}
    bge_bm25 = {q: dict(zip(brows[q]["docs"], brows[q]["bge"])) for q in qids}
    # Cache the standard BM25 scores so the diagonal cell D reproduces the
    # standalone BM25 run exactly; only off-diagonal cells recompute scores.
    bm25_cached = {q: dict(zip(brows[q]["docs"], brows[q]["dense"])) for q in qids}
    diffs = []
    for q in qids:
        for d in set(bge_dense[q]) & set(bge_bm25[q]):
            diffs.append(abs(float(bge_dense[q][d]) - float(bge_bm25[q][d])))
    print(f"BGE overlap docs={len(diffs)} max_abs_diff={max(diffs) if diffs else None}", flush=True)

    per_query = []
    missing_bge = 0
    for qi, q in enumerate(qids):
        d_docs = dense_docs[q]
        b_docs = bm25_docs[q]
        vals = {}
        for K in (30, 100):
            groups = {
                "A": (d_docs[:K], "dense"),
                "B": (d_docs[:K], "bm25"),
                "C": (b_docs[:K], "bm25doc_dense"),
                "D": (b_docs[:K], "bm25"),
            }
            for name, (docs_k, kind) in groups.items():
                if kind == "dense":
                    src = [float(drows[q]["dense"][drows[q]["docs"].index(d)]) for d in docs_k]
                elif kind == "bm25":
                    # D must use the cached standalone BM25 scores; B is an
                    # off-diagonal cell and recomputes with the same tokenizer.
                    src = [float(bm25_cached[q][d]) if name == "D" and d in bm25_cached[q] else bm25_one(queries.get(q, ""), d, docs, idf, avgdl) for d in docs_k]
                else:
                    src = [float(scores[qi, index[d]]) for d in docs_k]
                # BGE must come from the report that owns the candidate list:
                # A/B are dense candidates, C/D are BM25 candidates.  Using a
                # single map would silently zero-fill the other list.
                bge_src = bge_dense[q] if name in ("A", "B") else bge_bm25[q]
                bvals = []
                for d in docs_k:
                    if d not in bge_src:
                        raise ValueError(f"Missing BGE score for qid={q!r}, docid={d!r}, cell={name}")
                    bvals.append(float(bge_src[d]))
                fused = z(src) + z(bvals)
                order = [docs_k[i] for i in rank(fused)]
                vals[f"{name}{K}"] = ndcg_at_10(order, qrels.get(q, {}))
        per_query.append({"qid": q, **vals})

    def mean(k):
        return float(np.mean([r[k] for r in per_query]))

    def paired(a, b):
        v = np.asarray([r[a] - r[b] for r in per_query], dtype=float)
        return {"mean": float(v.mean()), "ci": bootstrap(v, args.bootstrap)}

    means = {f"{g}{K}": mean(f"{g}{K}") for g in "ABCD" for K in (30, 100)}
    effects = {
        "K100_A_B_C_D": {g: means[f"{g}100"] for g in "ABCD"},
        "K30_A_B_C_D": {g: means[f"{g}30"] for g in "ABCD"},
        "depth_gain": {g: paired(f"{g}100", f"{g}30") for g in "ABCD"},
        "score_effect_dense_candidates": paired("B100", "A100"),
        "score_effect_bm25_candidates": paired("D100", "C100"),
        "score_effect_avg": {
            "mean": 0.5 * (paired("B100", "A100")["mean"] + paired("D100", "C100")["mean"]),
            "ci": bootstrap(np.asarray([r["B100"] - r["A100"] + r["D100"] - r["C100"] for r in per_query]) / 2, args.bootstrap),
        },
        "candidate_effect_dense_score": paired("C100", "A100"),
        "candidate_effect_bm25_score": paired("D100", "B100"),
        "candidate_effect_avg": {
            "mean": 0.5 * (paired("C100", "A100")["mean"] + paired("D100", "B100")["mean"]),
            "ci": bootstrap(np.asarray([r["C100"] - r["A100"] + r["D100"] - r["B100"] for r in per_query]) / 2, args.bootstrap),
        },
        "interaction_D_minus_C_minus_B_plus_A": paired("D100", "C100"),
        "total_vs_A": paired("D100", "A100"),
    }
    # Add the true 2x2 interaction as a paired query vector.
    inter = np.asarray([r["D100"] - r["C100"] - r["B100"] + r["A100"] for r in per_query])
    effects["interaction_D_minus_C_minus_B_plus_A"] = {"mean": float(inter.mean()), "ci": bootstrap(inter, args.bootstrap)}
    out = {
        "dataset": args.dataset,
        "queries": len(qids),
        "corpus_docs": len(corpus),
        "topk": args.topk,
        "metric": "linear-gain nDCG@10 over full test qrels",
        "dense_model": str(args.dense_model),
        "reranker": str(dense.get("reranker", bm25.get("ce", {}))),
        "protocol": {
            "candidates": "mxbai top100 vs Okapi BM25 top100",
            "fusion": "equal-weight z-score within each candidate list; BGE fixed",
            "missing_cross_scores": "computed from corpus/query, never zero-filled",
            "bge_source": "BGE scores from the report that owns the candidate list: dense report for A/B, BM25 report for C/D; no overlap preference",
        },
        "means": means,
        "effects": effects,
        "bge_overlap_max_abs_diff": max(diffs) if diffs else None,
        "missing_bge": missing_bge,
        "per_query": per_query,
        "note": "BM25 scores are recomputed with k1=0.9,b=0.4 over title+text; dense cross scores use the frozen mxbai encoder. Unjudged docs count as grade 0.",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.out, "wt", encoding="utf-8") as stream:
        json.dump(out, stream, ensure_ascii=False, separators=(",", ":"))
    print(json.dumps({k: v for k, v in out.items() if k != "per_query"}, indent=2))


if __name__ == "__main__":
    main()
