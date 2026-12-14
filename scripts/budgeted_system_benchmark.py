#!/usr/bin/env python3
"""Real component timing and accuracy for budgeted reranking.

On a real BEIR collection this script measures the query path for the two-way
RRF K15 baseline, the exact two-stage K15 selector, three-way RRF K25, and full
K100 reranking. It also measures the extra latency of issuing the two-stage K15
rerank as two calls (common intersection first, remainder second), without
changing the candidate set or using qrels at inference.

This is a small-query system benchmark; it does not replace the full offline
accuracy experiments. GPU timings are sequential component timings on a shared
GPU, not a serving SLA.
"""
from __future__ import annotations

import argparse
import json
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
from selection_common import global_selection, pool_ndcg, triple_rrf_scores, two_way_rrf_scores, top_indices_by_score  # noqa: E402

METHODS = ("two_way_rrf_k15", "two_stage_k15", "three_way_rrf_k25", "full_k100")
K_BY_METHOD = {"two_way_rrf_k15": 15, "two_stage_k15": 15, "three_way_rrf_k25": 25, "full_k100": 100}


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


def recall_at_10(order, rel):
    total = sum(int(g) > 0 for g in rel.values())
    if not total:
        return 0.0
    hits = sum(int(rel.get(d, 0)) > 0 for d in order[:10])
    return hits / total


def support_vec(docs, ranks):
    return np.asarray([20.0 / (19.0 + ranks[d]) if d in ranks else 0.0 for d in docs], dtype=float)


def select_indices(docs, dense, e5rank, bmrank, method):
    if method == "full_k100":
        return list(range(len(docs)))
    if method == "two_way_rrf_k15":
        sc = two_way_rrf_scores(docs, e5rank)
        return top_indices_by_score(sc, 15, list(range(min(100, len(docs)))))
    if method == "three_way_rrf_k25":
        return global_selection(docs, e5rank, bmrank, 25)
    if method == "two_stage_k15":
        s1 = top_indices_by_score(triple_rrf_scores(docs, e5rank, bmrank), 25, list(range(min(100, len(docs)))))
        md = np.asarray(dense, dtype=float)[s1]
        sd = float(md.std(ddof=0))
        z = (md - float(md.mean())) / (sd if sd else 1.0)
        s2 = z + support_vec([docs[i] for i in s1], e5rank) + support_vec([docs[i] for i in s1], bmrank)
        order = sorted(range(len(s1)), key=lambda j: (-float(s2[j]), j))[:15]
        return [s1[j] for j in order]
    raise ValueError(method)


def final_order_metrics(docs, dense, rerank_full, selected, rel, e5rank):
    ranking_ndcg = pool_ndcg(docs, dense, rerank_full, selected, rel, e5rank=e5rank, topk=10)
    pool = list(selected)
    md = np.asarray(dense, float)[pool]
    mr = np.asarray(rerank_full, float)[pool]
    sd, sr = float(md.std(ddof=0)), float(mr.std(ddof=0))
    fused = (md - float(md.mean())) / (sd if sd else 1.0) + (mr - float(mr.mean())) / (sr if sr else 1.0)
    fused = fused + np.asarray([20.0 / (19.0 + e5rank[docs[i]]) if docs[i] in e5rank else 0.0 for i in pool])
    order = [docs[pool[i]] for i in np.argsort(-fused, kind="stable")[:10]]
    return float(ranking_ndcg), float(recall_at_10(order, rel))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", type=Path, required=True)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--mxbai", type=Path, required=True)
    ap.add_argument("--e5", type=Path, required=True)
    ap.add_argument("--bge", type=Path, required=True)
    ap.add_argument("--qwen", type=Path, required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--num-queries", type=int, default=20)
    ap.add_argument("--topk", type=int, default=100)
    ap.add_argument("--dense-batch", type=int, default=16)
    ap.add_argument("--ce-batch", type=int, default=2)
    ap.add_argument("--max-length", type=int, default=512)
    ap.add_argument("--qwen-max-length", type=int, default=1024)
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

    t0 = time.perf_counter()
    bm = BM25(corpus)
    bm_build = time.perf_counter() - t0
    bm_top, bm_lat = {}, []
    for q in qids:
        s = time.perf_counter()
        sc = bm.scores(queries[q])
        idx = topk(sc, args.topk)
        bm_top[q] = [doc_ids[int(i)] for i in idx]
        bm_lat.append(time.perf_counter() - s)

    dense_info = {}
    for name, model_path, prefix, qprefix in (
        ("mxbai", args.mxbai, "", MXB_PREFIX),
        ("e5", args.e5, "passage: ", "query: "),
    ):
        model = AutoModel.from_pretrained(model_path, local_files_only=True, torch_dtype=torch.float16).to(device).eval()
        tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        reset_peak_memory(device)
        dvecs, build_sec = encode_dense([prefix + t for t in doc_text], model, tok, device, args.dense_batch, args.max_length)
        qlat, rlat, top_docs, top_scores = [], [], {}, {}
        for q in qids:
            s = time.perf_counter()
            qv, _ = encode_dense([qprefix + queries[q]], model, tok, device, 1, args.max_length)
            qlat.append(time.perf_counter() - s)
            s = time.perf_counter()
            sims = (qv @ dvecs.T)[0].astype(np.float32)
            idx = topk(sims, args.topk)
            rlat.append(time.perf_counter() - s)
            top_docs[q] = [doc_ids[int(i)] for i in idx]
            top_scores[q] = [float(sims[int(i)]) for i in idx]
        dense_info[name] = {
            "corpus_encode_sec": build_sec, "query_encode": timing_summary(qlat),
            "query_retrieval": timing_summary(rlat), "peak_mib": float(peak_memory(device)),
            "docs_top100": top_docs, "scores_top100": top_scores,
        }
        del model, tok, dvecs
        torch.cuda.empty_cache()

    e5_rank = {q: {d: i + 1 for i, d in enumerate(dense_info["e5"]["docs_top100"][q])} for q in qids}
    bm_rank = {q: {d: i + 1 for i, d in enumerate(bm_top[q])} for q in qids}
    rows = {}
    for q in qids:
        docs = dense_info["mxbai"]["docs_top100"][q]
        rows[q] = {
            "docs": docs, "dense": dense_info["mxbai"]["scores_top100"][q],
            "e5rank": e5_rank[q], "bmrank": bm_rank[q],
            "rel": {str(d): int(g) for d, g in qrels[q].items()},
        }
    selected = {m: {q: select_indices(rows[q]["docs"], rows[q]["dense"], e5_rank[q], bm_rank[q], m) for q in qids} for m in METHODS}

    sel_stats = {}
    for m in METHODS:
        lat = []
        for q in qids:
            s = time.perf_counter()
            select_indices(rows[q]["docs"], rows[q]["dense"], e5_rank[q], bm_rank[q], m)
            lat.append(time.perf_counter() - s)
        entry = {"query": timing_summary(lat), "concurrency": {}}
        for workers in concurrency:
            def one(q):
                s = time.perf_counter()
                select_indices(rows[q]["docs"], rows[q]["dense"], e5_rank[q], bm_rank[q], m)
                return time.perf_counter() - s
            t = time.perf_counter()
            with ThreadPoolExecutor(max_workers=workers) as ex:
                ls = list(ex.map(one, qids))
            elapsed = time.perf_counter() - t
            entry["concurrency"][str(workers)] = {
                "elapsed_sec": elapsed, "throughput_qps": len(qids) / elapsed,
                "p50_ms": 1000 * pct(ls, 0.5), "p95_ms": 1000 * pct(ls, 0.95),
            }
        sel_stats[m] = entry

    result = {
        "dataset": args.dataset, "queries": len(qids), "corpus": len(corpus),
        "protocol": {
            "methods": list(METHODS),
            "two_stage": "frozen 2026-12-15 two-stage K15 protocol; full qrels used only for evaluation",
            "system_note": "sequential component timings on a shared GPU, not a served SLA",
        },
        "device": str(device),
        "stages": {
            "bm25": {"index_build_sec": bm_build, "query": timing_summary(bm_lat)},
            "mxbai_corpus_encode_sec": dense_info["mxbai"]["corpus_encode_sec"],
            "mxbai_query_encode": dense_info["mxbai"]["query_encode"],
            "mxbai_retrieval": dense_info["mxbai"]["query_retrieval"],
            "mxbai_peak_mib": dense_info["mxbai"]["peak_mib"],
            "e5_corpus_encode_sec": dense_info["e5"]["corpus_encode_sec"],
            "e5_query_encode": dense_info["e5"]["query_encode"],
            "e5_retrieval": dense_info["e5"]["query_retrieval"],
            "e5_peak_mib": dense_info["e5"]["peak_mib"],
            "selection": sel_stats,
        },
        "rerankers": {},
    }
    for name, path, maxlen, scorer in (
        ("bge", args.bge, args.max_length, "ce"),
        ("qwen", args.qwen, args.qwen_max_length, "qwen"),
    ):
        if scorer == "qwen":
            tok = AutoTokenizer.from_pretrained(path, padding_side="left", local_files_only=True)
            model = AutoModelForCausalLM.from_pretrained(path, local_files_only=True, torch_dtype=torch.float16).to(device).eval()
            score_fn = score_qwen_pairs
        else:
            tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
            model = AutoModelForSequenceClassification.from_pretrained(path, local_files_only=True, torch_dtype=torch.float16).to(device).eval()
            score_fn = score_ce
        reset_peak_memory(device)
        methods_out = {}
        for m in METHODS:
            lat, toks = [], 0
            per_q = {}
            for q in qids:
                docs = rows[q]["docs"]
                pairs = [(queries[q], doc_text[index[docs[i]]]) for i in selected[m][q]]
                s = time.perf_counter()
                sc, _, ntok = score_fn(pairs, model, tok, device, args.ce_batch, maxlen)
                lat.append(time.perf_counter() - s)
                toks += ntok
                per_q[q] = [float(x) for x in sc]
            ndcgs, recalls = [], []
            for q in qids:
                rr = np.zeros(len(rows[q]["docs"]), dtype=float)
                for j, i in enumerate(selected[m][q]):
                    rr[i] = per_q[q][j]
                n, r = final_order_metrics(rows[q]["docs"], np.asarray(rows[q]["dense"], float), rr, selected[m][q], rows[q]["rel"], e5_rank[q])
                ndcgs.append(n)
                recalls.append(r)
            methods_out[m] = {
                "budget": K_BY_METHOD[m], "rerank_latency": timing_summary(lat),
                "pairs": int(sum(K_BY_METHOD[m] for _ in qids)), "tokens": int(toks),
                "ndcg10": float(np.mean(ndcgs)), "recall10": float(np.mean(recalls)),
                "qps": len(qids) / max(1e-9, sum(lat)),
            }
        lat_two = []
        for q in qids:
            sset = selected["two_stage_k15"][q]
            cset = selected["two_way_rrf_k15"][q]
            common = [i for i in sset if i in set(cset)]
            rest = [i for i in sset if i not in set(cset)]
            pairs1 = [(queries[q], doc_text[index[rows[q]["docs"][i]]]) for i in common]
            pairs2 = [(queries[q], doc_text[index[rows[q]["docs"][i]]]) for i in rest]
            s = time.perf_counter()
            if pairs1:
                score_fn(pairs1, model, tok, device, args.ce_batch, maxlen)
            if pairs2:
                score_fn(pairs2, model, tok, device, args.ce_batch, maxlen)
            lat_two.append(time.perf_counter() - s)
        methods_out["two_round_split_of_two_stage_k15"] = {
            "budget": 15, "rerank_latency": timing_summary(lat_two),
            "note": "two scorer calls on common and remainder documents; same 15-document candidate set as two_stage_k15",
            "pairs": int(15 * len(qids)),
        }
        methods_out["peak_mib"] = float(peak_memory(device))
        result["rerankers"][name] = methods_out
        del model, tok
        torch.cuda.empty_cache()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "protocol"}, ensure_ascii=False, indent=1)[:12000], flush=True)


if __name__ == "__main__":
    main()
