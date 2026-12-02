"""Reconstruct official query encoder and windowed CE inputs with the original tokenizers."""

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

from transformers import AutoTokenizer
from audit_rejected_swap_evidence import read_documents
from lib_reteco import load_examples, read_trec_run
from run_chunk_rerank import load_queries, windows_of
from train_ce_fusion import clean_query, compose_query, split_raw_query, window_texts


def load(p):
    return json.loads(p.read_bytes())


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def model_inputs(tokenizer, query, texts, cap, batch):
    rows = tokenizer([query] * len(texts), texts, truncation=True, max_length=cap)["input_ids"]
    sizes = list(map(len, rows))
    padded = sum(
        max(sizes[i : i + batch]) * len(sizes[i : i + batch]) for i in range(0, len(sizes), batch)
    )
    return Counter(
        windows=len(texts),
        forwards=math.ceil(len(texts) / batch),
        input_tokens=sum(sizes),
        padded_tokens=padded,
    )


def audit(base, work):
    repo = Path(__file__).resolve().parents[1]
    f = "fusion100_full_ce_s17_20261115"
    cfg = load(repo / "results" / f"{f}_dev_eval.json")["config"]
    paths = {
        "title_ce": base / "results/ce_ft/v2m3_pool8_e2/best",
        "full_ce": work / "full-tokenizer",
        "mxbai": base / "models/mxbai-embed-large-v1",
        "bge": base / "models/bge-base-en-v1.5",
    }
    toks = {k: AutoTokenizer.from_pretrained(p, local_files_only=True) for k, p in paths.items()}
    sig = {k: digest(p / "tokenizer.json") for k, p in paths.items()}
    assert sig["full_ce"] == "b95911b9da44f58bad6a27a56a2fff6f59a952a47efa2dfa98713eb128459ae1"
    assert sig["title_ce"] == "1beec8a56e32e8117bf92cfdb326d8a1ce19c10b8bf72f89404ae30a33805af7"
    stamps = load(work / "full-ce-cost-stamps.json")
    assert [s["name"] for s in stamps] == [
        "fusion100_title_fusion_s17_20261115_workplace_dev_fused.trec"
    ] + [f"{f}_{d}_dev_fused.trec" for d in cfg["domains"]]
    assert all(digest(repo / "runs" / s["name"]) == s["sha256"] for s in stamps)
    result = {}
    for i, domain in enumerate(cfg["domains"]):
        folder = base / "data/track1_tempo" / domain
        ids, texts = load_examples(folder, "dev")
        dense = read_trec_run(base / "runs" / f"dense_mxbai_{domain}_dev.trec")
        assert set(ids) == set(dense)
        titlemeta = load(base / "results" / f"rerank_sft_e2bc_{domain}_dev.meta.json")
        metapath = base / "runs" / f"dense_mxbai_{domain}_dev.meta.json"
        meta = {
            "mxbai": load(
                metapath if metapath.exists() else base / "results" / f"dense_mxbai_{domain}_dev.json"
            ),
            "bge": load(base / "results" / f"dense_bge_{domain}_dev.meta.json"),
        }
        title = load_queries(domain, "dev", "title", folder / "examples_dev.jsonl")
        needed = {d for scores in dense.values() for _, _, d in scores[:100]}
        bodies = read_documents(folder / "documents.jsonl", needed)
        domain_cost = {}
        for k, prefix in (("mxbai", "query_prefix"), ("bge", "query_instruction")):
            t, m = toks[k], meta[k]
            q = [m[prefix] + text for text in texts]
            assert all(len(v) < 100 * m["max_length"] for v in q) and m["num_queries"] == len(q)
            seq = t(q, truncation=True, max_length=m["max_length"])["input_ids"]
            domain_cost[k] = {
                "queries": len(q),
                "input_tokens": sum(map(len, seq)),
                "forwards": math.ceil(len(q) / 16),
                "search_seconds": m["search_latency_ms"]["mean"] * len(q) / 1000,
                "peak_mib": m["peak_gpu_mem_mb"],
            }
            if "seconds_query_encode" in m:
                domain_cost[k]["query_encode_seconds"] = m["seconds_query_encode"]
        for k in ("title_ce", "full_ce"):
            t = toks[k]
            total = Counter()
            if k == "title_ce":
                win, stride, batch, qcap = (titlemeta[n] for n in ("window", "stride", "batch", "q_cap"))
                cap = qcap + win + 4
                split = windows_of
            else:
                win, stride, batch, qcap = (cfg[n] for n in ("win", "stride", "pool_chunk", "q_cap"))
                cap, split = cfg["max_len"], window_texts
            for qid, raw in zip(ids, texts, strict=True):
                qt = title[qid]
                if k == "full_ce":
                    a, b = split_raw_query(raw)
                    qt = compose_query(clean_query(a), clean_query(b), cfg["q_mode"], cfg["q_cap_words"])
                qt = t.decode(t(qt, add_special_tokens=False)["input_ids"][:qcap])
                docs = [d for _, _, d in dense[qid][:100]]
                assert len(set(docs)) == 100
                flat = [w for d in docs for w in split(t, bodies[d], win, stride)]
                total.update(model_inputs(t, qt, flat, cap, batch))
            domain_cost[k] = dict(total, queries=len(ids), documents_scored=len(ids) * 100)
        assert (
            titlemeta["windows"] == domain_cost["title_ce"]["windows"] and not titlemeta["missing_docs"]
        )
        domain_cost["title_ce"].update(
            seconds=titlemeta["seconds"], peak_mib=titlemeta["peak_gpu_mem_mb"]
        )
        domain_cost["full_ce"]["sequential_run_file_interval_seconds"] = (
            stamps[i + 1]["mtime_ns"] - stamps[i]["mtime_ns"]
        ) / 1e9
        result[domain] = domain_cost
        print(domain, len(ids), "queries", flush=True)
    totals = {}
    for k in paths:
        rows = [r[k] for r in result.values()]
        totals[k] = {
            col: (max(x[col] for x in rows) if col == "peak_mib" else sum(x[col] for x in rows))
            for col in rows[0]
            if all(col in x for x in rows)
        }
        assert totals[k]["queries"] == 519
    return {
        "queries": 519,
        "tokenizer_sha256": sig,
        "totals": totals,
        "per_domain": result,
        "original_run_file_clocks": stamps,
        "scope": "Online query inputs with prebuilt indices. Dense fetch and CE passes use the released candidate artifacts. "
        "For full CE the interval between successive server output files covers model transition, text loading, inference and writing. "
        "The original full CE evaluator did not record GPU high-water memory or forward-only timing. "
        "mxbai query encoding time was not separately logged. Dense search_seconds sums the original host-side launch intervals before CUDA result transfer, without a completion barrier.",
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    report = audit(args.base, args.work)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report["totals"], indent=2))
