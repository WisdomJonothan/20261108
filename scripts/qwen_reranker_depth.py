"""Qwen3-Reranker-0.6B depth transfer on frozen dense top-100 pools.

This is the second model-pair arm requested in the review: keep the mxbai
top-100 candidate pool and the A/B/C/D decomposition, but replace the
BGE-M3 cross-encoder with Qwen3-Reranker-0.6B (public weights).  The script
uses the official trec_eval-compatible nDCG@10 and writes full per-query rows.
"""
from __future__ import annotations

import argparse
import gzip
import json
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from external_depth_calibration import build_case, evaluate_order, order_by, pick_device
from bm25_depth_transfer import load_beir, load_beir_dir


MAX_LENGTH = 2048
PREFIX = (
    "<|im_start|>system\n"
    "Judge whether the Document meets the requirements based on the Query and the "
    "Instruct provided. Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n"
    "<|im_start|>user\n"
)
SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
INSTRUCTION = "Given a web search query, retrieve relevant passages that answer the query"


def load_report(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def build_inputs(tokenizer, pairs, prefix_tokens, suffix_tokens, max_length):
    texts = []
    for query, doc in pairs:
        body = f"<Instruct>: {INSTRUCTION}\n<Query>: {query}\n<Document>: {doc}"
        texts.append(body)
    enc = tokenizer(
        texts,
        padding=False,
        truncation="longest_first",
        return_attention_mask=False,
        max_length=max_length - len(prefix_tokens) - len(suffix_tokens),
    )
    input_ids = [prefix_tokens + ids + suffix_tokens for ids in enc["input_ids"]]
    out = tokenizer.pad({"input_ids": input_ids}, padding=True, return_tensors="pt", max_length=max_length)
    return out


@torch.inference_mode()
def score_pairs(pairs, model, tokenizer, device, batch, max_length):
    prefix_tokens = tokenizer.encode(PREFIX, add_special_tokens=False)
    suffix_tokens = tokenizer.encode(SUFFIX, add_special_tokens=False)
    true_id = tokenizer.convert_tokens_to_ids("yes")
    false_id = tokenizer.convert_tokens_to_ids("no")
    scores = []
    tokens = 0
    started = time.perf_counter()
    for i in range(0, len(pairs), batch):
        chunk = pairs[i : i + batch]
        inputs = build_inputs(tokenizer, chunk, prefix_tokens, suffix_tokens, max_length)
        inputs = {k: v.to(device) for k, v in inputs.items()}
        tokens += int(inputs["attention_mask"].sum())
        logits = model(**inputs).logits[:, -1, :]
        two = torch.stack([logits[:, false_id], logits[:, true_id]], dim=1)
        probs = torch.nn.functional.log_softmax(two, dim=1)[:, 1].exp()
        scores.extend(probs.float().cpu().tolist())
    return np.asarray(scores, dtype=np.float32), time.perf_counter() - started, tokens


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--report", type=Path, required=True)
    ap.add_argument("--zip", type=Path, default=None)
    ap.add_argument("--data", type=Path, default=None)
    ap.add_argument("--work", type=Path, default=None)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--max-length", type=int, default=MAX_LENGTH)
    ap.add_argument("--max-queries", type=int, default=0)
    args = ap.parse_args()
    if args.out.exists():
        raise SystemExit("Use a fresh output")

    report = load_report(args.report)
    dataset = report.get("dataset") or report.get("summary", {}).get("dataset", "unknown")
    rows = report["rows"]
    if dataset == "fiqa":
        if args.data is None:
            raise SystemExit("--data required for fiqa")
        corpus, queries, qrels = load_beir_dir(args.data)
    else:
        if args.zip is None or args.work is None:
            raise SystemExit("--zip and --work required")
        corpus, queries, qrels = load_beir(args.zip, args.work)
    query_by_id = {str(q["_id"]): q["text"] for q in queries}
    docs_by_id = {str(r["_id"]): r for r in corpus}
    if args.max_queries:
        rows = rows[: args.max_queries]

    pairs = []
    for r in rows:
        qid = str(r["qid"])
        for docid in r["docs"]:
            d = docs_by_id[str(docid)]
            pairs.append((query_by_id[qid], (d.get("title", "") + "\n" + d.get("text", ""))))
    print(f"{dataset}: {len(rows)} queries, {len(pairs)} pairs", flush=True)

    device = pick_device(args.device)
    tokenizer = AutoTokenizer.from_pretrained(args.model, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float16).to(device).eval()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    scores, seconds, tokens = score_pairs(pairs, model, tokenizer, device, args.batch, args.max_length)
    peak_mib = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
    print(f"Qwen: {len(pairs)} pairs, {seconds:.1f}s, {tokens} tokens, peak {peak_mib:.1f} MiB", flush=True)

    out_rows = []
    offset = 0
    for r in rows:
        n = len(r["docs"])
        out_rows.append({
            "qid": str(r["qid"]),
            "docs": [str(d) for d in r["docs"]],
            "dense": [float(x) for x in r["dense"]],
            "bge": [float(x) for x in scores[offset : offset + n]],
            "rel": r["rel"],
        })
        offset += n

    curves = {}
    for k in (30, 50, 60, 75, 100):
        qwen = [evaluate_order(order_by(r["bge"][:k]), r["docs"][:k], r["rel"]) for r in out_rows]
        equal = [build_case(**r, k=k, lambda_value=1.0, stats_k=k) for r in out_rows]
        curves[str(k)] = {"qwen": float(np.mean(qwen)), "equal_z": float(np.mean(equal))}
    cross = {}
    for name, (ka, kb) in {"A": (30, 30), "B": (30, 100), "C": (100, 30), "D": (100, 100)}.items():
        cross[name] = float(np.mean([build_case(**r, k=ka, lambda_value=1.0, stats_k=kb) for r in out_rows]))
    cross["scale"] = ((cross["B"] - cross["A"]) + (cross["D"] - cross["C"])) / 2.0
    cross["candidates"] = ((cross["C"] - cross["A"]) + (cross["D"] - cross["B"])) / 2.0
    cross["total"] = cross["D"] - cross["A"]
    cross["interaction"] = cross["D"] - cross["C"] - cross["B"] + cross["A"]

    payload = {
        "dataset": dataset,
        "protocol": "frozen mxbai top100 -> Qwen3-Reranker-0.6B, official nDCG@10",
        "metric": "ndcg_cut_10, trec_eval linear gain",
        "queries": len(out_rows),
        "ce": {"seconds": seconds, "tokens": tokens, "peak_mib": peak_mib, "pairs": len(pairs)},
        "curves": curves,
        "cross": cross,
        "rows": out_rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.out, "wt", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, separators=(",", ":"))
    print(json.dumps({k: v for k, v in payload.items() if k not in ("rows", "curves")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
